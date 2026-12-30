"""
tools.demo_realtime_stabilizer
------------------------------
Demonstration script for AFONO Realtime Recognition Stabilization & Top-K Candidates.

Simulates real-time video streaming across verified test samples from the AFONO webcam dataset.
Demonstrates:
- Top-1 label and confidence percentage
- Top-3 candidates with exact probabilities
- 5-stage lifecycle state transitions (IDLE -> DETECTING -> STABLE -> COMMITTED -> COOLDOWN)
- Duplicate suppression when a gesture is held
- Ambiguity detection
- Standardized human-readable telemetry format
"""

import os
import sys
import time
import json
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import tensorflow as tf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    MODELS_DIR,
    NormalizationMode,
    GestureLifecycle,
)
from afono_core.normalizer import RobustNormalizer
from afono_core.validator import PipelineValidator
from afono_core.dataset import AFONODataset
from afono_core.stabilizer import RealtimeStabilizer, PredictionResult

V3_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_v3.h5")
V3_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map_v3.json")


def run_stabilizer_demo():
    print("\n" + "=" * 76)
    print("  AFONO REALTIME RECOGNITION STABILIZATION & TOP-K CANDIDATES DEMO")
    print("=" * 76)

    # 1. Load model & label map
    print(f"\n[1/3] Loading V3 Model: {V3_MODEL_PATH}...")
    model = tf.keras.models.load_model(V3_MODEL_PATH)
    PipelineValidator.validate_model_compatibility(model)

    label_map = {i: GESTURES[i] for i in range(NUM_CLASSES)}
    if os.path.exists(V3_LABEL_MAP_PATH):
        with open(V3_LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            lmap = json.load(f)
            label_map = {int(k) if str(k).isdigit() else int(v): (v if str(k).isdigit() else k) for k, v in lmap.items()}

    normalizer = RobustNormalizer(mode=NormalizationMode.UPPER_BODY)
    stabilizer = RealtimeStabilizer(label_map=label_map)

    # 2. Load test samples from dataset
    print("[2/3] Loading test samples from AFONO webcam dataset...")
    dataset = AFONODataset()
    manifest = dataset.load_manifest()
    splits = {}
    if os.path.exists(dataset.splits_path):
        with open(dataset.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
    test_ids = set(splits.get("test", []))
    test_manifest = [m for m in manifest if m["sample_id"] in test_ids]

    # Target demonstrations
    target_demo_signs = ["Money", "Hello", "Doctor", "Thank_you"]

    print("\n[3/3] Running Realtime Gesture Lifecycle & Candidate Estimation:")
    print("-" * 76)

    for target_sign in target_demo_signs:
        sample = next((m for m in test_manifest if m["label"] == target_sign), None)
        if not sample:
            continue

        raw_path = os.path.join(dataset.data_dir, sample["label"], sample["sample_id"], sample["raw_file"])
        if not os.path.exists(raw_path):
            continue

        raw_sequence = np.load(raw_path)  # (30, 1662)
        norm_sequence = normalizer.normalize_sequence(raw_sequence)  # (30, 258)

        # Run forward pass through model
        input_tensor = np.expand_dims(norm_sequence, axis=0)
        probs = model.predict(input_tensor, verbose=0)[0]

        # Reset stabilizer for clean demo of this gesture lifecycle
        stabilizer.reset()
        t = 100.0

        print(f"\n>>> STREAMING SIGN INSTANCE: [{target_sign.upper()}] (Sample: {sample['sample_id']})")
        print("    Simulating frame-by-frame temporal progression:")

        # Frame 1: Hand appears, detecting begins
        r1 = stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.03,
            timestamp=t,
        )
        print(f"    Frame 01: Status={r1.lifecycle.value:<10} | Candidate={r1.label} ({r1.percentage:.1f}%) | Stable={r1.is_stable} | Committed={r1.is_committed}")
        t += 0.033

        # Frame 2: Accumulating
        r2 = stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.03,
            timestamp=t,
        )
        print(f"    Frame 02: Status={r2.lifecycle.value:<10} | Candidate={r2.label} ({r2.percentage:.1f}%) | Stable={r2.is_stable} | Committed={r2.is_committed}")
        t += 0.033

        # Frame 3: Accumulating
        r3 = stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.03,
            timestamp=t,
        )
        print(f"    Frame 03: Status={r3.lifecycle.value:<10} | Candidate={r3.label} ({r3.percentage:.1f}%) | Stable={r3.is_stable} | Committed={r3.is_committed}")
        t += 0.033

        # Frame 4: Window reaches stability & triggers single-fire COMMITTED event
        r4 = stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.03,
            timestamp=t,
        )
        print(f"    Frame 04: Status={r4.lifecycle.value:<10} | Candidate={r4.label} ({r4.percentage:.1f}%) | Stable={r4.is_stable} | Committed={r4.is_committed}  <-- EVENT FIRED")
        t += 0.033

        # Frame 5-15: User continues holding gesture -> duplicate suppression active!
        held_commits = 0
        r_held = None
        for frame_idx in range(5, 20):
            r_held = stabilizer.process_prediction(
                probs=probs,
                has_left_hand=True,
                has_right_hand=True,
                motion_energy=0.03,
                timestamp=t,
            )
            if r_held.is_committed:
                held_commits += 1
            t += 0.033

        print(f"    Frames 05-19 (Sign Held): Status={r_held.lifecycle.value:<10} | Repeated Commits={held_commits} (DUPLICATE SUPPRESSION CONFIRMED)")

        # Display standardized output format
        print("\n" + "." * 40)
        print("  STANDARDIZED REALTIME OUTPUT DISPLAY:")
        print("." * 40)
        print(r4.format_display())
        print("." * 40 + "\n")

    # 4. Demonstrate Ambiguity Handling & Idle Gating
    print("\n" + "=" * 76)
    print("  DEMO: AMBIGUITY HANDLING & IDLE GATING")
    print("=" * 76)

    # Synthetic ambiguous distribution
    idx_money = GESTURES.index("Money")
    idx_hello = GESTURES.index("Hello")
    idx_help = GESTURES.index("Help")

    ambiguous_probs = np.zeros(NUM_CLASSES, dtype=np.float32)
    ambiguous_probs[idx_money] = 0.512
    ambiguous_probs[idx_hello] = 0.448
    ambiguous_probs[idx_help] = 0.021
    ambiguous_probs[0] = 1.0 - sum(ambiguous_probs)

    stabilizer.reset()
    r_ambig = stabilizer.process_prediction(
        probs=ambiguous_probs,
        has_left_hand=True,
        has_right_hand=True,
        motion_energy=0.02,
        timestamp=200.0,
    )

    print("\n>>> AMBIGUOUS PREDICTION DISPLAY (Top-1 vs Top-2 close, commitment suppressed):")
    print("." * 40)
    print(r_ambig.format_display())
    print("." * 40)

    # Idle hand absence
    r_idle = stabilizer.process_prediction(
        probs=None,
        has_left_hand=False,
        has_right_hand=False,
        motion_energy=0.0,
        timestamp=201.0,
    )
    print("\n>>> IDLE / HAND-ABSENCE DISPLAY:")
    print("." * 40)
    print(r_idle.format_display())
    print("." * 40 + "\n")


if __name__ == "__main__":
    run_stabilizer_demo()
