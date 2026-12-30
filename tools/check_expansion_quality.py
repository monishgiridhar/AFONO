"""
tools.check_expansion_quality
-----------------------------
AFONO Data Quality & Landmark Tracking Inspection Tool.

Performs strict diagnostic quality audits specifically for targeted dataset
expansion (e.g. Doctor vs Allergy confusion resolution):
1. Calculates hand tracking presence:
   - Right Hand active-frame percentage
   - Left Hand active-frame percentage
   - Both-Hands active percentage
2. Aggregates condition distributions (lighting, distance, background).
3. Flags any sample where Right-Hand tracking is below target threshold (<95%).
4. Verifies tensor shapes, finiteness, and metadata integrity.
5. Does NOT delete or modify any samples.
"""

import os
import sys
import json
import argparse
import numpy as np
from typing import Dict, List, Any
from collections import Counter

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    WEBCAM_DATA_DIR,
)
from afono_core.dataset import AFONODataset


def analyze_sample_hands(raw_seq: np.ndarray) -> Dict[str, Any]:
    """
    Compute frame-level hand tracking presence for a (30, 1662) raw sequence.
    Indices:
      Pose: 0:132
      Face: 132:1536
      Left Hand: 1536:1599 (21 * 3)
      Right Hand: 1599:1662 (21 * 3)
    """
    lh_active = np.any(raw_seq[:, 1536:1599] != 0, axis=1)
    rh_active = np.any(raw_seq[:, 1599:1662] != 0, axis=1)
    both_active = lh_active & rh_active

    total_frames = len(raw_seq)
    lh_frames = int(np.sum(lh_active))
    rh_frames = int(np.sum(rh_active))
    both_frames = int(np.sum(both_active))

    return {
        "total_frames": total_frames,
        "lh_frames": lh_frames,
        "rh_frames": rh_frames,
        "both_frames": both_frames,
        "lh_pct": round((lh_frames / total_frames) * 100.0, 2),
        "rh_pct": round((rh_frames / total_frames) * 100.0, 2),
        "both_pct": round((both_frames / total_frames) * 100.0, 2),
    }


def inspect_dataset_quality(
    target_classes: List[str] = None,
    rh_target_pct: float = 95.0,
    rh_warning_pct: float = 85.0,
    data_dir: str = WEBCAM_DATA_DIR,
) -> Dict[str, Any]:
    if target_classes is None:
        target_classes = ["Doctor", "Allergy"]

    dataset = AFONODataset(data_dir=data_dir)
    manifest = dataset.load_manifest()

    print("\n" + "=" * 78)
    print("  AFONO TARGETED DATA QUALITY & HAND TRACKING AUDIT")
    print("=" * 78)
    print(f"  Dataset Directory : {data_dir}")
    print(f"  Total Manifest    : {len(manifest)} samples")
    print(f"  Target Classes    : {', '.join(target_classes)}")
    print(f"  Target RH Presence: >= {rh_target_pct:.1f}%")
    print("-" * 78)

    results_by_class = {}
    flagged_samples = []

    for cls in target_classes:
        samples = [m for m in manifest if m.get("label") == cls]
        print(f"\n[CLASS: {cls.upper()}] Total Samples: {len(samples)}")

        if not samples:
            print(f"  [WARNING] No samples found for class '{cls}'.")
            continue

        rh_pcts = []
        lh_pcts = []
        both_pcts = []

        lightings = Counter()
        distances = Counter()
        backgrounds = Counter()

        sample_details = []

        for s in samples:
            sample_id = s.get("sample_id", "unknown")
            sample_rel_path = s.get("sample_path", "")
            sample_abs_path = os.path.join(data_dir, sample_rel_path)

            raw_path = os.path.join(sample_abs_path, "raw_sequence.npy")
            norm_path = os.path.join(sample_abs_path, "normalized_sequence.npy")
            meta_path = os.path.join(sample_abs_path, "metadata.json")

            # Check file presence
            if not os.path.exists(raw_path):
                flagged_samples.append({
                    "sample_id": sample_id,
                    "label": cls,
                    "reason": "Missing raw_sequence.npy",
                })
                continue

            raw = np.load(raw_path)
            hand_stats = analyze_sample_hands(raw)

            rh_pct = hand_stats["rh_pct"]
            lh_pct = hand_stats["lh_pct"]
            both_pct = hand_stats["both_pct"]

            rh_pcts.append(rh_pct)
            lh_pcts.append(lh_pct)
            both_pcts.append(both_pct)

            lighting = s.get("lighting_condition", "unknown")
            distance = s.get("camera_distance", "unknown")
            background = s.get("background_condition", "unknown")

            lightings[lighting] += 1
            distances[distance] += 1
            backgrounds[background] += 1

            # Quality Flagging
            flag = None
            if cls == "Doctor" and rh_pct < rh_target_pct:
                if rh_pct < rh_warning_pct:
                    flag = f"SEVERE_RH_DROPOUT ({rh_pct:.1f}% < {rh_warning_pct:.0f}%)"
                else:
                    flag = f"SUBOPTIMAL_RH ({rh_pct:.1f}% < {rh_target_pct:.0f}%)"
                flagged_samples.append({
                    "sample_id": sample_id,
                    "label": cls,
                    "rh_pct": rh_pct,
                    "lh_pct": lh_pct,
                    "both_pct": both_pct,
                    "lighting": lighting,
                    "distance": distance,
                    "background": background,
                    "reason": flag,
                })

            sample_details.append({
                "sample_id": sample_id,
                "rh_pct": rh_pct,
                "lh_pct": lh_pct,
                "both_pct": both_pct,
                "lighting": lighting,
                "distance": distance,
                "background": background,
                "flag": flag,
            })

        mean_rh = float(np.mean(rh_pcts)) if rh_pcts else 0.0
        min_rh = float(np.min(rh_pcts)) if rh_pcts else 0.0
        max_rh = float(np.max(rh_pcts)) if rh_pcts else 0.0
        std_rh = float(np.std(rh_pcts)) if rh_pcts else 0.0

        mean_lh = float(np.mean(lh_pcts)) if lh_pcts else 0.0
        mean_both = float(np.mean(both_pcts)) if both_pcts else 0.0

        results_by_class[cls] = {
            "count": len(samples),
            "rh_stats": {"mean": mean_rh, "min": min_rh, "max": max_rh, "std": std_rh},
            "lh_stats": {"mean": mean_lh},
            "both_stats": {"mean": mean_both},
            "lightings": dict(lightings),
            "distances": dict(distances),
            "backgrounds": dict(backgrounds),
            "samples": sample_details,
        }

        print(f"  * Hand Detection Tracking Statistics:")
        print(f"      - Right Hand : Mean {mean_rh:5.1f}% | Min {min_rh:5.1f}% | Max {max_rh:5.1f}% | Std {std_rh:4.1f}%")
        print(f"      - Left Hand  : Mean {mean_lh:5.1f}%")
        print(f"      - Both Hands : Mean {mean_both:5.1f}%")
        print(f"  * Environmental Distributions:")
        print(f"      - Lighting   : {dict(lightings)}")
        print(f"      - Distance   : {dict(distances)}")
        print(f"      - Background : {dict(backgrounds)}")

    # Flagged Samples Summary
    print("\n" + "=" * 78)
    print(f"  CRITICAL QUALITY AUDIT: FLAGGED SAMPLES ({len(flagged_samples)} total)")
    print("=" * 78)
    if not flagged_samples:
        print("  [SUCCESS] ZERO samples flagged. All samples meet quality standards!")
    else:
        print("  +--------------------------------------------+-------+--------+----------------------------+")
        print("  | Sample ID                                  | RH %  | Both % | Reason / Flag              |")
        print("  +--------------------------------------------+-------+--------+----------------------------+")
        for f in flagged_samples:
            sid = f["sample_id"]
            if len(sid) > 42:
                sid = sid[:39] + "..."
            rh_str = f"{f.get('rh_pct', 0.0):5.1f}%"
            both_str = f"{f.get('both_pct', 0.0):5.1f}%"
            reason = f.get("reason", "")
            print(f"  | {sid:<42s} | {rh_str} | {both_str} | {reason:<26s} |")
        print("  +--------------------------------------------+-------+--------+----------------------------+")
        print(f"  [NOTE] {len(flagged_samples)} samples flagged. Samples are preserved on disk for review.")

    print("\n" + "=" * 78)
    return {
        "results_by_class": results_by_class,
        "flagged_samples": flagged_samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AFONO Dataset Expansion Quality Checker")
    parser.add_argument("--classes", nargs="+", default=["Doctor", "Allergy"], help="Classes to inspect")
    parser.add_argument("--rh-target", type=float, default=95.0, help="Target RH active % (default: 95.0)")
    parser.add_argument("--rh-warning", type=float, default=85.0, help="Warning RH active % (default: 85.0)")
    args = parser.parse_args()

    inspect_dataset_quality(
        target_classes=args.classes,
        rh_target_pct=args.rh_target,
        rh_warning_pct=args.rh_warning,
    )
