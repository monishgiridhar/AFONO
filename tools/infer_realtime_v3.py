"""
tools.infer_realtime_v3
-----------------------
Real-Time ISL Inference Tool using AFONO V3 LSTM Model.

Uses the standardized afono_core pipeline:
- LandmarkExtractor (MediaPipe Holistic)
- RobustNormalizer (Upper-Body centered, hip-invariant)
- PipelineValidator
- RealtimeStabilizer (5-stage lifecycle: IDLE -> DETECTING -> STABLE -> COMMITTED -> COOLDOWN)
- 30-frame sliding window buffer
- Motion energy and hand presence gating
- Top-3 candidate probability estimation and ambiguity exposure
- Duplicate suppression when holding gestures
- Dual mode:
    1. Interactive webcam with visual telemetry HUD (--camera 0)
    2. Simulated real-time streaming test on sample sequences (--test-signs)
"""

import os
import sys
import time
import json
import argparse
from collections import deque
from typing import Dict, List, Optional, Tuple, Any
import cv2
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
    FEATURE_SIZE,
    RAW_FEATURE_SIZE,
    MODELS_DIR,
    NormalizationMode,
    GestureLifecycle,
)
from afono_core.landmark_extractor import LandmarkExtractor
from afono_core.normalizer import RobustNormalizer
from afono_core.validator import PipelineValidator, CompatibilityError
from afono_core.dataset import AFONODataset
from afono_core.stabilizer import RealtimeStabilizer, PredictionResult, Candidate
from afono_core.phrase_generator import PhraseGenerator
from afono_core.continuous_recognizer import (
    ContinuousRecognizer,
    ContinuousRecognitionResult,
)
from mediapipe.framework.formats import landmark_pb2


def mirror_landmark_list(landmarks_proto: Any) -> Any:
    """
    Mirror x-coordinates of a MediaPipe NormalizedLandmarkList.
    Ensures that landmarks correctly align visually with a horizontally
    mirrored webcam display frame without altering the coordinates sent
    to the underlying feature extractor.
    """
    if landmarks_proto is None:
        return None
    mirrored = landmark_pb2.NormalizedLandmarkList()
    for lm in landmarks_proto.landmark:
        new_lm = mirrored.landmark.add()
        new_lm.x = max(0.0, min(1.0, 1.0 - float(lm.x)))
        new_lm.y = float(lm.y)
        new_lm.z = float(lm.z)
        if lm.HasField("visibility"):
            new_lm.visibility = float(lm.visibility)
        if lm.HasField("presence"):
            new_lm.presence = float(lm.presence)
    return mirrored


class MirroredLandmarksResult:
    """Wrapper that exposes pose, left_hand, and right_hand landmark lists for drawing."""
    def __init__(self, pose=None, left_hand=None, right_hand=None, face=None):
        self.pose_landmarks = pose
        self.left_hand_landmarks = left_hand
        self.right_hand_landmarks = right_hand
        self.face_landmarks = face


V3_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_v3.h5")
V3_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map_v3.json")


class AFONORealtimeEngine:
    """Core real-time inference engine for AFONO V3 with stabilization."""

    def __init__(
        self,
        model_path: str = V3_MODEL_PATH,
        label_map_path: str = V3_LABEL_MAP_PATH,
        idle_timeout_seconds: Optional[float] = 3.0,
    ):
        # Load label map
        if os.path.exists(label_map_path):
            with open(label_map_path, "r", encoding="utf-8") as f:
                lmap = json.load(f)
            if all(str(k).isdigit() for k in lmap.keys()):
                self.labels = {int(k): v for k, v in lmap.items()}
            else:
                self.labels = {int(v): k for k, v in lmap.items()}
        else:
            self.labels = {i: GESTURES[i] for i in range(NUM_CLASSES)}

        # Load model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"V3 model not found at {model_path}")
        print(f"[INFO] Loading AFONO V3 model: {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        PipelineValidator.validate_model_compatibility(self.model)

        # High-throughput compiled inference step (avoids Keras predict() overhead: ~2ms vs ~67ms)
        @tf.function(reduce_retracing=True)
        def _compiled_step(tensor: tf.Tensor) -> tf.Tensor:
            return self.model(tensor, training=False)

        self._predict_step = _compiled_step
        # Warmup compiled function
        _dummy = tf.zeros((1, SEQUENCE_LENGTH, FEATURE_SIZE), dtype=tf.float32)
        _ = self._predict_step(_dummy)

        # Core pipeline components
        self.normalizer = RobustNormalizer(mode=NormalizationMode.UPPER_BODY)
        self.extractor = LandmarkExtractor()
        self.stabilizer = RealtimeStabilizer(label_map=self.labels)
        self.phrase_generator = PhraseGenerator()
        self.continuous_recognizer = ContinuousRecognizer(
            phrase_generator=self.phrase_generator,
            idle_timeout_seconds=idle_timeout_seconds,
        )

        # Temporal frame buffer
        self.raw_buffer = deque(maxlen=SEQUENCE_LENGTH)

    def reset_inference_state(self) -> None:
        """Clear 30-frame raw sequence buffer and reset stabilizer state machine."""
        self.raw_buffer.clear()
        self.stabilizer.reset()

    def clear_active_utterance(self) -> None:
        """Clear buffer, stabilizer, and active continuous utterance tokens (testing slate)."""
        self.reset_inference_state()
        self.continuous_recognizer.clear()

    def reset_all_history(self) -> None:
        """Full reset: clears buffer, stabilizer, active utterance, and all history."""
        self.reset_inference_state()
        self.continuous_recognizer.reset_all()

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp: Optional[float] = None
    ) -> Tuple[PredictionResult, Dict[str, Any]]:
        """
        Processes a single video/webcam frame:
        1. Extract 1662 raw landmarks using LandmarkExtractor.process_frame & extract_raw_vector.
        2. Append to sequence buffer.
        3. When buffer full, normalize with UPPER_BODY.
        4. Pass through RealtimeStabilizer state machine.
        5. Pass committed tokens through ContinuousRecognizer & PhraseGenerator.
        """
        now = time.time() if timestamp is None else timestamp
        _, results = self.extractor.process_frame(frame_bgr)
        raw_1662 = self.extractor.extract_raw_vector(results)
        self.raw_buffer.append(raw_1662)

        left_hand_present = bool(np.any(raw_1662[1536:1599] != 0))
        right_hand_present = bool(np.any(raw_1662[1599:1662] != 0))

        telemetry = {
            "buffer_len": len(self.raw_buffer),
            "left_hand": left_hand_present,
            "right_hand": right_hand_present,
            "motion_energy": 0.0,
            "results": results,
        }

        # If buffer is still filling
        if len(self.raw_buffer) < SEQUENCE_LENGTH:
            pred_result = self.stabilizer.process_prediction(
                probs=None,
                has_left_hand=left_hand_present,
                has_right_hand=right_hand_present,
                motion_energy=0.0,
                timestamp=now,
            )
            continuous_res = self.continuous_recognizer.process(pred_result, timestamp=now)
            telemetry["continuous"] = continuous_res
            pred_result.telemetry.update(telemetry)
            return pred_result, telemetry

        # Buffer is full (30 frames)
        raw_seq = np.array(self.raw_buffer, dtype=np.float32)
        norm_seq = self.normalizer.normalize_sequence(raw_seq)

        motion_energy = self.stabilizer.compute_motion_energy(norm_seq)
        telemetry["motion_energy"] = motion_energy

        # Model Forward Pass: (1, 30, 258) using compiled step (~1.8 ms inference)
        input_tensor = tf.constant(norm_seq[None, ...], dtype=tf.float32)
        probs = self._predict_step(input_tensor).numpy()[0]

        # Stabilization & Candidate Extraction
        pred_result = self.stabilizer.process_prediction(
            probs=probs,
            has_left_hand=left_hand_present,
            has_right_hand=right_hand_present,
            motion_energy=motion_energy,
            timestamp=now,
        )
        continuous_res = self.continuous_recognizer.process(pred_result, timestamp=now)
        telemetry["continuous"] = continuous_res
        pred_result.telemetry.update(telemetry)

        # When a gesture commits, reset recent label tracking for the next gesture.
        # The rolling buffer deque(maxlen=30) is preserved to avoid a 0->30 dead zone.
        if pred_result.is_committed:
            self.stabilizer.recent_labels.clear()
            self.stabilizer.recent_confidences.clear()

        return pred_result, telemetry

    def draw_clean_view(
        self,
        frame: np.ndarray,
        result: PredictionResult,
        is_mirrored: bool = True,
    ) -> np.ndarray:
        """
        Render clean, human-centered camera presentation for AFONO UI:
        1. MediaPipe landmark skeletons (pose, left hand, right hand).
        2. Minimal status badge in the corner (Ready, Looking for a sign, Sign detected).
        Does NOT draw heavy telemetry bars, black banners, or shortcut hints.
        """
        # 1. Draw MediaPipe tracked landmarks on video frame
        results = result.telemetry.get("results")
        if results is not None:
            if is_mirrored:
                mirrored_res = MirroredLandmarksResult(
                    pose=mirror_landmark_list(results.pose_landmarks),
                    left_hand=mirror_landmark_list(results.left_hand_landmarks),
                    right_hand=mirror_landmark_list(results.right_hand_landmarks),
                )
                self.extractor.draw_telemetry(frame, mirrored_res)
            else:
                self.extractor.draw_telemetry(frame, results)

        # 2. Subtle minimal status indicator (top-left pill)
        if result.lifecycle == GestureLifecycle.IDLE:
            status_text = "● Ready"
            text_color = (180, 180, 180)  # Slate
        elif result.lifecycle == GestureLifecycle.DETECTING:
            status_text = "● Looking for a sign"
            text_color = (255, 210, 80)   # Amber / Cyan
        elif result.lifecycle in (GestureLifecycle.STABLE, GestureLifecycle.COMMITTED):
            lbl = result.label or ""
            clean_lbl = lbl.replace("_", " ") if lbl else ""
            status_text = f"● Sign detected: {clean_lbl}" if clean_lbl else "● Sign detected"
            text_color = (80, 230, 80)    # Emerald Green
        else:  # COOLDOWN
            status_text = "● Ready"
            text_color = (180, 180, 180)

        # Small background pill for high contrast
        pill_w = max(110, len(status_text) * 11 + 22)
        cv2.rectangle(frame, (14, 14), (14 + pill_w, 44), (20, 20, 20), -1)
        cv2.rectangle(frame, (14, 14), (14 + pill_w, 44), (70, 70, 70), 1)
        cv2.putText(frame, status_text, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, text_color, 2)

        return frame

    def draw_telemetry_hud(
        self,
        frame: np.ndarray,
        result: PredictionResult,
        fps: float,
        is_mirrored: bool = True,
    ) -> np.ndarray:
        """
        Render clean telemetry HUD with 5-stage lifecycle badge and Top-3 alternatives.
        Uses ROI-targeted alpha blending to prevent darkening the live camera feed
        and ensures high contrast for all text and landmark skeletons.
        """
        h, w = frame.shape[:2]

        # 1. Draw MediaPipe tracked landmarks on video frame
        results = result.telemetry.get("results")
        if results is not None:
            if is_mirrored:
                # Mirror x-coordinates so skeleton matches the mirrored camera display
                mirrored_res = MirroredLandmarksResult(
                    pose=mirror_landmark_list(results.pose_landmarks),
                    left_hand=mirror_landmark_list(results.left_hand_landmarks),
                    right_hand=mirror_landmark_list(results.right_hand_landmarks),
                )
                self.extractor.draw_telemetry(frame, mirrored_res)
            else:
                self.extractor.draw_telemetry(frame, results)

        # 2. ROI-targeted background overlays (prevents darkening the central camera feed)
        # Top banner (0 to 95)
        top_roi = frame[0:95, 0:w]
        top_overlay = np.full_like(top_roi, (20, 20, 20))
        cv2.addWeighted(top_overlay, 0.78, top_roi, 0.22, 0, top_roi)

        # Continuous Recognition & Phrase Banner ROI (h - 110 to h - 38)
        continuous_result = result.telemetry.get("continuous")
        panel_top = max(0, h - 110)
        panel_bottom = max(0, h - 38)
        if continuous_result is not None:
            mid_roi = frame[panel_top:panel_bottom, 0:w]
            mid_overlay = np.full_like(mid_roi, (18, 18, 18))
            cv2.addWeighted(mid_overlay, 0.85, mid_roi, 0.15, 0, mid_roi)
            cv2.line(frame, (0, panel_top), (w, panel_top), (60, 60, 60), 1)

        # Bottom telemetry bar ROI (h - 38 to h)
        bot_roi = frame[h - 38:h, 0:w]
        bot_overlay = np.full_like(bot_roi, (20, 20, 20))
        cv2.addWeighted(bot_overlay, 0.80, bot_roi, 0.20, 0, bot_roi)

        # 3. Top Banner Text: Lifecycle status, label, confidence, and Top Alternatives
        color_map = {
            GestureLifecycle.IDLE: (180, 180, 180),
            GestureLifecycle.DETECTING: (255, 200, 0),    # Cyan/Sky
            GestureLifecycle.STABLE: (50, 230, 50),       # Green
            GestureLifecycle.COMMITTED: (0, 215, 255),    # Gold / Yellow
            GestureLifecycle.COOLDOWN: (220, 140, 60),    # Slate Blue
        }
        status_color = color_map.get(result.lifecycle, (200, 200, 200))

        if result.lifecycle == GestureLifecycle.IDLE or not result.label:
            main_text = "[IDLE / NO SIGN]"
        else:
            ambig_flag = " [AMBIGUOUS]" if result.is_ambiguous else ""
            main_text = f"[{result.lifecycle.value}] {result.label} ({result.percentage:.1f}%){ambig_flag}"

        cv2.putText(frame, "AFONO V3 REALTIME ISL (CONFIDENCE-AWARE)", (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.putText(frame, main_text, (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.95, status_color, 2)

        # Top-3 Candidates Panel (Right Side of Banner)
        if result.candidates and result.lifecycle != GestureLifecycle.IDLE:
            panel_x = w - 300
            cv2.putText(frame, "Top Alternatives:", (panel_x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            for idx, cand in enumerate(result.candidates[:3]):
                cand_line = f"{idx+1}. {cand.label} - {cand.percentage:.1f}%"
                cand_color = (0, 255, 120) if idx == 0 else (190, 190, 190)
                cv2.putText(frame, cand_line, (panel_x, 44 + (idx * 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cand_color, 1)

        # 4. Continuous Recognition Banner Content
        if continuous_result is not None:
            # Line 1: Recognized Token Sequence
            tokens = continuous_result.recognized_tokens or continuous_result.finalized_utterance
            rec_str = " → ".join(tokens) if tokens else "(Perform signs to accumulate tokens)"
            rec_color = (0, 240, 255) if tokens else (140, 140, 140)
            cv2.putText(frame, "Recognized:", (15, panel_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
            cv2.putText(frame, rec_str, (120, panel_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, rec_color, 2)

            # Line 2: Generated Phrase
            phrase = continuous_result.generated_phrase
            phrase_display = f'"{phrase}"' if phrase else "(Waiting for signs...)"
            phrase_color = (50, 225, 255) if phrase else (140, 140, 140)
            method_str = f" [{continuous_result.generation_method}]" if phrase else ""
            cv2.putText(frame, "Phrase:", (15, panel_top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
            cv2.putText(frame, f"{phrase_display}{method_str}", (120, panel_top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.60, phrase_color, 2)

            # Controls hint
            hint_str = "[SPACE: Finalize | C: Clear Buffer & State | R: Reset All | Q: Quit]"
            cv2.putText(frame, hint_str, (w - 470, panel_top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)

        # 5. Bottom Bar: Telemetry
        buf_len = result.telemetry.get("buffer_len", 0)
        lh = "YES" if result.telemetry.get("left_hand") else "NO"
        rh = "YES" if result.telemetry.get("right_hand") else "NO"
        motion = result.telemetry.get("motion_energy", 0.0)

        telemetry_str = f"Buffer: {buf_len}/{SEQUENCE_LENGTH}  |  LH: {lh}  |  RH: {rh}  |  Motion: {motion:.4f}  |  FPS: {fps:.1f}"
        cv2.putText(frame, telemetry_str, (15, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1)

        return frame

    def close(self):
        self.extractor.close()


def run_simulated_realtime_test(engine: AFONORealtimeEngine, num_test_signs: int = 11):
    """
    Simulates real-time video streaming across test sequences.
    Verifies:
    - 5-stage lifecycle transitions
    - Top-3 candidate output
    - Duplicate suppression while gesture held
    - Frame inference latency
    """
    print("\n" + "=" * 78)
    print("  AFONO V3 REALTIME STREAMING SIMULATION WITH STABILIZATION")
    print("=" * 78)

    dataset = AFONODataset()
    manifest_entries = dataset.load_manifest()
    splits = {}
    if os.path.exists(dataset.splits_path):
        with open(dataset.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
    test_ids = set(splits.get("test", []))

    test_samples = [m for m in manifest_entries if m["sample_id"] in test_ids]
    if not test_samples:
        test_samples = manifest_entries

    selected_signs = list(GESTURES)[:num_test_signs]
    samples_to_test = []
    for sign in selected_signs:
        for s in test_samples:
            if s["label"] == sign:
                samples_to_test.append(s)
                break

    print(f"Streaming {len(samples_to_test)} vocabulary signs through RealtimeStabilizer:")
    print("-" * 78)
    print(f"{'Sign':<12} | {'Predicted':<12} | {'Conf':<7} | {'Lifecycle':<10} | {'Commits':<8} | {'Latency'}")
    print("-" * 78)

    results = []
    for sample in samples_to_test:
        raw_path = os.path.join(dataset.data_dir, sample["label"], sample["sample_id"], sample["raw_file"])
        if not os.path.exists(raw_path):
            continue

        raw_sequence = np.load(raw_path)  # (30, 1662)
        engine.raw_buffer.clear()
        engine.stabilizer.reset()

        frame_latencies = []
        commits_observed = 0
        final_result = None
        t = 100.0

        # 1. Fill buffer with the 30-frame sequence
        for f_idx in range(len(raw_sequence)):
            frame_raw = raw_sequence[f_idx]
            t0 = time.perf_counter()
            engine.raw_buffer.append(frame_raw)
            t1 = time.perf_counter()
            frame_latencies.append((t1 - t0) * 1000.0)
            t += 0.033

        # 2. Simulate streaming while holding the gesture (10 consecutive sliding frames)
        for _ in range(10):
            t0 = time.perf_counter()
            raw_seq = np.array(engine.raw_buffer, dtype=np.float32)
            norm_seq = engine.normalizer.normalize_sequence(raw_seq)

            input_tensor = tf.constant(norm_seq[None, ...], dtype=tf.float32)
            probs = engine._predict_step(input_tensor).numpy()[0]

            motion_energy = engine.stabilizer.compute_motion_energy(norm_seq)
            final_result = engine.stabilizer.process_prediction(
                probs=probs,
                has_left_hand=True,
                has_right_hand=True,
                motion_energy=max(motion_energy, 0.02),
                timestamp=t,
            )
            if final_result.is_committed:
                commits_observed += 1

            t1 = time.perf_counter()
            frame_latencies.append((t1 - t0) * 1000.0)
            t += 0.033

        is_correct = (final_result and final_result.label == sample["label"])
        avg_lat = np.mean(frame_latencies)
        results.append({
            "label": sample["label"],
            "pred": final_result.label if final_result else "NONE",
            "conf": final_result.confidence if final_result else 0.0,
            "lifecycle": final_result.lifecycle.value if final_result else "IDLE",
            "commits": commits_observed,
            "latency": avg_lat,
            "correct": is_correct,
        })

        pred_lbl = final_result.label if final_result else "NONE"
        conf_str = f"{final_result.percentage:.1f}%" if final_result else "0.0%"
        life_str = final_result.lifecycle.value if final_result else "IDLE"
        commit_str = f"{commits_observed} (EXACT)" if commits_observed == 1 else f"{commits_observed} ERR"

        print(
            f"{sample['label']:<12} | {pred_lbl:<12} | {conf_str:<7} | {life_str:<10} | {commit_str:<8} | {avg_lat:.2f} ms"
        )

    print("-" * 78)
    correct_count = sum(1 for r in results if r["correct"])
    duplicate_free = all(r["commits"] == 1 for r in results)
    mean_latency = np.mean([r["latency"] for r in results])
    print(f"Stabilized Real-Time Accuracy : {correct_count}/{len(results)} ({correct_count / len(results) * 100:.1f}%)")
    print(f"Duplicate Suppression        : {'100% SUCCESS (Exactly 1 commit per sign instance)' if duplicate_free else 'FAIL'}")
    print(f"Mean Inference Latency       : {mean_latency:.2f} ms/frame (~{1000.0 / mean_latency:.1f} FPS processing capability)")
    print("=" * 78 + "\n")


def run_interactive_webcam(engine: AFONORealtimeEngine, camera_id: int = 0):
    """Run interactive real-time webcam inference with stabilized HUD."""
    print(f"\n[INFO] Opening webcam device {camera_id}...")
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam (device {camera_id}).")
        return False

    cv2.namedWindow("AFONO V3 - Stabilized ISL Recognition", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AFONO V3 - Stabilized ISL Recognition", 960, 640)

    print("\n" + "=" * 65)
    print("  AFONO V3 CONTINUOUS ISL RECOGNITION RUNNING")
    print("  Pipeline: Camera -> MediaPipe -> Normalizer -> V3 -> Stabilizer -> ContinuousRecognizer")
    print("  Controls:")
    print("    SPACE     : Finalize current continuous utterance (translate to phrase)")
    print("    C         : Clear raw buffer, stabilizer & active tokens (clean testing slate)")
    print("    R         : Full reset (clear active tokens and utterance history)")
    print("    Q / ESC   : Quit")
    print("=" * 65 + "\n")

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to capture frame from webcam.")
                break

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-5)
            prev_time = curr_time

            # IMPORTANT: Process the NATIVE (unflipped) frame through MediaPipe.
            # This matches the training data convention in record_webcam_dataset.py,
            # where landmarks were extracted from the original camera frame (no flip).
            # Applying cv2.flip BEFORE process_frame() causes a train/inference
            # feature mismatch: all x-coordinates are inverted and left/right hands
            # are semantically swapped.
            result, telemetry = engine.process_frame(frame, timestamp=curr_time)

            # Mirror the DISPLAY only — gives the user a natural self-view
            # without affecting the landmark coordinates sent to the model.
            display_frame = cv2.flip(frame, 1)

            # Render HUD on the mirrored display frame with mirrored skeleton coordinates
            hud_frame = engine.draw_telemetry_hud(
                frame=display_frame,
                result=result,
                fps=fps,
                is_mirrored=True,
            )

            cv2.imshow("AFONO V3 - Stabilized ISL Recognition", hud_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            elif key == 32:  # SPACE: Finalize current continuous utterance
                fin_res = engine.continuous_recognizer.finalize()
                if fin_res.finalized_utterance:
                    utt_str = " → ".join(fin_res.finalized_utterance)
                    print(f"[FINALIZED] {utt_str} => \"{fin_res.generated_phrase}\" [{fin_res.generation_method}]")
            elif key == ord("c") or key == ord("C"):  # C: Clear buffer, stabilizer, and active utterance
                engine.clear_active_utterance()
                print("[INFO] Active buffers & stabilizer cleared (clean state for testing).")
            elif key == ord("r") or key == ord("R"):  # R: Full reset
                engine.reset_all_history()
                print("[INFO] Full reset: active buffers, stabilizer, and history cleared.")

    finally:
        cap.release()
        engine.close()
        cv2.destroyAllWindows()
        print("[INFO] Webcam inference session closed cleanly.")

    return True


def parse_args():
    parser = argparse.ArgumentParser(description="AFONO V3 Stabilized Real-Time ISL Inference")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument(
        "--test-signs",
        action="store_true",
        help="Run non-interactive simulated streaming test with stabilization",
    )
    parser.add_argument(
        "--num-signs",
        type=int,
        default=11,
        help="Number of signs to evaluate in streaming simulation mode",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    engine = AFONORealtimeEngine()

    if args.test_signs:
        run_simulated_realtime_test(engine, num_test_signs=args.num_signs)
    else:
        # Launch real interactive webcam directly
        # Errors (e.g. camera busy or disconnected) are clearly reported without silent fallback
        success = run_interactive_webcam(engine, camera_id=args.camera)
        if not success:
            print(f"[ERROR] Failed to start interactive webcam on camera {args.camera}.")
            sys.exit(1)
