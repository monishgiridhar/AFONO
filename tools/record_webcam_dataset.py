"""
tools.record_webcam_dataset
---------------------------
AFONO Interactive Webcam Data Collection Tool.

Enables systematic collection of real-world Indian Sign Language (ISL) sequences
for cross-domain evaluation and webcam robustness validation.

Features:
- Records across all 11 ISL vocabulary classes.
- Captures rich metadata per sample (signer, lighting, distance, background, timestamp).
- Visual HUD telemetry with live MediaPipe landmarks and countdown.
- Validates every sequence before writing:
    * Raw shape must be (30, 1662)
    * Normalized shape must be (30, 258)
    * Zero NaNs, zero Infs
- Saves structured sequences with an aggregate JSONL manifest.
- Includes a non-interactive `--verify-sample` flag for automated pipeline tests.
"""

import os
import sys
import time
import json
import uuid
import argparse
from datetime import datetime
import cv2
import numpy as np
from mediapipe.framework.formats import landmark_pb2

# Ensure afono_core is importable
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
    NormalizationMode,
)
from afono_core.landmark_extractor import LandmarkExtractor
from afono_core.normalizer import RobustNormalizer
from afono_core.validator import PipelineValidator, CompatibilityError


# Available metadata option cycles
LIGHTING_OPTIONS = ["normal", "bright", "dim"]
DISTANCE_OPTIONS = ["medium (~0.8m)", "close (~0.5m)", "far (~1.2m)"]
BACKGROUND_OPTIONS = ["room", "plain", "cluttered"]


def _mirror_landmarks_for_display(landmarks_proto):
    """Mirror landmark x-coordinates (x -> 1.0 - x) for drawing on mirrored camera preview."""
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


class MirroredResultsDisplay:
    def __init__(self, pose=None, left_hand=None, right_hand=None, face=None):
        self.pose_landmarks = pose
        self.left_hand_landmarks = left_hand
        self.right_hand_landmarks = right_hand
        self.face_landmarks = face


class WebcamDatasetRecorder:
    """Manages live recording, validation, and storage of ISL webcam samples."""

    def __init__(
        self,
        camera_id: int = 0,
        output_dir: str = WEBCAM_DATA_DIR,
        signer_id: str = "signer_1",
        initial_gesture: str = None,
        normalizer_mode: NormalizationMode = NormalizationMode.UPPER_BODY,
    ):
        self.camera_id = camera_id
        self.output_dir = output_dir
        self.signer_id = signer_id
        self.normalizer = RobustNormalizer(mode=normalizer_mode)
        self.validator = PipelineValidator()

        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        # Active metadata parameters
        self.lighting_idx = 0
        self.distance_idx = 0
        self.background_idx = 0
        if initial_gesture and initial_gesture in GESTURES:
            self.selected_gesture_idx = GESTURES.index(initial_gesture)
        else:
            self.selected_gesture_idx = 0

        # Sample counter per gesture in this session
        self.session_counts = {g: 0 for g in GESTURES}

        os.makedirs(self.output_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.output_dir, "manifest.jsonl")

    @property
    def current_gesture(self) -> str:
        return GESTURES[self.selected_gesture_idx]

    @property
    def current_lighting(self) -> str:
        return LIGHTING_OPTIONS[self.lighting_idx]

    @property
    def current_distance(self) -> str:
        return DISTANCE_OPTIONS[self.distance_idx]

    @property
    def current_background(self) -> str:
        return BACKGROUND_OPTIONS[self.background_idx]

    def save_sample(
        self,
        raw_sequence: np.ndarray,
        normalized_sequence: np.ndarray,
        gesture: str,
        fps: float,
    ) -> str:
        """
        Validate and save recorded raw and normalized sequences with metadata.

        Returns:
            sample_dir: Absolute path of saved sample folder.
        """
        # Strict pre-write validation
        self.validator.validate_raw_sequence(raw_sequence)
        self.validator.validate_normalized_sequence(normalized_sequence)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        sample_id = f"{gesture}_{self.signer_id}_{timestamp_str}_{uuid.uuid4().hex[:6]}"

        gesture_dir = os.path.join(self.output_dir, gesture)
        sample_dir = os.path.join(gesture_dir, sample_id)
        os.makedirs(sample_dir, exist_ok=True)

        raw_path = os.path.join(sample_dir, "raw_sequence.npy")
        norm_path = os.path.join(sample_dir, "normalized_sequence.npy")
        meta_path = os.path.join(sample_dir, "metadata.json")

        np.save(raw_path, raw_sequence.astype(np.float32))
        np.save(norm_path, normalized_sequence.astype(np.float32))

        metadata = {
            "sample_id": sample_id,
            "session_id": self.session_id,
            "label": gesture,
            "label_idx": GESTURES.index(gesture),
            "signer_id": self.signer_id,
            "lighting_condition": self.current_lighting,
            "camera_distance": self.current_distance,
            "background_condition": self.current_background,
            "timestamp": datetime.now().isoformat(),
            "sequence_length": SEQUENCE_LENGTH,
            "raw_feature_size": RAW_FEATURE_SIZE,
            "normalized_feature_size": FEATURE_SIZE,
            "normalization_mode": self.normalizer.mode.value,
            "camera_id": self.camera_id,
            "recorded_fps": round(fps, 2),
            "raw_file": os.path.basename(raw_path),
            "normalized_file": os.path.basename(norm_path),
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # Append to dataset manifest
        manifest_entry = dict(metadata)
        manifest_entry["sample_path"] = os.path.relpath(sample_dir, self.output_dir)
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(manifest_entry) + "\n")

        self.session_counts[gesture] += 1
        return sample_dir

    def run_verification(self, gesture: str = "Hello") -> bool:
        """
        Non-interactive verification:
        Opens camera, captures 30 frames, extracts features, normalizes,
        validates, writes to disk, and tests re-loading.
        """
        print(f"\n[VERIFY] Starting non-interactive capture test for '{gesture}'...")
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[ERROR] Could not open camera {self.camera_id}")
            return False

        extractor = LandmarkExtractor()
        raw_frames = []

        start_time = time.time()
        print(f"[VERIFY] Recording {SEQUENCE_LENGTH} frames from webcam...")

        # Warm up camera with a few initial frames
        for _ in range(5):
            cap.read()

        for i in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()
            if not ret:
                print(f"[ERROR] Failed to read frame {i} from camera.")
                cap.release()
                extractor.close()
                return False

            _, results = extractor.process_frame(frame)
            raw_vector = extractor.extract_raw_vector(results)
            raw_frames.append(raw_vector)

        duration = time.time() - start_time
        fps = SEQUENCE_LENGTH / max(duration, 0.001)

        cap.release()
        extractor.close()

        raw_sequence = np.stack(raw_frames, axis=0).astype(np.float32)
        print(f"[VERIFY] Raw sequence extracted: shape={raw_sequence.shape}, fps={fps:.1f}")

        # Normalize
        normalized_sequence = self.normalizer.normalize_sequence(raw_sequence)
        print(f"[VERIFY] Normalized sequence: shape={normalized_sequence.shape}")

        # Save
        saved_dir = self.save_sample(raw_sequence, normalized_sequence, gesture, fps)
        print(f"[VERIFY] Sample successfully written to: {saved_dir}")

        # Re-load and verify
        loaded_raw = np.load(os.path.join(saved_dir, "raw_sequence.npy"))
        loaded_norm = np.load(os.path.join(saved_dir, "normalized_sequence.npy"))
        with open(os.path.join(saved_dir, "metadata.json"), "r") as f:
            loaded_meta = json.load(f)

        assert loaded_raw.shape == (SEQUENCE_LENGTH, RAW_FEATURE_SIZE)
        assert loaded_norm.shape == (SEQUENCE_LENGTH, FEATURE_SIZE)
        assert loaded_meta["label"] == gesture
        assert np.all(np.isfinite(loaded_raw))
        assert np.all(np.isfinite(loaded_norm))

        print(f"[VERIFY SUCCESS] Sample verified and re-loaded cleanly!")
        return True

    def run_interactive(self) -> None:
        """Launch interactive GUI recorder with live HUD telemetry."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[ERROR] Unable to open camera {self.camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        extractor = LandmarkExtractor()

        print("\n" + "=" * 65)
        print("  AFONO WEBCAM DATASET RECORDER")
        print("=" * 65)
        print("Controls:")
        print("  SPACE / R : Start recording 30 frames for active gesture")
        print("  N / RIGHT : Next gesture")
        print("  P / LEFT  : Previous gesture")
        print("  0-9, -    : Quick-select gesture index")
        print("  L         : Cycle lighting (normal/bright/dim)")
        print("  D         : Cycle distance (medium/close/far)")
        print("  B         : Cycle background (room/plain/cluttered)")
        print("  Q / ESC   : Exit recorder")
        print("=" * 65 + "\n")

        recording_state = "IDLE"  # IDLE, COUNTDOWN, RECORDING
        countdown_start = 0
        recorded_frames = []
        status_message = "Ready. Press SPACE to record."
        status_color = (0, 255, 120)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Camera frame dropped.")
                    break

                h, w = frame.shape[:2]

                # Process unmirrored frame through MediaPipe for accurate left/right chirality
                _, results = extractor.process_frame(frame)

                # Visual preview mirrored for natural user orientation
                preview = cv2.flip(frame, 1)

                # Draw landmark mesh on mirrored preview using display coordinates
                mirrored_disp = MirroredResultsDisplay(
                    pose=_mirror_landmarks_for_display(results.pose_landmarks),
                    left_hand=_mirror_landmarks_for_display(results.left_hand_landmarks),
                    right_hand=_mirror_landmarks_for_display(results.right_hand_landmarks),
                    face=None,
                )
                extractor.draw_telemetry(preview, mirrored_disp)

                current_time = time.time()

                # State: COUNTDOWN
                if recording_state == "COUNTDOWN":
                    elapsed = current_time - countdown_start
                    remaining = int(3.0 - elapsed) + 1
                    if remaining <= 0:
                        recording_state = "RECORDING"
                        recorded_frames = []
                        rec_start_time = time.time()
                    else:
                        # Big countdown overlay
                        overlay = preview.copy()
                        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
                        cv2.addWeighted(overlay, 0.4, preview, 0.6, 0, preview)
                        cv2.putText(
                            preview,
                            f"GET READY: {self.current_gesture.upper()}",
                            (w // 2 - 250, h // 2 - 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 255, 255),
                            3,
                        )
                        cv2.putText(
                            preview,
                            str(remaining),
                            (w // 2 - 30, h // 2 + 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            3.0,
                            (0, 255, 120),
                            6,
                        )

                # State: RECORDING
                elif recording_state == "RECORDING":
                    raw_vector = extractor.extract_raw_vector(results)
                    recorded_frames.append(raw_vector)

                    # Recording HUD border and progress
                    cv2.rectangle(preview, (0, 0), (w, h), (0, 0, 255), 6)
                    progress_ratio = len(recorded_frames) / SEQUENCE_LENGTH
                    bar_w = int(progress_ratio * (w - 40))
                    cv2.rectangle(preview, (20, h - 35), (w - 20, h - 15), (50, 50, 50), -1)
                    cv2.rectangle(preview, (20, h - 35), (20 + bar_w, h - 15), (0, 0, 255), -1)

                    cv2.putText(
                        preview,
                        f"RECORDING [{len(recorded_frames)}/{SEQUENCE_LENGTH}]",
                        (30, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                    )

                    if len(recorded_frames) >= SEQUENCE_LENGTH:
                        fps = SEQUENCE_LENGTH / max(time.time() - rec_start_time, 0.001)
                        raw_seq = np.stack(recorded_frames, axis=0).astype(np.float32)

                        # Data Quality Check: calculate active frames
                        lh_active = int(np.sum(np.any(raw_seq[:, 1536:1599] != 0, axis=1)))
                        rh_active = int(np.sum(np.any(raw_seq[:, 1599:1662] != 0, axis=1)))
                        rh_pct = (rh_active / SEQUENCE_LENGTH) * 100.0
                        lh_pct = (lh_active / SEQUENCE_LENGTH) * 100.0

                        if self.current_gesture == "Doctor":
                            if rh_pct >= 95.0:
                                quality_tag = f"RH: {rh_pct:.0f}% [PASS >=95%]"
                                status_color = (0, 255, 120)
                            elif rh_pct >= 85.0:
                                quality_tag = f"RH: {rh_pct:.0f}% [SUBOPTIMAL <95%]"
                                status_color = (0, 215, 255)
                            else:
                                quality_tag = f"RH: {rh_pct:.0f}% [WARNING: LOW RH]"
                                status_color = (0, 69, 255)
                        else:
                            quality_tag = f"RH: {rh_pct:.0f}% | LH: {lh_pct:.0f}%"
                            status_color = (0, 255, 120)

                        try:
                            norm_seq = self.normalizer.normalize_sequence(raw_seq)
                            saved_dir = self.save_sample(
                                raw_seq, norm_seq, self.current_gesture, fps
                            )
                            status_message = f"Saved: {self.current_gesture} (#{self.session_counts[self.current_gesture]}) | {quality_tag}"
                            print(f"[SAVED] {status_message} -> {saved_dir}")
                        except Exception as e:
                            status_message = f"Validation Error: {e}"
                            status_color = (0, 0, 255)
                            print(f"[ERROR] {status_message}")

                        recording_state = "IDLE"

                # Top Telemetry Header Panel
                cv2.rectangle(preview, (0, 0), (w, 100), (25, 20, 30), -1)

                # Selected Gesture & Index
                cv2.putText(
                    preview,
                    f"Sign [{self.selected_gesture_idx+1}/{NUM_CLASSES}]: {self.current_gesture}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (0, 255, 255),
                    2,
                )

                # Metadata Telemetry
                meta_str = (
                    f"Signer: {self.signer_id}  |  "
                    f"Light: {self.current_lighting}  |  "
                    f"Dist: {self.current_distance}  |  "
                    f"Bg: {self.current_background}"
                )
                cv2.putText(
                    preview,
                    meta_str,
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 200, 200),
                    1,
                )

                # Status Message
                cv2.putText(
                    preview,
                    status_message,
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    status_color,
                    2,
                )

                # Right Counter Panel
                counter_text = f"Session Total: {sum(self.session_counts.values())}"
                cv2.putText(
                    preview,
                    counter_text,
                    (w - 240, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("AFONO - Indian Sign Language Dataset Recorder", preview)

                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):  # ESC or Q
                    break
                elif key == 32 or key == ord("r"):  # SPACE or R
                    if recording_state == "IDLE":
                        recording_state = "COUNTDOWN"
                        countdown_start = time.time()
                elif key == ord("n") or key == 83:  # N or Right Arrow
                    self.selected_gesture_idx = (self.selected_gesture_idx + 1) % NUM_CLASSES
                elif key == ord("p") or key == 81:  # P or Left Arrow
                    self.selected_gesture_idx = (self.selected_gesture_idx - 1) % NUM_CLASSES
                elif key == ord("l"):  # Cycle Lighting
                    self.lighting_idx = (self.lighting_idx + 1) % len(LIGHTING_OPTIONS)
                elif key == ord("d"):  # Cycle Distance
                    self.distance_idx = (self.distance_idx + 1) % len(DISTANCE_OPTIONS)
                elif key == ord("b"):  # Cycle Background
                    self.background_idx = (self.background_idx + 1) % len(BACKGROUND_OPTIONS)
                elif ord("0") <= key <= ord("9"):
                    target_idx = key - ord("0")
                    if target_idx < NUM_CLASSES:
                        self.selected_gesture_idx = target_idx
                elif key == ord("-"):
                    if 10 < NUM_CLASSES:
                        self.selected_gesture_idx = 10

        finally:
            cap.release()
            extractor.close()
            cv2.destroyAllWindows()
            print("\n[RECORDER CLOSED] Session summary:")
            for g, count in self.session_counts.items():
                if count > 0:
                    print(f"  {g:<12}: {count} samples")
            print(f"Total session samples: {sum(self.session_counts.values())}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="AFONO ISL Webcam Dataset Recorder")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--signer", type=str, default="signer_1", help="Signer ID")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=WEBCAM_DATA_DIR,
        help="Directory to save dataset",
    )
    parser.add_argument(
        "--verify-sample",
        action="store_true",
        help="Non-interactive test: capture, validate, and verify 1 sample then exit.",
    )
    parser.add_argument(
        "--gesture",
        type=str,
        default=None,
        choices=GESTURES,
        help="Target/initial gesture (e.g. Doctor, Allergy)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    recorder = WebcamDatasetRecorder(
        camera_id=args.camera,
        output_dir=args.output_dir,
        signer_id=args.signer,
        initial_gesture=args.gesture,
    )

    if args.verify_sample:
        target_g = args.gesture if args.gesture else "Hello"
        success = recorder.run_verification(gesture=target_g)
        sys.exit(0 if success else 1)
    else:
        recorder.run_interactive()
