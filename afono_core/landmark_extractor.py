"""
afono_core.landmark_extractor
-----------------------------
MediaPipe Holistic landmark extraction wrapper.
Extracts pose, hands, and face coordinates with deterministic ordering
and robust missing-landmark handling.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Dict, Any, Optional

from .config import (
    POSE_SIZE,
    FACE_SIZE,
    HAND_SIZE,
    RAW_FEATURE_SIZE,
)


class LandmarkExtractor:
    """Wrapper around MediaPipe Holistic providing structured, robust feature extraction."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
    ):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=False,
            refine_face_landmarks=False,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Any]:
        """
        Process a BGR video frame through MediaPipe Holistic.

        Args:
            frame_bgr: Input image in OpenCV BGR format.

        Returns:
            rgb_frame: Processed frame in RGB.
            results: MediaPipe detection results object.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.holistic.process(rgb)
        rgb.flags.writeable = True
        return rgb, results

    @staticmethod
    def extract_raw_components(results: Any) -> Dict[str, np.ndarray]:
        """
        Extract individual landmark groups into structured NumPy arrays.

        Returns:
            Dictionary containing:
                'pose': (33, 4) float32 [x, y, z, visibility]
                'face': (468, 3) float32 [x, y, z]
                'left_hand': (21, 3) float32 [x, y, z]
                'right_hand': (21, 3) float32 [x, y, z]
        """
        # Pose (33 x 4)
        if results.pose_landmarks:
            pose = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
                dtype=np.float32,
            )
        else:
            pose = np.zeros((33, 4), dtype=np.float32)

        # Face (468 x 3)
        if results.face_landmarks:
            face = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark],
                dtype=np.float32,
            )
        else:
            face = np.zeros((468, 3), dtype=np.float32)

        # Left Hand (21 x 3)
        if results.left_hand_landmarks:
            lh = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
                dtype=np.float32,
            )
        else:
            lh = np.zeros((21, 3), dtype=np.float32)

        # Right Hand (21 x 3)
        if results.right_hand_landmarks:
            rh = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
                dtype=np.float32,
            )
        else:
            rh = np.zeros((21, 3), dtype=np.float32)

        return {
            "pose": pose,
            "face": face,
            "left_hand": lh,
            "right_hand": rh,
        }

    @classmethod
    def extract_raw_vector(cls, results: Any) -> np.ndarray:
        """
        Flatten all landmark groups into the standard 1662-feature raw vector.
        Matching INCLUDE dataset storage layout:
            [0:132]     - Pose
            [132:1536]  - Face
            [1536:1599] - Left Hand
            [1599:1662] - Right Hand
        """
        components = cls.extract_raw_components(results)
        return np.concatenate(
            [
                components["pose"].flatten(),
                components["face"].flatten(),
                components["left_hand"].flatten(),
                components["right_hand"].flatten(),
            ],
            axis=0,
        ).astype(np.float32)

    def draw_telemetry(self, frame: np.ndarray, results: Any) -> None:
        """Draw landmark meshes on frame for HUD display."""
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
            )
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
            )
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
            )

    def close(self):
        """Release underlying MediaPipe Holistic resources."""
        if hasattr(self, "holistic") and self.holistic is not None:
            self.holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
