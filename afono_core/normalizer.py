"""
afono_core.normalizer
---------------------
Robust Landmark Normalization Engine.

Solves the critical domain-mismatch problem between benchmark datasets
(full-body standing signers with hips visible) and real-world laptop webcams
(seated signers where hips are occluded below the frame).

Modes:
- UPPER_BODY (Default, Robust): Anchors to the shoulder midpoint (sternum).
  Upper-body landmarks, head, arms, and wrists remain invariant to distance
  and framing, with zero dependency on hip visibility.
- V2_LEGACY: Exact hip-centered normalization used by the previous V2 baseline,
  preserved for backwards compatibility and regression testing.
"""

import numpy as np
from typing import Union, Optional

from .config import (
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    POSE_SIZE,
    HAND_SIZE,
    NormalizationMode,
)


class RobustNormalizer:
    """Configurable normalization engine for MediaPipe landmark sequences."""

    def __init__(self, mode: Union[NormalizationMode, str] = NormalizationMode.UPPER_BODY):
        if isinstance(mode, str):
            mode = NormalizationMode(mode)
        self.mode = mode

    def normalize_sequence(
        self,
        sequence: np.ndarray,
        mode: Optional[Union[NormalizationMode, str]] = None,
    ) -> np.ndarray:
        """
        Normalize a temporal sequence of landmarks.

        Args:
            sequence: Raw sequence array of shape (SEQUENCE_LENGTH, RAW_FEATURE_SIZE)
                      typically (30, 1662).
            mode: Optional override for normalization mode.

        Returns:
            Normalized array of shape (SEQUENCE_LENGTH, FEATURE_SIZE), typically (30, 258).
        """
        active_mode = NormalizationMode(mode) if mode is not None else self.mode

        sequence = np.asarray(sequence, dtype=np.float32)

        if sequence.ndim != 2 or sequence.shape != (SEQUENCE_LENGTH, RAW_FEATURE_SIZE):
            raise ValueError(
                f"Expected raw sequence shape ({SEQUENCE_LENGTH}, {RAW_FEATURE_SIZE}), "
                f"got {sequence.shape}"
            )

        # Decompose 1662 raw vector into components
        # Pose: [0:132] -> (30, 33, 4)
        pose = sequence[:, :132].reshape(SEQUENCE_LENGTH, 33, 4).copy()
        # Left Hand: [1536:1599] -> (30, 21, 3)
        left_hand = sequence[:, 1536:1599].reshape(SEQUENCE_LENGTH, 21, 3).copy()
        # Right Hand: [1599:1662] -> (30, 21, 3)
        right_hand = sequence[:, 1599:1662].reshape(SEQUENCE_LENGTH, 21, 3).copy()

        pose_xyz = pose[:, :, :3]
        pose_vis = pose[:, :, 3:4]  # Keep visibility untouched

        # ======================================================================
        # SCALE CALCULATION (Inter-shoulder distance)
        # ======================================================================
        # Landmark 11 = Left Shoulder, Landmark 12 = Right Shoulder
        shoulder_dist = np.linalg.norm(pose_xyz[:, 11, :] - pose_xyz[:, 12, :], axis=1)
        # Numerical guard: if shoulders are collapsed or missing, use fallback scale 1.0
        shoulder_dist[shoulder_dist < 1e-5] = 1.0
        scale = shoulder_dist[:, None, None]

        # ======================================================================
        # ANCHOR SELECTION & POSE NORMALIZATION
        # ======================================================================
        if active_mode == NormalizationMode.UPPER_BODY:
            # Anchor: Midpoint between shoulders (upper sternum / chest center)
            # Guarantees 100% stability on laptop webcams regardless of desk occlusion.
            anchor = (pose_xyz[:, 11, :] + pose_xyz[:, 12, :]) / 2.0  # (30, 3)
            pose_xyz -= anchor[:, None, :]
            pose_xyz /= scale

        elif active_mode == NormalizationMode.V2_LEGACY:
            # Legacy Anchor: Midpoint between hips (23=left hip, 24=right hip)
            hip_mid = (pose_xyz[:, 23, :] + pose_xyz[:, 24, :]) / 2.0
            pose_xyz -= hip_mid[:, None, :]
            pose_xyz /= scale
        else:
            raise ValueError(f"Unsupported normalization mode: {active_mode}")

        pose_normalized = np.concatenate([pose_xyz, pose_vis], axis=2)  # (30, 33, 4)

        # ======================================================================
        # HAND NORMALIZATION
        # ======================================================================
        # Hands are normalized relative to wrist, then scaled by body scale
        # If no hand is detected in a frame, coordinates remain strictly zeros.

        # Left Hand
        left_detected = np.any(np.abs(left_hand) > 1e-7, axis=(1, 2))
        if np.any(left_detected):
            left_wrist = left_hand[:, 0, :].copy()
            left_hand[left_detected] -= left_wrist[left_detected, None, :]
            left_hand[left_detected] /= scale[left_detected]

        # Right Hand
        right_detected = np.any(np.abs(right_hand) > 1e-7, axis=(1, 2))
        if np.any(right_detected):
            right_wrist = right_hand[:, 0, :].copy()
            right_hand[right_detected] -= right_wrist[right_detected, None, :]
            right_hand[right_detected] /= scale[right_detected]

        # ======================================================================
        # CONCATENATE INTO 258-FEATURE VECTOR
        # ======================================================================
        normalized_sequence = np.concatenate(
            [
                pose_normalized.reshape(SEQUENCE_LENGTH, POSE_SIZE),
                left_hand.reshape(SEQUENCE_LENGTH, HAND_SIZE),
                right_hand.reshape(SEQUENCE_LENGTH, HAND_SIZE),
            ],
            axis=1,
        ).astype(np.float32)

        return normalized_sequence

    def normalize_frame(
        self,
        frame: np.ndarray,
        mode: Optional[Union[NormalizationMode, str]] = None,
    ) -> np.ndarray:
        """
        Normalize a single raw 1662 frame.
        Useful for streaming or step-by-step frame processing.

        Args:
            frame: 1D array of shape (RAW_FEATURE_SIZE,) = (1662,)

        Returns:
            1D array of shape (FEATURE_SIZE,) = (258,)
        """
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (RAW_FEATURE_SIZE,):
            raise ValueError(f"Expected frame shape ({RAW_FEATURE_SIZE},), got {frame.shape}")

        # Tile to dummy sequence and normalize
        dummy_seq = np.repeat(frame[None, :], SEQUENCE_LENGTH, axis=0)
        norm_seq = self.normalize_sequence(dummy_seq, mode=mode)
        return norm_seq[0]


# Convenience functional API
_default_normalizer = RobustNormalizer(NormalizationMode.UPPER_BODY)
_legacy_normalizer = RobustNormalizer(NormalizationMode.V2_LEGACY)


def normalize_sequence(
    sequence: np.ndarray,
    mode: Union[NormalizationMode, str] = NormalizationMode.UPPER_BODY,
) -> np.ndarray:
    """Convenience function for sequence normalization."""
    if mode == NormalizationMode.UPPER_BODY or mode == "upper_body":
        return _default_normalizer.normalize_sequence(sequence, mode=NormalizationMode.UPPER_BODY)
    return _legacy_normalizer.normalize_sequence(sequence, mode=NormalizationMode.V2_LEGACY)


def normalize_frame(
    frame: np.ndarray,
    mode: Union[NormalizationMode, str] = NormalizationMode.UPPER_BODY,
) -> np.ndarray:
    """Convenience function for single-frame normalization."""
    if mode == NormalizationMode.UPPER_BODY or mode == "upper_body":
        return _default_normalizer.normalize_frame(frame, mode=NormalizationMode.UPPER_BODY)
    return _legacy_normalizer.normalize_frame(frame, mode=NormalizationMode.V2_LEGACY)
