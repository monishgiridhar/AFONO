"""
afono_core.config
-----------------
Centralized configuration parameters for the AFONO pipeline.
Ensures identical parameters are shared across extraction, preprocessing, training,
evaluation, and real-time webcam inference.
"""

import os
from enum import Enum


class NormalizationMode(str, Enum):
    """Supported landmark normalization strategies."""
    UPPER_BODY = "upper_body"      # Shoulder/chest centered (webcam robust, hip-invariant)
    V2_LEGACY = "v2_legacy"        # Hip-centered legacy mode (for exact V2 baseline evaluation)


class GestureLifecycle(str, Enum):
    """
    Five-stage lifecycle for real-time ISL recognition:
    - IDLE: No hands visible or motion below threshold (no meaningful gesture).
    - DETECTING: Active signing motion, accumulating frames, stabilizing.
    - STABLE: Confident prediction maintained consistently across temporal stability window.
    - COMMITTED: Event triggered once; sign committed as recognized vocabulary token.
    - COOLDOWN: Holding period preventing duplicate re-emission while the gesture is held.
    """
    IDLE = "IDLE"
    DETECTING = "DETECTING"
    STABLE = "STABLE"
    COMMITTED = "COMMITTED"
    COOLDOWN = "COOLDOWN"


# ==============================================================================
# VOCABULARY & CLASSES
# ==============================================================================

GESTURES = [
    "Accident",
    "Allergy",
    "Doctor",
    "Hello",
    "Help",
    "Love",
    "Money",
    "Pain",
    "Police",
    "Thank_you",
    "Wait",
]

NUM_CLASSES = len(GESTURES)

LABEL_MAP = {i: gesture for i, gesture in enumerate(GESTURES)}
INVERSE_LABEL_MAP = {gesture: i for i, gesture in enumerate(GESTURES)}


# ==============================================================================
# TEMPORAL & SPATIAL DIMENSIONS
# ==============================================================================

SEQUENCE_LENGTH = 30  # Frames per temporal gesture sequence

# Feature counts per frame
POSE_LANDMARKS = 33
POSE_CHANNELS = 4  # (x, y, z, visibility)
POSE_SIZE = POSE_LANDMARKS * POSE_CHANNELS  # 132

FACE_LANDMARKS = 468
FACE_CHANNELS = 3  # (x, y, z)
FACE_SIZE = FACE_LANDMARKS * FACE_CHANNELS  # 1404

HAND_LANDMARKS = 21
HAND_CHANNELS = 3  # (x, y, z)
HAND_SIZE = HAND_LANDMARKS * HAND_CHANNELS  # 63

# V2 / Production feature representation (Pose + Left Hand + Right Hand)
# Face landmarks are excluded to prevent lighting/facial expression overfitting.
FEATURE_SIZE = POSE_SIZE + HAND_SIZE + HAND_SIZE  # 132 + 63 + 63 = 258

# Raw Holistic output size (Pose + Face + Left Hand + Right Hand)
RAW_FEATURE_SIZE = POSE_SIZE + FACE_SIZE + HAND_SIZE + HAND_SIZE  # 1662


# ==============================================================================
# INFERENCE & REALTIME STABILIZATION THRESHOLDS
# ==============================================================================

CONFIDENCE_THRESHOLD = 0.65       # Minimum confidence to accept a prediction as viable
COMMIT_THRESHOLD = 0.70           # Minimum confidence required to commit a gesture event
AMBIGUITY_MARGIN = 0.15           # If (top1_conf - top2_conf) < margin, flag as ambiguous
MIN_DETECTING_THRESHOLD = 0.35    # Minimum top-1 confidence to enter DETECTING state
PREDICTION_INTERVAL = 2           # Predict every N frames
STABILITY_WINDOW = 4              # Consecutive frames agreeing on class to reach STABLE
GESTURE_COOLDOWN_SECONDS = 0.25   # Responsive inter-gesture transition refractory period (prevents jitter while allowing continuous signing)
GESTURE_COOLDOWN = GESTURE_COOLDOWN_SECONDS  # Legacy alias
MOTION_ENERGY_THRESHOLD = 0.0025   # Minimum normalized hand displacement for active signing (calibrated for subtle signs like Money)
IDLE_TIMEOUT_SECONDS = 0.6        # Inactive duration before resetting state to IDLE


# ==============================================================================
# REPOSITORY PATHS
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
LANDMARKS_DIR = os.path.join(DATA_DIR, "landmarks")
WEBCAM_DATA_DIR = os.path.join(DATA_DIR, "webcam_dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
V2_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_v2.h5")
V2_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map_v2.json")
V1_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_model.h5")
V1_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map.json")
