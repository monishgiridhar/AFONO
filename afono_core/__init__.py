"""
AFONO Core Engine
=================
Indian Sign Language (ISL) Real-Time Recognition & Preprocessing Framework.
"""

from .config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    POSE_SIZE,
    FACE_SIZE,
    HAND_SIZE,
    FEATURE_SIZE,
    CONFIDENCE_THRESHOLD,
    COMMIT_THRESHOLD,
    AMBIGUITY_MARGIN,
    MIN_DETECTING_THRESHOLD,
    STABILITY_WINDOW,
    GESTURE_COOLDOWN_SECONDS,
    MOTION_ENERGY_THRESHOLD,
    IDLE_TIMEOUT_SECONDS,
    NormalizationMode,
    GestureLifecycle,
    WEBCAM_DATA_DIR,
    LANDMARKS_DIR,
)
from .landmark_extractor import LandmarkExtractor
from .normalizer import RobustNormalizer, normalize_sequence, normalize_frame
from .validator import PipelineValidator, CompatibilityError
from .dataset import AFONODataset
from .stabilizer import Candidate, PredictionResult, RealtimeStabilizer
from .phrase_generator import PhraseGenerator
from .continuous_recognizer import (
    TokenEntry,
    ContinuousRecognitionResult,
    ContinuousRecognizer,
)
from .tts import TextToSpeech, speak

__all__ = [
    "GESTURES",
    "NUM_CLASSES",
    "SEQUENCE_LENGTH",
    "RAW_FEATURE_SIZE",
    "POSE_SIZE",
    "FACE_SIZE",
    "HAND_SIZE",
    "FEATURE_SIZE",
    "CONFIDENCE_THRESHOLD",
    "COMMIT_THRESHOLD",
    "AMBIGUITY_MARGIN",
    "MIN_DETECTING_THRESHOLD",
    "STABILITY_WINDOW",
    "GESTURE_COOLDOWN_SECONDS",
    "MOTION_ENERGY_THRESHOLD",
    "IDLE_TIMEOUT_SECONDS",
    "NormalizationMode",
    "GestureLifecycle",
    "WEBCAM_DATA_DIR",
    "LANDMARKS_DIR",
    "LandmarkExtractor",
    "RobustNormalizer",
    "normalize_sequence",
    "normalize_frame",
    "PipelineValidator",
    "CompatibilityError",
    "AFONODataset",
    "Candidate",
    "PredictionResult",
    "RealtimeStabilizer",
    "PhraseGenerator",
    "TokenEntry",
    "ContinuousRecognitionResult",
    "ContinuousRecognizer",
    "TextToSpeech",
    "speak",
]
