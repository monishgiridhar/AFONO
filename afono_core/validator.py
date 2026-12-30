"""
afono_core.validator
--------------------
Pipeline Consistency & Pre-Flight Validation Engine.

Enforces strict structural and numerical compatibility across all stages
(extraction -> normalization -> buffer -> model -> prediction).
Prevents silent runtime errors, dimension mismatches, and numerical instabilities.
"""

import numpy as np
from typing import Any, Tuple, Optional, Dict

from .config import (
    SEQUENCE_LENGTH,
    FEATURE_SIZE,
    RAW_FEATURE_SIZE,
    NUM_CLASSES,
    GESTURES,
)


class CompatibilityError(Exception):
    """Raised when pipeline components or model shapes are incompatible."""
    pass


class PipelineValidator:
    """Pre-flight validator for raw sequences, normalized features, and models."""

    @staticmethod
    def validate_raw_frame(frame: np.ndarray) -> None:
        """Validate raw frame vector from MediaPipe extractor."""
        if not isinstance(frame, np.ndarray):
            raise CompatibilityError(f"Expected np.ndarray, got {type(frame)}")
        if frame.shape != (RAW_FEATURE_SIZE,):
            raise CompatibilityError(
                f"Raw frame shape mismatch: expected ({RAW_FEATURE_SIZE},), got {frame.shape}"
            )
        if not np.all(np.isfinite(frame)):
            raise CompatibilityError("Raw frame contains NaN or infinite values.")

    @staticmethod
    def validate_raw_sequence(sequence: np.ndarray) -> None:
        """Validate raw multi-frame sequence before normalization."""
        if not isinstance(sequence, np.ndarray):
            raise CompatibilityError(f"Expected np.ndarray, got {type(sequence)}")
        expected_shape = (SEQUENCE_LENGTH, RAW_FEATURE_SIZE)
        if sequence.shape != expected_shape:
            raise CompatibilityError(
                f"Raw sequence shape mismatch: expected {expected_shape}, got {sequence.shape}"
            )
        if not np.all(np.isfinite(sequence)):
            raise CompatibilityError("Raw sequence contains NaN or infinite values.")

    @staticmethod
    def validate_normalized_sequence(sequence: np.ndarray) -> None:
        """Validate normalized sequence ready for model input."""
        if not isinstance(sequence, np.ndarray):
            raise CompatibilityError(f"Expected np.ndarray, got {type(sequence)}")
        expected_shape = (SEQUENCE_LENGTH, FEATURE_SIZE)
        if sequence.shape != expected_shape:
            raise CompatibilityError(
                f"Normalized sequence shape mismatch: expected {expected_shape}, got {sequence.shape}"
            )
        if not np.all(np.isfinite(sequence)):
            raise CompatibilityError("Normalized sequence contains NaN or infinite values.")

    @classmethod
    def validate_model_compatibility(
        cls,
        model: Any,
        sample_sequence: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Verify that a loaded neural network model is structurally and numerically compatible
        with the current AFONO normalization pipeline.

        Checks:
        1. Model input shape matches (None, SEQUENCE_LENGTH, FEATURE_SIZE)
        2. Model output shape matches (None, NUM_CLASSES)
        3. Test forward pass completes successfully
        4. Softmax distribution sums to 1.0 within numerical tolerance

        Args:
            model: Compiled or loaded Keras/TensorFlow model.
            sample_sequence: Optional normalized (30, 258) sequence for live test.

        Returns:
            Dictionary of diagnostic status info.
        """
        # 1. Input shape check
        model_input_shape = getattr(model, "input_shape", None)
        if model_input_shape is None and hasattr(model, "inputs"):
            model_input_shape = model.inputs[0].shape

        expected_input = (None, SEQUENCE_LENGTH, FEATURE_SIZE)
        # Handle tuple matching where None is batch dimension
        if len(model_input_shape) != 3 or (
            model_input_shape[1],
            model_input_shape[2],
        ) != (SEQUENCE_LENGTH, FEATURE_SIZE):
            raise CompatibilityError(
                f"CRITICAL MODEL COMPATIBILITY MISMATCH:\n"
                f"  Model expects input shape : {model_input_shape}\n"
                f"  Pipeline produces         : {expected_input}\n"
                f"STOP. Preprocessing output and model input must be identical."
            )

        # 2. Output shape check
        model_output_shape = getattr(model, "output_shape", None)
        if model_output_shape is None and hasattr(model, "outputs"):
            model_output_shape = model.outputs[0].shape

        if len(model_output_shape) != 2 or model_output_shape[1] != NUM_CLASSES:
            raise CompatibilityError(
                f"CRITICAL CLASS COUNT MISMATCH:\n"
                f"  Model output units : {model_output_shape[1]}\n"
                f"  Configured classes : {NUM_CLASSES} ({GESTURES})\n"
                f"STOP. Number of output neurons must match vocabulary size."
            )

        # 3. Forward pass verification
        if sample_sequence is None:
            sample_input = np.zeros((1, SEQUENCE_LENGTH, FEATURE_SIZE), dtype=np.float32)
        else:
            cls.validate_normalized_sequence(sample_sequence)
            sample_input = np.expand_dims(sample_sequence, axis=0).astype(np.float32)

        try:
            preds = model.predict(sample_input, verbose=0)
        except Exception as e:
            raise CompatibilityError(
                f"Model forward pass failed during compatibility check: {e}"
            ) from e

        if preds.shape != (1, NUM_CLASSES):
            raise CompatibilityError(
                f"Prediction shape unexpected: expected (1, {NUM_CLASSES}), got {preds.shape}"
            )

        prob_sum = float(np.sum(preds[0]))
        if abs(prob_sum - 1.0) > 1e-4:
            raise CompatibilityError(
                f"Model output probabilities do not sum to 1.0 (sum={prob_sum:.4f}). "
                f"Ensure softmax activation is enabled on final layer."
            )

        return {
            "status": "COMPATIBLE",
            "model_name": getattr(model, "name", "unknown"),
            "input_shape": model_input_shape,
            "output_shape": model_output_shape,
            "classes_verified": NUM_CLASSES,
            "forward_pass_test": "PASSED",
        }

    @staticmethod
    def validate_label_map(label_map: Dict[Any, str]) -> None:
        """Validate label mapping dictionary against configured vocabulary."""
        normalized_map = {int(k): v for k, v in label_map.items()}
        if len(normalized_map) != NUM_CLASSES:
            raise CompatibilityError(
                f"Label map size mismatch: expected {NUM_CLASSES}, got {len(normalized_map)}"
            )
        for idx, gesture in enumerate(GESTURES):
            if normalized_map.get(idx) != gesture:
                raise CompatibilityError(
                    f"Label map mismatch at index {idx}: expected '{gesture}', "
                    f"got '{normalized_map.get(idx)}'"
                )
