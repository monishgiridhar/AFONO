"""
tests.test_pipeline_consistency
--------------------------------
Automated Pipeline Consistency & Robust Normalization Test Suite.

Verifies:
1. Shape assertions (Raw 1662 -> Normalized 258)
2. Numerical validity (zero NaNs, zero Infs)
3. Missing landmark tolerance (clean zero-fill without division by zero)
4. Upper-body anchor robustness against hip occlusion (webcam condition)
5. Hand-body spatial awareness preservation
6. Legacy V2 backward compatibility (exact numerical equivalence)
7. End-to-end model input-output compatibility with isl_lstm_v2.h5
8. Error assertion handling on mismatched shapes
9. Label map integrity
10. AFONO Dataset manifest, zero-leakage, split completeness, and all-class coverage
"""

import os
import sys
import json
import unittest
import numpy as np

# Ensure repository root and afono_core are on path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    POSE_SIZE,
    HAND_SIZE,
    NUM_CLASSES,
    GESTURES,
    NormalizationMode,
    MODELS_DIR,
    V2_MODEL_PATH,
    V2_LABEL_MAP_PATH,
    WEBCAM_DATA_DIR,
)

V3_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map_v3.json")
WEBCAM_MANIFEST_PATH = os.path.join(WEBCAM_DATA_DIR, "manifest.jsonl")
from afono_core.normalizer import (
    RobustNormalizer,
    normalize_sequence,
    normalize_frame,
)
from afono_core.validator import (
    PipelineValidator,
    CompatibilityError,
)
from afono_core.dataset import AFONODataset


class TestPipelineConsistency(unittest.TestCase):
    """Automated tests for AFONO pipeline consistency and normalizer robustness."""

    def setUp(self):
        """Set up synthetic landmark frames and real dataset sample paths."""
        np.random.seed(42)

        # Create a realistic synthetic upper-body raw sequence (30 frames, 1662 features)
        self.raw_seq = np.zeros((SEQUENCE_LENGTH, RAW_FEATURE_SIZE), dtype=np.float32)

        for f in range(SEQUENCE_LENGTH):
            # Pose (132 features = 33 x 4)
            pose = np.zeros((33, 4), dtype=np.float32)
            pose[0] = [0.5, 0.2 + 0.01 * np.sin(f), -0.2, 0.99]      # Nose
            pose[11] = [0.65, 0.4 + 0.005 * np.sin(f), -0.1, 0.99]   # Left shoulder
            pose[12] = [0.35, 0.4 - 0.005 * np.sin(f), -0.1, 0.99]   # Right shoulder
            pose[15] = [0.70, 0.35 + 0.02 * np.cos(f), 0.0, 0.95]    # Left wrist
            pose[16] = [0.30, 0.60, 0.0, 0.95]                       # Right wrist
            pose[23] = [0.60, 0.85, 0.0, 0.90]                       # Left hip
            pose[24] = [0.40, 0.85, 0.0, 0.90]                       # Right hip

            # Left Hand (63 features = 21 x 3)
            lh = np.zeros((21, 3), dtype=np.float32)
            for j in range(21):
                lh[j] = [0.70 + 0.01 * j, 0.35 + 0.005 * j, 0.0]

            # Right Hand (63 features = 21 x 3) - Leave as zero to test missing hand handling
            rh = np.zeros((21, 3), dtype=np.float32)

            self.raw_seq[f, :132] = pose.flatten()
            self.raw_seq[f, 1536:1599] = lh.flatten()
            self.raw_seq[f, 1599:1662] = rh.flatten()

    def test_01_output_shapes_and_dimensions(self):
        """Test that normalization transforms (30, 1662) precisely into (30, 258)."""
        normalizer = RobustNormalizer(NormalizationMode.UPPER_BODY)
        norm_seq = normalizer.normalize_sequence(self.raw_seq)

        self.assertEqual(
            norm_seq.shape,
            (SEQUENCE_LENGTH, FEATURE_SIZE),
            f"Shape mismatch: expected ({SEQUENCE_LENGTH}, {FEATURE_SIZE}), got {norm_seq.shape}",
        )
        self.assertEqual(norm_seq.dtype, np.float32)

        # Single frame normalization
        single_frame = self.raw_seq[0]
        norm_frame = normalizer.normalize_frame(single_frame)
        self.assertEqual(
            norm_frame.shape,
            (FEATURE_SIZE,),
            f"Frame shape mismatch: expected ({FEATURE_SIZE},), got {norm_frame.shape}",
        )

    def test_02_numerical_validity(self):
        """Test that normalized outputs contain zero NaNs and zero Infs."""
        norm_seq = normalize_sequence(self.raw_seq, mode=NormalizationMode.UPPER_BODY)

        self.assertTrue(np.all(np.isfinite(norm_seq)), "Normalized sequence contains NaN or Inf!")
        self.assertFalse(np.isnan(norm_seq).any(), "NaN values detected in normalized features.")
        self.assertFalse(np.isinf(norm_seq).any(), "Inf values detected in normalized features.")

    def test_03_missing_hand_safety(self):
        """Test that frames with missing hands remain strictly zero without zero-division errors."""
        # Both hands zeroed
        zero_hands_seq = self.raw_seq.copy()
        zero_hands_seq[:, 1536:1662] = 0.0  # Zero out both hands

        norm_seq = normalize_sequence(zero_hands_seq, mode=NormalizationMode.UPPER_BODY)

        # Extract hand segments: Left = [132:195], Right = [195:258]
        norm_lh = norm_seq[:, POSE_SIZE : POSE_SIZE + HAND_SIZE]
        norm_rh = norm_seq[:, POSE_SIZE + HAND_SIZE : FEATURE_SIZE]

        self.assertEqual(np.count_nonzero(norm_lh), 0, "Missing left hand produced non-zero values.")
        self.assertEqual(np.count_nonzero(norm_rh), 0, "Missing right hand produced non-zero values.")
        self.assertTrue(np.all(np.isfinite(norm_seq)))

    def test_04_hip_occlusion_invariance(self):
        """
        CRITICAL TEST: Proves that UPPER_BODY mode is 100% immune to hip variations
        (seated laptop webcam vs standing studio video), whereas V2_LEGACY fails drastically.
        """
        seq_standing = self.raw_seq.copy()

        seq_seated = self.raw_seq.copy()
        for f in range(SEQUENCE_LENGTH):
            pose_seated = seq_seated[f, :132].reshape(33, 4)
            pose_seated[23] = [0.60, 1.65, 0.2, 0.05]  # Left hip occluded
            pose_seated[24] = [0.40, 1.65, 0.2, 0.05]  # Right hip occluded
            seq_seated[f, :132] = pose_seated.flatten()

        seq_no_hips = self.raw_seq.copy()
        for f in range(SEQUENCE_LENGTH):
            pose_no_hips = seq_no_hips[f, :132].reshape(33, 4)
            pose_no_hips[23] = [0.0, 0.0, 0.0, 0.0]
            pose_no_hips[24] = [0.0, 0.0, 0.0, 0.0]
            seq_no_hips[f, :132] = pose_no_hips.flatten()

        norm_standing_ub = normalize_sequence(seq_standing, mode=NormalizationMode.UPPER_BODY)
        norm_seated_ub = normalize_sequence(seq_seated, mode=NormalizationMode.UPPER_BODY)
        norm_no_hips_ub = normalize_sequence(seq_no_hips, mode=NormalizationMode.UPPER_BODY)

        ub_standing = norm_standing_ub[:, :92]
        ub_seated = norm_seated_ub[:, :92]
        ub_no_hips = norm_no_hips_ub[:, :92]

        diff_ub_seated = np.max(np.abs(ub_standing - ub_seated))
        diff_ub_no_hips = np.max(np.abs(ub_standing - ub_no_hips))

        self.assertAlmostEqual(
            diff_ub_seated,
            0.0,
            places=5,
            msg=f"UPPER_BODY mode was affected by hip occlusion! Max diff={diff_ub_seated}",
        )
        self.assertAlmostEqual(
            diff_ub_no_hips,
            0.0,
            places=5,
            msg=f"UPPER_BODY mode was affected by zeroed hips! Max diff={diff_ub_no_hips}",
        )

        norm_standing_leg = normalize_sequence(seq_standing, mode=NormalizationMode.V2_LEGACY)
        norm_seated_leg = normalize_sequence(seq_seated, mode=NormalizationMode.V2_LEGACY)
        ub_standing_leg = norm_standing_leg[:, :92]
        ub_seated_leg = norm_seated_leg[:, :92]

        diff_legacy = np.max(np.abs(ub_standing_leg - ub_seated_leg))
        self.assertGreater(
            diff_legacy,
            1.5,
            msg=f"Expected legacy mode to shift drastically under hip occlusion, got diff={diff_legacy}",
        )

    def test_05_legacy_v2_exact_numerical_equivalence(self):
        """
        Verify that afono_core normalizer in V2_LEGACY mode matches
        the previous preprocess_v2.py exactly (max diff < 1e-6).
        """
        sample_dir = os.path.join(REPO_ROOT, "data", "landmarks", "Hello", "0")
        legacy_src_dir = os.path.join(REPO_ROOT, "src")
        legacy_script = os.path.join(legacy_src_dir, "preprocess_v2.py")
        if not os.path.exists(sample_dir):
            self.skipTest(f"Requires legacy landmark sample at {sample_dir} (excluded from public repo)")
        if not os.path.exists(legacy_script):
            self.skipTest(f"Requires legacy module {legacy_script} (excluded from public repo)")

        frames = [
            np.load(os.path.join(sample_dir, f"{i}.npy")) for i in range(SEQUENCE_LENGTH)
        ]
        real_seq = np.stack(frames, axis=0).astype(np.float32)

        if legacy_src_dir not in sys.path:
            sys.path.insert(0, legacy_src_dir)
        from preprocess_v2 import normalize_sequence as legacy_v2_norm

        prev_norm = legacy_v2_norm(real_seq)
        core_norm = normalize_sequence(real_seq, mode=NormalizationMode.V2_LEGACY)

        max_diff = np.max(np.abs(prev_norm - core_norm))
        self.assertLess(
            max_diff,
            1e-6,
            f"V2_LEGACY mode deviates from previous preprocess_v2: max diff={max_diff}",
        )

    def test_06_model_compatibility_and_forward_pass(self):
        """
        Load existing V2 model (isl_lstm_v2.h5) and run pre-flight compatibility assertion.
        Verifies input shape (None, 30, 258), output shape (None, 11), and probability sum 1.0.
        """
        if not os.path.exists(V2_MODEL_PATH):
            self.skipTest(f"Requires legacy V2 model weights at {V2_MODEL_PATH} (excluded from public repo)")

        import tensorflow as tf

        model = tf.keras.models.load_model(V2_MODEL_PATH)
        norm_seq = normalize_sequence(self.raw_seq, mode=NormalizationMode.UPPER_BODY)

        result = PipelineValidator.validate_model_compatibility(model, norm_seq)

        self.assertEqual(result["status"], "COMPATIBLE")
        self.assertEqual(result["classes_verified"], NUM_CLASSES)
        self.assertEqual(result["forward_pass_test"], "PASSED")

    def test_07_validator_catches_invalid_shapes(self):
        """Verify that the validator immediately catches wrong shapes with CompatibilityError."""
        bad_seq = np.zeros((20, 258), dtype=np.float32)  # 20 frames instead of 30
        with self.assertRaises(CompatibilityError) as ctx:
            PipelineValidator.validate_normalized_sequence(bad_seq)
        self.assertIn("Normalized sequence shape mismatch", str(ctx.exception))

        bad_feature_seq = np.zeros((30, 100), dtype=np.float32)  # 100 features instead of 258
        with self.assertRaises(CompatibilityError) as ctx:
            PipelineValidator.validate_normalized_sequence(bad_feature_seq)
        self.assertIn("Normalized sequence shape mismatch", str(ctx.exception))

    def test_08_label_map_integrity(self):
        """Verify that label map matches the 11 ISL vocabulary classes."""
        label_map_path = V3_LABEL_MAP_PATH if os.path.exists(V3_LABEL_MAP_PATH) else V2_LABEL_MAP_PATH
        if not os.path.exists(label_map_path):
            self.skipTest(f"Requires label map JSON at {V3_LABEL_MAP_PATH} or {V2_LABEL_MAP_PATH}")
        with open(label_map_path, "r", encoding="utf-8") as f:
            raw_labels = json.load(f)
        PipelineValidator.validate_label_map(raw_labels)

    @unittest.skipUnless(
        os.path.exists(WEBCAM_MANIFEST_PATH),
        f"Requires local webcam dataset at {WEBCAM_DATA_DIR} (excluded from public repo)",
    )
    def test_09_dataset_manifest_and_zero_leakage_split(self):
        """Verify AFONODataset loading, manifest integrity, and split disjointness."""
        dataset = AFONODataset(data_dir=WEBCAM_DATA_DIR)
        manifest = dataset.load_manifest()
        self.assertGreaterEqual(len(manifest), 276, "Dataset should contain all 276 recorded samples.")

        summary = dataset.get_summary()
        self.assertEqual(summary["total_samples"], len(manifest))
        self.assertEqual(len(summary["by_class"]), NUM_CLASSES)

        splits = dataset.create_session_level_split(test_ratio=0.15, val_ratio=0.15, force=True)
        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        # Leakage assertions
        self.assertEqual(len(train_set.intersection(test_set)), 0, "Leakage: samples shared between train & test!")
        self.assertEqual(len(val_set.intersection(test_set)), 0, "Leakage: samples shared between val & test!")
        self.assertEqual(len(train_set.intersection(val_set)), 0, "Leakage: samples shared between train & val!")

    @unittest.skipUnless(
        os.path.exists(WEBCAM_MANIFEST_PATH),
        f"Requires local webcam dataset at {WEBCAM_DATA_DIR} (excluded from public repo)",
    )
    def test_10_split_completeness_and_coverage(self):
        """
        Verify that all samples are assigned exactly once, valid shapes are loaded,
        all 11 classes are present in train, val, and test, and no NaNs/Infs exist.
        """
        dataset = AFONODataset(data_dir=WEBCAM_DATA_DIR)
        manifest = dataset.load_manifest()
        total_manifest = len(manifest)
        entries_by_id = {e["sample_id"]: e for e in manifest}

        with open(dataset.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

        train_ids = splits["train"]
        val_ids = splits["val"]
        test_ids = splits["test"]

        # 1. No overlap
        train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
        self.assertEqual(len(train_set.intersection(val_set)), 0)
        self.assertEqual(len(train_set.intersection(test_set)), 0)
        self.assertEqual(len(val_set.intersection(test_set)), 0)

        # 2. All samples assigned exactly once
        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), total_manifest)
        self.assertEqual(train_set.union(val_set).union(test_set), set(entries_by_id.keys()))

        # 3. Train contains all 11 classes
        train_classes = set(entries_by_id[sid]["label"] for sid in train_ids)
        self.assertEqual(train_classes, set(GESTURES), f"Train missing classes: {set(GESTURES) - train_classes}")

        # 4. Validation and test are non-empty and contain all 11 classes
        self.assertGreater(len(val_ids), 0, "Validation set is empty!")
        self.assertGreater(len(test_ids), 0, "Test set is empty!")
        val_classes = set(entries_by_id[sid]["label"] for sid in val_ids)
        test_classes = set(entries_by_id[sid]["label"] for sid in test_ids)
        self.assertEqual(val_classes, set(GESTURES), f"Val missing classes: {set(GESTURES) - val_classes}")
        self.assertEqual(test_classes, set(GESTURES), f"Test missing classes: {set(GESTURES) - test_classes}")

        # 5. Load partitions and assert array shapes and finite values
        X_train, y_train, ids_train = dataset.load_partition("train", use_normalized=True)
        X_val, y_val, ids_val = dataset.load_partition("val", use_normalized=True)
        X_test, y_test, ids_test = dataset.load_partition("test", use_normalized=True)

        self.assertEqual(X_train.shape, (len(train_ids), SEQUENCE_LENGTH, FEATURE_SIZE))
        self.assertEqual(y_train.shape, (len(train_ids), NUM_CLASSES))
        self.assertEqual(X_val.shape, (len(val_ids), SEQUENCE_LENGTH, FEATURE_SIZE))
        self.assertEqual(y_val.shape, (len(val_ids), NUM_CLASSES))
        self.assertEqual(X_test.shape, (len(test_ids), SEQUENCE_LENGTH, FEATURE_SIZE))
        self.assertEqual(y_test.shape, (len(test_ids), NUM_CLASSES))

        # Check finite
        self.assertTrue(np.all(np.isfinite(X_train)), "X_train contains NaN/Inf")
        self.assertTrue(np.all(np.isfinite(X_val)), "X_val contains NaN/Inf")
        self.assertTrue(np.all(np.isfinite(X_test)), "X_test contains NaN/Inf")

        # Check one-hot sum to 1.0
        self.assertTrue(np.all(np.sum(y_train, axis=1) == 1.0))
        self.assertTrue(np.all(np.sum(y_val, axis=1) == 1.0))
        self.assertTrue(np.all(np.sum(y_test, axis=1) == 1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
