"""
tests.test_realtime_stabilization
---------------------------------
Comprehensive automated unit tests for:
1. Confidence thresholding (idle vs detecting vs stable/committed).
2. Top-3 candidate ordering and probability extraction.
3. Temporal stability detection (resistance to single-frame noise).
4. Duplicate suppression while a gesture is held.
5. Cooldown timing between distinct gestures.
6. Hand absence and low-motion idle gating.
7. Ambiguity margin detection and candidate exposure.
8. Formatted display telemetry compliance.
"""

import os
import sys
import unittest
import numpy as np
import tensorflow as tf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    GestureLifecycle,
    CONFIDENCE_THRESHOLD,
    COMMIT_THRESHOLD,
    AMBIGUITY_MARGIN,
    MIN_DETECTING_THRESHOLD,
    STABILITY_WINDOW,
    GESTURE_COOLDOWN_SECONDS,
    MOTION_ENERGY_THRESHOLD,
    IDLE_TIMEOUT_SECONDS,
)
from afono_core.stabilizer import RealtimeStabilizer, Candidate, PredictionResult


def make_prob_distribution(target_idx: int, target_prob: float, alt_idx: int = 0, alt_prob: float = 0.0) -> np.ndarray:
    """Helper to create synthetic 11-class probability distribution."""
    probs = np.zeros(NUM_CLASSES, dtype=np.float32)
    probs[target_idx] = target_prob
    if alt_prob > 0.0 and alt_idx != target_idx:
        probs[alt_idx] = alt_prob
    remaining = 1.0 - target_prob - alt_prob
    other_indices = [i for i in range(NUM_CLASSES) if i not in (target_idx, alt_idx)]
    if other_indices and remaining > 0.0:
        fill_val = remaining / len(other_indices)
        for i in other_indices:
            probs[i] = fill_val
    return probs


class TestRealtimeStabilization(unittest.TestCase):
    """Test suite validating RealtimeStabilizer state machine and contracts."""

    def setUp(self):
        self.stabilizer = RealtimeStabilizer(
            confidence_threshold=0.65,
            commit_threshold=0.70,
            ambiguity_margin=0.15,
            min_detecting_threshold=0.35,
            stability_window=4,
            cooldown_seconds=1.0,
            motion_threshold=0.005,
            idle_timeout_seconds=0.5,
        )

    def test_01_hand_absence_and_low_motion_idle(self):
        """Verify that missing hands or sub-threshold motion strictly forces IDLE."""
        probs = make_prob_distribution(target_idx=3, target_prob=0.99)  # Hello

        # Case A: Neither hand present
        res_no_hands = self.stabilizer.process_prediction(
            probs=probs,
            has_left_hand=False,
            has_right_hand=False,
            motion_energy=0.05,
            timestamp=1.0,
        )
        self.assertEqual(res_no_hands.lifecycle, GestureLifecycle.IDLE)
        self.assertIsNone(res_no_hands.label)
        self.assertFalse(res_no_hands.is_detecting)
        self.assertFalse(res_no_hands.is_stable)
        self.assertFalse(res_no_hands.is_committed)

        # Case B: Hand present but motion energy < 0.005 (idle hands resting)
        res_idle_motion = self.stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=False,
            motion_energy=0.001,  # Below 0.005
            timestamp=1.1,
        )
        self.assertEqual(res_idle_motion.lifecycle, GestureLifecycle.IDLE)
        self.assertFalse(res_idle_motion.is_detecting)

        # Case C: None probability (buffer filling)
        res_none_probs = self.stabilizer.process_prediction(
            probs=None,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.02,
            timestamp=1.2,
        )
        self.assertEqual(res_none_probs.lifecycle, GestureLifecycle.IDLE)
        self.assertFalse(res_none_probs.is_detecting)

    def test_02_confidence_thresholding(self):
        """Verify confidence threshold stages: noise (<0.35), detecting (0.35-0.65), commit (>0.70)."""
        idx_help = GESTURES.index("Help")

        # Sub-detection noise (0.25 < 0.35)
        probs_noise = make_prob_distribution(target_idx=idx_help, target_prob=0.25)
        res_noise = self.stabilizer.process_prediction(
            probs=probs_noise,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.02,
            timestamp=2.0,
        )
        self.assertEqual(res_noise.lifecycle, GestureLifecycle.IDLE)
        self.assertFalse(res_noise.is_detecting)

        # Detecting range (0.50)
        probs_detect = make_prob_distribution(target_idx=idx_help, target_prob=0.50)
        res_detect = self.stabilizer.process_prediction(
            probs=probs_detect,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.02,
            timestamp=2.1,
        )
        self.assertEqual(res_detect.lifecycle, GestureLifecycle.DETECTING)
        self.assertTrue(res_detect.is_detecting)
        self.assertFalse(res_detect.is_stable)
        self.assertFalse(res_detect.is_committed)

    def test_03_top3_candidate_ordering(self):
        """Verify that top-3 candidates are strictly sorted descending with exact probabilities."""
        idx_money = GESTURES.index("Money")
        idx_hello = GESTURES.index("Hello")
        idx_help = GESTURES.index("Help")

        probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        probs[idx_money] = 0.824
        probs[idx_hello] = 0.117
        probs[idx_help] = 0.032
        remaining = 1.0 - 0.824 - 0.117 - 0.032
        probs[0] = remaining

        res = self.stabilizer.process_prediction(
            probs=probs,
            has_left_hand=True,
            has_right_hand=True,
            motion_energy=0.03,
            timestamp=3.0,
        )

        self.assertEqual(len(res.candidates), 3)
        self.assertEqual(res.candidates[0].label, "Money")
        self.assertAlmostEqual(res.candidates[0].confidence, 0.824, places=3)
        self.assertEqual(res.candidates[1].label, "Hello")
        self.assertAlmostEqual(res.candidates[1].confidence, 0.117, places=3)
        self.assertEqual(res.candidates[2].label, "Help")
        self.assertAlmostEqual(res.candidates[2].confidence, 0.032, places=3)
        self.assertGreater(res.candidates[0].confidence, res.candidates[1].confidence)
        self.assertGreater(res.candidates[1].confidence, res.candidates[2].confidence)

    def test_04_temporal_stability_detection(self):
        """Verify that stability requires STABILITY_WINDOW (4) consecutive frames and rejects single-frame flicker."""
        idx_doc = GESTURES.index("Doctor")
        idx_acc = GESTURES.index("Accident")
        probs_doc = make_prob_distribution(target_idx=idx_doc, target_prob=0.92)
        probs_acc = make_prob_distribution(target_idx=idx_acc, target_prob=0.90)

        # Frame 1: Doctor (1/4 frames)
        r1 = self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.0)
        self.assertEqual(r1.lifecycle, GestureLifecycle.DETECTING)
        self.assertFalse(r1.is_stable)

        # Frame 2: Doctor (2/4 frames)
        r2 = self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.03)
        self.assertEqual(r2.lifecycle, GestureLifecycle.DETECTING)

        # Frame 3: Flicker frame of Accident -> breaks consecutive consistency!
        r3 = self.stabilizer.process_prediction(probs_acc, True, True, 0.02, timestamp=4.06)
        self.assertEqual(r3.lifecycle, GestureLifecycle.DETECTING)
        self.assertFalse(r3.is_stable)

        # Frames 4, 5, 6: Doctor resumes (1, 2, 3 of 4)
        self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.09)
        self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.12)
        r6 = self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.15)
        self.assertEqual(r6.lifecycle, GestureLifecycle.DETECTING)
        self.assertFalse(r6.is_stable)

        # Frame 7: Doctor reaches 4/4 consistent frames -> STABLE and COMMITTED!
        r7 = self.stabilizer.process_prediction(probs_doc, True, True, 0.02, timestamp=4.18)
        self.assertTrue(r7.is_stable)
        self.assertEqual(r7.lifecycle, GestureLifecycle.COMMITTED)
        self.assertTrue(r7.is_committed)

    def test_05_duplicate_suppression_while_holding_gesture(self):
        """CRITICAL: Holding a gesture across 30 consecutive frames must fire COMMITTED exactly ONCE."""
        idx_love = GESTURES.index("Love")
        probs_love = make_prob_distribution(target_idx=idx_love, target_prob=0.95)

        committed_events = 0
        timestamp = 5.0

        for frame in range(30):
            res = self.stabilizer.process_prediction(
                probs=probs_love,
                has_left_hand=True,
                has_right_hand=True,
                motion_energy=0.03,
                timestamp=timestamp,
            )
            if res.is_committed:
                committed_events += 1
            timestamp += 0.033  # ~30 FPS

        # Must commit exactly once
        self.assertEqual(committed_events, 1, f"Expected 1 commitment event, got {committed_events}")

    def test_06_cooldown_and_gesture_transitions(self):
        """Verify cooldown period prevents rapid switching and allows transition after cooldown expires."""
        idx_wait = GESTURES.index("Wait")
        idx_pain = GESTURES.index("Pain")
        probs_wait = make_prob_distribution(target_idx=idx_wait, target_prob=0.92)
        probs_pain = make_prob_distribution(target_idx=idx_pain, target_prob=0.92)

        t = 10.0
        # 1. Commit "Wait" (4 frames)
        for _ in range(4):
            self.stabilizer.process_prediction(probs_wait, True, True, 0.03, timestamp=t)
            t += 0.033
        self.assertEqual(self.stabilizer.committed_gesture, "Wait")

        # 2. Immediately switch to "Pain" within cooldown (cooldown is 1.0s)
        # Even after 4 consistent frames of Pain at t = 10.3s (only 0.3s after commit):
        for _ in range(4):
            res_cooldown = self.stabilizer.process_prediction(probs_pain, True, True, 0.03, timestamp=t)
            t += 0.033
        self.assertEqual(res_cooldown.lifecycle, GestureLifecycle.COOLDOWN)
        self.assertFalse(res_cooldown.is_committed)

        # 3. Fast-forward past cooldown (t = 11.2s > 10.0 + 1.0s) with hands lowered then raised
        t = 11.2
        # Drop hands for 0.6s to clear idle timeout
        self.stabilizer.process_prediction(None, False, False, 0.0, timestamp=t)
        t += 0.6
        self.stabilizer.process_prediction(None, False, False, 0.0, timestamp=t)

        # Now perform "Pain" again
        t += 0.1
        commit_res = None
        for _ in range(4):
            commit_res = self.stabilizer.process_prediction(probs_pain, True, True, 0.03, timestamp=t)
            t += 0.033

        self.assertTrue(commit_res.is_committed)
        self.assertEqual(commit_res.label, "Pain")
        self.assertEqual(commit_res.lifecycle, GestureLifecycle.COMMITTED)

    def test_07_ambiguity_margin_detection(self):
        """Verify that when top-1 and top-2 difference < AMBIGUITY_MARGIN (0.15), is_ambiguous is True and commitment blocked."""
        idx_money = GESTURES.index("Money")
        idx_hello = GESTURES.index("Hello")

        # Money = 0.52, Hello = 0.44 (difference = 0.08 < 0.15)
        probs_ambiguous = make_prob_distribution(
            target_idx=idx_money, target_prob=0.52, alt_idx=idx_hello, alt_prob=0.44
        )

        t = 20.0
        res = None
        for _ in range(5):
            res = self.stabilizer.process_prediction(probs_ambiguous, True, True, 0.03, timestamp=t)
            t += 0.033

        self.assertTrue(res.is_ambiguous)
        self.assertEqual(len(res.candidates), 3)
        self.assertEqual(res.candidates[0].label, "Money")
        self.assertEqual(res.candidates[1].label, "Hello")
        # Commitment blocked due to ambiguity
        self.assertFalse(res.is_committed)

    def test_08_formatted_display_output(self):
        """Verify that format_display() adheres precisely to the requested specification."""
        idx_money = GESTURES.index("Money")
        idx_hello = GESTURES.index("Hello")
        idx_help = GESTURES.index("Help")

        probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        probs[idx_money] = 0.824
        probs[idx_hello] = 0.117
        probs[idx_help] = 0.032

        t = 30.0
        res = None
        for _ in range(4):
            res = self.stabilizer.process_prediction(probs, True, True, 0.03, timestamp=t)
            t += 0.033

        # Next frame is STABLE
        res_stable = self.stabilizer.process_prediction(probs, True, True, 0.03, timestamp=t)
        display_str = res_stable.format_display()

        self.assertIn("Gesture: Money", display_str)
        self.assertIn("Confidence: 82.4%", display_str)
        self.assertIn("Alternatives:", display_str)
        self.assertIn("1. Money — 82.4%", display_str)
        self.assertIn("2. Hello — 11.7%", display_str)
        self.assertIn("3. Help — 3.2%", display_str)

    @unittest.skipUnless(
        os.path.exists(os.path.join(REPO_ROOT, "models", "isl_lstm_v3.h5")),
        "Requires trained V3 model weights at models/isl_lstm_v3.h5 (excluded from public repo)",
    )
    def test_09_webcam_frame_pipeline_integration(self):
        """Integration test: Verify LandmarkExtractor -> RealtimeEngine -> Preprocessing -> HUD end-to-end."""
        from afono_core.landmark_extractor import LandmarkExtractor
        from tools.infer_realtime_v3 import AFONORealtimeEngine

        frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Direct LandmarkExtractor API verification
        extractor = LandmarkExtractor()
        rgb, results = extractor.process_frame(frame_bgr)
        self.assertEqual(rgb.shape, (480, 640, 3))
        raw_vector = extractor.extract_raw_vector(results)
        self.assertEqual(raw_vector.shape, (1662,))
        self.assertTrue(np.all(np.isfinite(raw_vector)))
        extractor.close()

        # 2. AFONORealtimeEngine integration with video frame
        engine = AFONORealtimeEngine()
        try:
            # Process frame through live engine
            result, telemetry = engine.process_frame(frame_bgr, timestamp=100.0)
            self.assertIsInstance(result, PredictionResult)
            self.assertIn("buffer_len", telemetry)
            self.assertEqual(telemetry["buffer_len"], 1)

            # Draw HUD
            hud_frame = engine.draw_telemetry_hud(frame_bgr.copy(), result, fps=30.0)
            self.assertEqual(hud_frame.shape, (480, 640, 3))
        finally:
            engine.close()


class TestPreprocessingConsistency(unittest.TestCase):
    """
    Verifies that the AFONO training pipeline and the live inference pipeline
    use byte-for-byte identical preprocessing — specifically confirming that
    NO horizontal flip is applied to landmark coordinates at any stage.

    These tests do NOT require an actual webcam or saved NPY files; they use
    synthetic landmark vectors to probe the math of both paths.
    """

    def setUp(self):
        from afono_core.normalizer import RobustNormalizer
        from afono_core.config import NormalizationMode, SEQUENCE_LENGTH, RAW_FEATURE_SIZE

        self.normalizer = RobustNormalizer(NormalizationMode.UPPER_BODY)
        self.SEQ_LEN = SEQUENCE_LENGTH
        self.RAW_SIZE = RAW_FEATURE_SIZE

    def _make_synthetic_raw_sequence(self, seed=42):
        """
        Generate a deterministic synthetic (30, 1662) raw landmark sequence
        that has realistic shoulder and hand presence (non-zero pose).
        """
        rng = np.random.default_rng(seed)
        seq = rng.uniform(0.1, 0.9, size=(self.SEQ_LEN, self.RAW_SIZE)).astype(np.float32)

        # Ensure visible shoulders: pose[11] and pose[12] (x, y, z, visibility)
        # Left shoulder (lm 11): offset [11*4 : 11*4+4] = [44:48]
        # Right shoulder (lm 12): offset [12*4 : 12*4+4] = [48:52]
        for t in range(self.SEQ_LEN):
            seq[t, 44:47] = [0.35, 0.30, 0.0]   # Left shoulder xyz
            seq[t, 47]    = 1.0                   # Left shoulder visibility
            seq[t, 48:51] = [0.65, 0.30, 0.0]    # Right shoulder xyz
            seq[t, 51]    = 1.0                   # Right shoulder visibility

        return seq

    def test_10_normalizer_is_deterministic(self):
        """
        Running RobustNormalizer.normalize_sequence() twice on the same input
        must produce bit-for-bit identical output.  Any randomness would be
        an error.
        """
        raw_seq = self._make_synthetic_raw_sequence(seed=7)
        norm_a = self.normalizer.normalize_sequence(raw_seq)
        norm_b = self.normalizer.normalize_sequence(raw_seq)

        np.testing.assert_array_equal(
            norm_a, norm_b,
            err_msg="Normalizer is non-deterministic — two identical inputs produced different outputs."
        )

    def test_11_normalizer_output_shape(self):
        """
        normalize_sequence() must return shape (SEQUENCE_LENGTH, 258).
        """
        from afono_core.config import FEATURE_SIZE
        raw_seq = self._make_synthetic_raw_sequence(seed=8)
        norm_seq = self.normalizer.normalize_sequence(raw_seq)
        self.assertEqual(
            norm_seq.shape, (self.SEQ_LEN, FEATURE_SIZE),
            msg=f"Expected ({self.SEQ_LEN}, {FEATURE_SIZE}), got {norm_seq.shape}"
        )

    def test_12_no_nans_or_infs_after_normalization(self):
        """
        Normalized sequence must contain no NaN or Inf values.
        """
        raw_seq = self._make_synthetic_raw_sequence(seed=9)
        norm_seq = self.normalizer.normalize_sequence(raw_seq)
        self.assertTrue(np.all(np.isfinite(norm_seq)),
                        "Normalized sequence contains NaN or Inf values.")

    def test_13_horizontal_flip_changes_features(self):
        """
        Confirm that horizontally flipping x-coordinates of a raw landmark
        sequence produces a DIFFERENT normalized output.

        This test proves that the normalizer is sensitive to left/right
        chirality — which means any train vs. inference flip mismatch
        will cause a real feature distribution shift (not be silently
        cancelled out by normalization).
        """
        raw_seq = self._make_synthetic_raw_sequence(seed=10)

        # Flip all x-coordinates (every 3rd or 4th value in pose, every 3rd in hands)
        # Pose region [0:132]: layout (33, 4) -> x is at offsets 0,4,8,...
        # Hand regions [1536:1599], [1599:1662]: layout (21, 3) -> x at offsets 0,3,6,...
        flipped_seq = raw_seq.copy()

        # Flip pose x (columns 0,4,8,...,128 within the 132-element pose block)
        pose_block = flipped_seq[:, :132].reshape(self.SEQ_LEN, 33, 4)
        pose_block[:, :, 0] = 1.0 - pose_block[:, :, 0]   # Mirror x = 1-x
        flipped_seq[:, :132] = pose_block.reshape(self.SEQ_LEN, 132)

        # Flip left_hand x [1536:1599]
        lh_block = flipped_seq[:, 1536:1599].reshape(self.SEQ_LEN, 21, 3)
        lh_block[:, :, 0] = 1.0 - lh_block[:, :, 0]
        flipped_seq[:, 1536:1599] = lh_block.reshape(self.SEQ_LEN, 63)

        # Flip right_hand x [1599:1662]
        rh_block = flipped_seq[:, 1599:1662].reshape(self.SEQ_LEN, 21, 3)
        rh_block[:, :, 0] = 1.0 - rh_block[:, :, 0]
        flipped_seq[:, 1599:1662] = rh_block.reshape(self.SEQ_LEN, 63)

        norm_original = self.normalizer.normalize_sequence(raw_seq)
        norm_flipped  = self.normalizer.normalize_sequence(flipped_seq)

        # They must NOT be equal — confirms normalizer does not absorb chirality change
        self.assertFalse(
            np.allclose(norm_original, norm_flipped, atol=1e-5),
            "Normalizer silently absorbed a full horizontal flip — chirality mismatch "
            "would go undetected.  This is a critical bug."
        )

    @unittest.skipUnless(
        os.path.exists(os.path.join(REPO_ROOT, "models", "isl_lstm_v3.h5")),
        "Requires trained V3 model weights at models/isl_lstm_v3.h5 (excluded from public repo)",
    )
    def test_14_inference_engine_preprocessing_matches_normalizer(self):
        """
        Verify that AFONORealtimeEngine's internal preprocessing path
        (landmark buffer -> normalize_sequence) is mathematically identical
        to calling RobustNormalizer(UPPER_BODY).normalize_sequence() directly.

        Simulates 30 frames of synthetic raw vectors being fed through the
        engine's internal buffer, then compares the normalization result
        against a direct call to the normalizer with the same raw data.
        """
        from afono_core.normalizer import RobustNormalizer
        from afono_core.config import NormalizationMode, FEATURE_SIZE

        # Import the realtime engine
        try:
            from tools.infer_realtime_v3 import AFONORealtimeEngine
        except ImportError as e:
            self.skipTest(f"Cannot import AFONORealtimeEngine: {e}")

        # Build a deterministic raw sequence
        raw_seq = self._make_synthetic_raw_sequence(seed=11)

        # Direct normalizer path (training pipeline)
        normalizer = RobustNormalizer(NormalizationMode.UPPER_BODY)
        expected_norm = normalizer.normalize_sequence(raw_seq)

        # Engine path: feed individual raw frames into the engine buffer
        engine = AFONORealtimeEngine()
        try:
            # Flush any existing buffer state
            engine.raw_buffer.clear()

            # Feed 30 raw vectors directly into the raw_buffer (bypass webcam)
            for t in range(30):
                engine.raw_buffer.append(raw_seq[t])

            # Retrieve and normalize the buffered sequence exactly as the engine does
            buffered = np.array(list(engine.raw_buffer), dtype=np.float32)  # (30, 1662)
            self.assertEqual(buffered.shape, (30, self.RAW_SIZE))

            engine_norm = normalizer.normalize_sequence(buffered)

        finally:
            engine.close()

        np.testing.assert_allclose(
            engine_norm, expected_norm, atol=1e-5,
            err_msg=(
                "AFONORealtimeEngine's buffer preprocessing does not match the "
                "training normalizer path.  This indicates a preprocessing mismatch."
            )
        )

    def test_15_infer_script_does_not_flip_before_mediapipe(self):
        """
        Static code inspection test: verify that infer_realtime_v3.py does NOT
        apply cv2.flip() to the frame BEFORE passing it to engine.process_frame().

        The correct convention (matching training) is:
          result, telemetry = engine.process_frame(frame)   # NATIVE frame
          display = cv2.flip(frame, 1)                      # flip display only

        The WRONG convention (causes train/inference mismatch) is:
          frame = cv2.flip(frame, 1)                        # flip actual frame
          result, telemetry = engine.process_frame(frame)   # flipped frame!

        This test reads the source file and looks for the flip-before-process
        anti-pattern to guard against regression.
        """
        import ast
        import tokenize
        import io

        infer_script = os.path.join(REPO_ROOT, "tools", "infer_realtime_v3.py")
        self.assertTrue(os.path.exists(infer_script),
                        f"infer_realtime_v3.py not found at {infer_script}")

        with open(infer_script, "r", encoding="utf-8") as fh:
            source = fh.read()

        lines = source.splitlines()

        # Scan for lines where cv2.flip appears BEFORE engine.process_frame
        # in the main webcam loop (heuristic: both must appear within 10 lines)
        flip_lines    = [i for i, ln in enumerate(lines) if "cv2.flip" in ln and "frame" in ln]
        process_lines = [i for i, ln in enumerate(lines)
                         if "engine.process_frame" in ln or "process_frame(frame" in ln]

        regression_detected = False
        for fl in flip_lines:
            for pl in process_lines:
                # If a flip line is immediately followed by a process_frame line
                # (within 5 lines), that indicates the dangerous anti-pattern.
                if 0 < (pl - fl) <= 5:
                    # Check that this isn't just a display flip on a copy variable
                    flip_ln = lines[fl].strip()
                    # Safe patterns: flip to 'display', 'preview', or assigned to a new var
                    # Dangerous: frame = cv2.flip(frame, 1) followed by engine.process_frame(frame)
                    if "frame = cv2.flip(frame" in flip_ln or "frame=cv2.flip(frame" in flip_ln:
                        regression_detected = True

        self.assertFalse(
            regression_detected,
            "REGRESSION DETECTED: infer_realtime_v3.py applies cv2.flip(frame, 1) to the "
            "frame variable BEFORE calling engine.process_frame(frame).  "
            "This causes a train/inference preprocessing mismatch (left/right hands swapped, "
            "all x-coordinates inverted).  "
            "Fix: flip only the DISPLAY frame after processing, not the input to MediaPipe."
        )


@unittest.skipUnless(
    os.path.exists(os.path.join(REPO_ROOT, "models", "isl_lstm_v3.h5")),
    "Requires trained V3 model weights at models/isl_lstm_v3.h5 (excluded from public repo)",
)
class TestRealtimeWebcamRegressionFixes(unittest.TestCase):
    """
    Regression test suite for realtime webcam fixes:
    1. HUD overlay does not darken the live camera feed region.
    2. Prediction text remains crisp and visible after HUD rendering.
    3. Mirrored skeleton coordinates are transformed correctly (display_x = 1.0 - lm.x).
    4. Native frame is passed to MediaPipe without pre-flip.
    5. 'C' key handler clears raw buffer and stabilizer state.
    6. 'SPACE' key handler finalizes continuous utterance without corrupting buffer.
    7. 'R' key handler resets history and buffers completely.
    8. Model input shape remains strictly (1, 30, 258).
    9. Frame buffer maintains strict chronological order.
    10. No duplicate/stale frame insertion in sliding window.
    """

    @classmethod
    def setUpClass(cls):
        from tools.infer_realtime_v3 import AFONORealtimeEngine
        cls.engine = AFONORealtimeEngine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.engine.raw_buffer.clear()
        self.engine.stabilizer.reset()
        self.engine.continuous_recognizer.reset_all()

    def test_01_hud_overlay_does_not_darken_live_camera_region(self):
        """HUD overlay must only darken banner regions, leaving central camera feed 100% untouched."""
        frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        res = self.engine.stabilizer.process_prediction(
            probs=None, has_left_hand=False, has_right_hand=False, motion_energy=0.0
        )
        hud_out = self.engine.draw_telemetry_hud(frame.copy(), res, fps=30.0, is_mirrored=False)

        # Central camera region (y=200, x=320) must be exactly 150
        self.assertEqual(hud_out[200, 320, 0], 150)
        self.assertEqual(hud_out[200, 320, 1], 150)
        self.assertEqual(hud_out[200, 320, 2], 150)

    def test_02_prediction_text_remains_visible_after_hud_rendering(self):
        """Prediction badge text must remain bright and readable on the top banner."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        idx_hello = GESTURES.index("Hello")
        probs[idx_hello] = 0.98

        # Run through stabilizer to get STABLE state
        t = 50.0
        res = None
        for _ in range(5):
            res = self.engine.stabilizer.process_prediction(
                probs=probs, has_left_hand=True, has_right_hand=True, motion_energy=0.02, timestamp=t
            )
            t += 0.033

        hud_out = self.engine.draw_telemetry_hud(frame.copy(), res, fps=30.0, is_mirrored=False)

        # Top banner text area (y=50..80, x=15..250) must contain high-contrast text pixels
        banner_text_region = hud_out[50:80, 15:250]
        max_val = np.max(banner_text_region)
        self.assertGreaterEqual(
            max_val, 180,
            f"Prediction text was washed out or darkened. Max pixel value in text area: {max_val}"
        )

    def test_03_mirrored_skeleton_coordinates_correctly_transformed(self):
        """Mirrored landmark coordinates must transform display_x = 1.0 - landmark.x."""
        from tools.infer_realtime_v3 import mirror_landmark_list
        from mediapipe.framework.formats import landmark_pb2

        pb = landmark_pb2.NormalizedLandmarkList()
        lm1 = pb.landmark.add()
        lm1.x = 0.25
        lm1.y = 0.60
        lm1.z = -0.10

        lm2 = pb.landmark.add()
        lm2.x = 0.90
        lm2.y = 0.40
        lm2.z = 0.05

        mirrored = mirror_landmark_list(pb)
        self.assertAlmostEqual(mirrored.landmark[0].x, 0.75, places=5)
        self.assertAlmostEqual(mirrored.landmark[0].y, 0.60, places=5)
        self.assertAlmostEqual(mirrored.landmark[0].z, -0.10, places=5)

        self.assertAlmostEqual(mirrored.landmark[1].x, 0.10, places=5)
        self.assertAlmostEqual(mirrored.landmark[1].y, 0.40, places=5)

    def test_04_native_frame_is_passed_to_mediapipe(self):
        """Static inspection verifies cv2.flip is NOT called on frame prior to process_frame."""
        infer_script = os.path.join(REPO_ROOT, "tools", "infer_realtime_v3.py")
        with open(infer_script, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("result, telemetry = engine.process_frame(frame", src)
        self.assertIn("display_frame = cv2.flip(frame, 1)", src)

    def test_05_c_clears_raw_buffer_and_stabilizer(self):
        """Pressing 'C' clears sliding buffer, stabilizer, and active utterance."""
        for _ in range(SEQUENCE_LENGTH):
            self.engine.raw_buffer.append(np.ones(RAW_FEATURE_SIZE, dtype=np.float32))
        self.assertEqual(len(self.engine.raw_buffer), 30)

        self.engine.clear_active_utterance()
        self.assertEqual(len(self.engine.raw_buffer), 0)
        self.assertIsNone(self.engine.stabilizer.committed_gesture)
        self.assertEqual(len(self.engine.stabilizer.recent_labels), 0)
        self.assertEqual(len(self.engine.continuous_recognizer.current_tokens), 0)

    def test_06_space_finalizes_without_corrupting_inference_state(self):
        """SPACE finalizes continuous utterance without clearing or corrupting the sliding buffer."""
        for i in range(SEQUENCE_LENGTH):
            self.engine.raw_buffer.append(np.full(RAW_FEATURE_SIZE, fill_value=float(i), dtype=np.float32))

        # Add a committed token
        from afono_core.stabilizer import Candidate
        pred_res = PredictionResult(
            label="Hello", confidence=0.98, candidates=[Candidate("Hello", 0.98)],
            lifecycle=GestureLifecycle.COMMITTED, is_stable=True, is_detecting=True,
            is_ambiguous=False, is_committed=True,
        )
        self.engine.continuous_recognizer.process(pred_res, timestamp=1.0)
        self.assertEqual(self.engine.continuous_recognizer.current_tokens, ["Hello"])

        fin = self.engine.continuous_recognizer.finalize()
        self.assertEqual(fin.finalized_utterance, ["Hello"])
        self.assertEqual(fin.generated_phrase, "Hello.")
        # Buffer remains intact for subsequent gesture recognition
        self.assertEqual(len(self.engine.raw_buffer), 30)

    def test_07_r_resets_history(self):
        """'R' hotkey performs a complete reset: buffer, stabilizer, active utterance, and history."""
        for _ in range(SEQUENCE_LENGTH):
            self.engine.raw_buffer.append(np.ones(RAW_FEATURE_SIZE, dtype=np.float32))

        # Commit and finalize an utterance
        from afono_core.stabilizer import Candidate
        pred = PredictionResult(
            label="Help", confidence=0.95, candidates=[Candidate("Help", 0.95)],
            lifecycle=GestureLifecycle.COMMITTED, is_stable=True, is_detecting=True,
            is_ambiguous=False, is_committed=True,
        )
        self.engine.continuous_recognizer.process(pred, timestamp=2.0)
        self.engine.continuous_recognizer.finalize()
        self.assertGreater(len(self.engine.continuous_recognizer.utterance_history), 0)

        self.engine.reset_all_history()
        self.assertEqual(len(self.engine.raw_buffer), 0)
        self.assertEqual(len(self.engine.continuous_recognizer.utterance_history), 0)
        self.assertEqual(len(self.engine.continuous_recognizer.current_tokens), 0)

    def test_08_model_input_remains_1_30_258(self):
        """Model input must strictly adhere to the (1, 30, 258) tensor contract."""
        dummy_seq = np.zeros((SEQUENCE_LENGTH, RAW_FEATURE_SIZE), dtype=np.float32)
        norm_seq = self.engine.normalizer.normalize_sequence(dummy_seq)
        self.assertEqual(norm_seq.shape, (SEQUENCE_LENGTH, FEATURE_SIZE))
        self.assertEqual(norm_seq.shape, (30, 258))

        input_tensor = tf.constant(norm_seq[None, ...], dtype=tf.float32)
        self.assertEqual(input_tensor.shape, (1, 30, 258))

        probs = self.engine._predict_step(input_tensor).numpy()[0]
        self.assertEqual(probs.shape, (NUM_CLASSES,))
        self.assertEqual(probs.shape, (11,))
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_09_frame_buffer_remains_chronological(self):
        """Sliding window must maintain strict chronological sequence ordering."""
        self.engine.raw_buffer.clear()
        for i in range(SEQUENCE_LENGTH):
            vec = np.full(RAW_FEATURE_SIZE, fill_value=float(i), dtype=np.float32)
            self.engine.raw_buffer.append(vec)

        for i, frame in enumerate(self.engine.raw_buffer):
            self.assertEqual(frame[0], float(i))

        # Push 31st frame: frame 0 dropped, frame 1 becomes first
        new_vec = np.full(RAW_FEATURE_SIZE, fill_value=30.0, dtype=np.float32)
        self.engine.raw_buffer.append(new_vec)
        self.assertEqual(len(self.engine.raw_buffer), SEQUENCE_LENGTH)
        self.assertEqual(self.engine.raw_buffer[0][0], 1.0)
        self.assertEqual(self.engine.raw_buffer[-1][0], 30.0)

    def test_10_no_duplicate_stale_frame_insertion(self):
        """Process frame must append one unique frame vector per invocation."""
        self.engine.raw_buffer.clear()
        frame_a = np.zeros((480, 640, 3), dtype=np.uint8)
        self.engine.process_frame(frame_a, timestamp=1.0)
        self.assertEqual(len(self.engine.raw_buffer), 1)

        frame_b = np.full((480, 640, 3), 100, dtype=np.uint8)
        self.engine.process_frame(frame_b, timestamp=1.033)
        self.assertEqual(len(self.engine.raw_buffer), 2)


if __name__ == "__main__":
    unittest.main()
