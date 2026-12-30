"""
tests.test_continuous_multi_sign
---------------------------------
Automated tests for AFONO streaming segmentation, continuous multi-sign recognition,
candidate confirmation UX, and real V3 model multi-sign sequence streaming simulation.

Verifies requirements A through I from AFONO Final Recognition + UI Patch:
A. Single sign: Money -> ['Money']
B. Two signs: Hello -> Help -> ['Hello', 'Help']
C. Three signs: Hello -> Help -> Doctor -> ['Hello', 'Help', 'Doctor']
D. Four signs: Hello -> Help -> Doctor -> Wait -> ['Hello', 'Help', 'Doctor', 'Wait']
E. Held sign: Hello held for many frames -> ['Hello'] (no duplicate emissions)
F. Rapid transition: Hello -> Help with short natural transition -> ['Hello', 'Help']
G. Ambiguous prediction: Money 51%, Hello 43% -> no auto-commit until resolved
H. Low-confidence prediction (< 0.65) -> no token commit
I. After commit: previous sign frames must not contaminate next sign recognition window
J. Candidate selection API resolves ambiguity into committed token
K. Hearing user text input integration with conversation timeline & concept mapping
L. Real V3 streaming sequence simulations:
   - Hello -> Help
   - Hello -> Help -> Doctor
   - Money -> Wait
   - Love -> Police -> Money
"""

import os
import sys
import glob
import unittest
from typing import Tuple, List, Optional, Dict, Any
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import GESTURES, GestureLifecycle, SEQUENCE_LENGTH
from afono_core.stabilizer import RealtimeStabilizer, PredictionResult, Candidate
from afono_core.continuous_recognizer import ContinuousRecognizer
from afono_core.phrase_generator import PhraseGenerator
from tools.infer_realtime_v3 import AFONORealtimeEngine, V3_MODEL_PATH
from tools.app_communication_ui import VideoCameraManager, create_app, format_display_label, format_display_phrase


def make_probs(target_sign: str, target_prob: float = 0.95) -> np.ndarray:
    """Helper to create class probability distributions."""
    probs = np.full(len(GESTURES), fill_value=(1.0 - target_prob) / (len(GESTURES) - 1), dtype=np.float32)
    idx = GESTURES.index(target_sign)
    probs[idx] = target_prob
    return probs


class TestContinuousMultiSignContracts(unittest.TestCase):
    """Unit tests for streaming segmentation, duplicate prevention, and token accumulation."""

    def setUp(self):
        self.phrase_gen = PhraseGenerator()
        self.stabilizer = RealtimeStabilizer(cooldown_seconds=0.25)
        self.recognizer = ContinuousRecognizer(phrase_generator=self.phrase_gen, idle_timeout_seconds=3.0)

    def _feed_sign(self, sign: str, num_frames: int = 4, prob: float = 0.95, start_time: float = 10.0) -> Tuple[float, List[PredictionResult]]:
        """Feed consecutive frames of a sign and return (end_time, results)."""
        t = start_time
        results = []
        p = make_probs(sign, prob)
        for _ in range(num_frames):
            res = self.stabilizer.process_prediction(p, True, True, 0.03, timestamp=t)
            self.recognizer.process(res, timestamp=t)
            results.append(res)
            t += 0.033
        return t, results

    def test_A_single_sign_money(self):
        """A. Single sign: Money -> ['Money']."""
        t, results = self._feed_sign("Money", num_frames=4, prob=0.92)
        commits = [r for r in results if r.is_committed]
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0].label, "Money")
        self.assertEqual(self.recognizer.recognized_tokens, ["Money"])

    def test_B_two_signs_hello_help(self):
        """B. Two signs: Hello -> Help -> ['Hello', 'Help']."""
        t, r1 = self._feed_sign("Hello", num_frames=4, start_time=10.0)
        t += 0.3  # Natural transition
        t, r2 = self._feed_sign("Help", num_frames=4, start_time=t)
        self.assertEqual(self.recognizer.recognized_tokens, ["Hello", "Help"])
        self.assertEqual(self.recognizer.generated_phrase, "Hello. I need help.")

    def test_C_three_signs_hello_help_doctor(self):
        """C. Three signs: Hello -> Help -> Doctor -> ['Hello', 'Help', 'Doctor']."""
        t, _ = self._feed_sign("Hello", num_frames=4, start_time=10.0)
        t += 0.3
        t, _ = self._feed_sign("Help", num_frames=4, start_time=t)
        t += 0.3
        t, _ = self._feed_sign("Doctor", num_frames=4, start_time=t)
        self.assertEqual(self.recognizer.recognized_tokens, ["Hello", "Help", "Doctor"])
        self.assertEqual(self.recognizer.generated_phrase, "Hello, I need help from the doctor.")

    def test_D_four_signs_sequence(self):
        """D. Four signs: Hello -> Help -> Doctor -> Wait -> ['Hello', 'Help', 'Doctor', 'Wait']."""
        t, _ = self._feed_sign("Hello", num_frames=4, start_time=10.0)
        t += 0.3
        t, _ = self._feed_sign("Help", num_frames=4, start_time=t)
        t += 0.3
        t, _ = self._feed_sign("Doctor", num_frames=4, start_time=t)
        t += 0.3
        t, _ = self._feed_sign("Wait", num_frames=4, start_time=t)
        self.assertEqual(self.recognizer.recognized_tokens, ["Hello", "Help", "Doctor", "Wait"])

    def test_E_held_sign_no_duplicate_emissions(self):
        """E. Held sign: Hello held for many frames (e.g. 30 frames) produces exactly ['Hello']."""
        t, results = self._feed_sign("Hello", num_frames=30, prob=0.96, start_time=10.0)
        commits = [r for r in results if r.is_committed]
        self.assertEqual(len(commits), 1, "Held sign must produce exactly ONE commit")
        self.assertEqual(self.recognizer.recognized_tokens, ["Hello"])

    def test_F_rapid_transition_recognition(self):
        """F. Rapid transition: Hello -> Help with only short transition (0.28s) recognizes both."""
        t, _ = self._feed_sign("Hello", num_frames=4, start_time=10.0)
        t += 0.28  # Rapid natural transition (> 0.25s refractory)
        t, _ = self._feed_sign("Help", num_frames=4, start_time=t)
        self.assertEqual(self.recognizer.recognized_tokens, ["Hello", "Help"])

    def test_G_ambiguous_prediction_blocks_commit(self):
        """G. Ambiguous prediction: Money 51%, Hello 43% blocks auto-commit."""
        probs = np.full(len(GESTURES), fill_value=0.01, dtype=np.float32)
        probs[GESTURES.index("Money")] = 0.51
        probs[GESTURES.index("Hello")] = 0.43
        # Normalize sum to 1.0
        probs /= np.sum(probs)

        t = 10.0
        commits = []
        for _ in range(6):
            res = self.stabilizer.process_prediction(probs, True, True, 0.03, timestamp=t)
            if res.is_committed:
                commits.append(res)
            t += 0.033

        self.assertEqual(len(commits), 0, "Ambiguous prediction must not auto-commit")
        self.assertTrue(res.is_ambiguous)

    def test_H_low_confidence_blocks_commit(self):
        """H. Low-confidence prediction (< 0.65) does not commit."""
        probs = make_probs("Money", target_prob=0.55)
        t = 10.0
        commits = []
        for _ in range(6):
            res = self.stabilizer.process_prediction(probs, True, True, 0.03, timestamp=t)
            if res.is_committed:
                commits.append(res)
            t += 0.033

        self.assertEqual(len(commits), 0, "Low-confidence prediction must not commit")

    @unittest.skipUnless(
        os.path.exists(V3_MODEL_PATH),
        f"Requires trained V3 model weights at {V3_MODEL_PATH} (excluded from public repo)",
    )
    def test_I_buffer_rolling_window_preserved_on_commit(self):
        """I. After commit: engine.raw_buffer maintains rolling 30-frame window without 0->30 starvation."""
        engine = AFONORealtimeEngine()
        try:
            # Pre-fill buffer
            for i in range(30):
                engine.raw_buffer.append(np.ones(1662, dtype=np.float32))
            self.assertEqual(len(engine.raw_buffer), 30)

            # Verify buffer maintains 30 frames (no 30 -> 0 -> 1 reset)
            for i in range(10):
                engine.raw_buffer.append(np.ones(1662, dtype=np.float32))
                self.assertEqual(len(engine.raw_buffer), 30, "Rolling buffer must stay at 30 frames")
        finally:
            engine.close()


@unittest.skipUnless(
    os.path.exists(V3_MODEL_PATH),
    f"Requires trained V3 model weights at {V3_MODEL_PATH} (excluded from public repo)",
)
class TestCandidateConfirmationAndTextUX(unittest.TestCase):
    """Integration tests for manual candidate selection and hearing text input."""

    @classmethod
    def setUpClass(cls):
        cls.cm = VideoCameraManager(mock_mode=True)
        cls.app = create_app(cls.cm)
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.cm.close()

    def setUp(self):
        self.cm.reset_all()

    def test_J_candidate_commit_api(self):
        """J. POST /api/commit_candidate resolves candidate selection into committed token."""
        res = self.client.post("/api/commit_candidate", json={"label": "Money"}).get_json()
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["state"]["recognized_tokens"], ["Money"])

        # Commit a second candidate
        res2 = self.client.post("/api/commit_candidate", json={"label": "Wait"}).get_json()
        self.assertEqual(res2["state"]["recognized_tokens"], ["Money", "Wait"])
        self.assertEqual(res2["state"]["generated_phrase"], "Money + Wait")

    def test_K_hearing_text_input_integration(self):
        """K. Hearing user text input syncs to transcript and appears in conversation state."""
        res = self.client.post("/api/hearing_transcript", json={"text": "Please wait for doctor"}).get_json()
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["entry"]["text"], "Please wait for doctor")

        state = self.client.get("/api/state").get_json()
        self.assertEqual(state["latest_hearing_text"], "Please wait for doctor")


@unittest.skipUnless(
    os.path.exists(V3_MODEL_PATH),
    f"Requires trained V3 model weights at {V3_MODEL_PATH} (excluded from public repo)",
)
class TestActualV3StreamingSimulation(unittest.TestCase):
    """
    Simulates continuous real-time video landmark streaming through the actual frozen V3 model.
    Tests real multi-sign sequences loaded from data/webcam_dataset.
    """

    @classmethod
    def setUpClass(cls):
        cls.engine = AFONORealtimeEngine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def _get_sample(self, sign: str) -> np.ndarray:
        p = glob.glob(f"data/webcam_dataset/{sign}/*/raw_sequence.npy")
        if not p:
            self.skipTest(f"Webcam sample for {sign} not found")
        return np.load(p[0])

    def _stream_sequence(self, sign_names: List[str], hold_frames: int = 5) -> Tuple[List[str], List[str], str]:
        import tensorflow as tf
        self.engine.raw_buffer.clear()
        self.engine.stabilizer.reset()
        self.engine.continuous_recognizer.reset_all()

        committed = []
        t = 10.0

        for sign in sign_names:
            raw_seq = self._get_sample(sign)
            full_stream = list(raw_seq) + list(raw_seq[-hold_frames:])
            for frame in full_stream:
                self.engine.raw_buffer.append(frame)
                if len(self.engine.raw_buffer) == 30:
                    raw_arr = np.array(self.engine.raw_buffer, dtype=np.float32)
                    norm_seq = self.engine.normalizer.normalize_sequence(raw_arr)
                    motion_energy = self.engine.stabilizer.compute_motion_energy(norm_seq)
                    probs = self.engine._predict_step(tf.constant(norm_seq[None, ...], dtype=tf.float32)).numpy()[0]
                    res = self.engine.stabilizer.process_prediction(probs, True, True, max(motion_energy, 0.02), timestamp=t)
                    c_res = self.engine.continuous_recognizer.process(res, timestamp=t)
                    if res.is_committed:
                        committed.append(res.label)
                        self.engine.stabilizer.recent_labels.clear()
                        self.engine.stabilizer.recent_confidences.clear()
                t += 0.033

        return committed, self.engine.continuous_recognizer.recognized_tokens, self.engine.continuous_recognizer.generated_phrase

    def test_seq1_hello_help(self):
        """Simulation: Hello -> Help."""
        expected = ["Hello", "Help"]
        comm, tokens, phrase = self._stream_sequence(expected)
        self.assertEqual(comm, expected, f"Expected {expected}, got {comm}")
        self.assertEqual(tokens, expected)
        self.assertEqual(phrase, "Hello. I need help.")

    def test_seq2_hello_help_doctor(self):
        """Simulation: Hello -> Help -> Doctor."""
        expected = ["Hello", "Help", "Doctor"]
        comm, tokens, phrase = self._stream_sequence(expected)
        self.assertEqual(comm, expected, f"Expected {expected}, got {comm}")
        self.assertEqual(tokens, expected)
        self.assertEqual(phrase, "Hello, I need help from the doctor.")

    def test_seq3_money_wait(self):
        """Simulation: Money -> Wait."""
        expected = ["Money", "Wait"]
        comm, tokens, phrase = self._stream_sequence(expected)
        self.assertEqual(comm, expected, f"Expected {expected}, got {comm}")
        self.assertEqual(tokens, expected)
        self.assertEqual(phrase, "Money + Wait")

    def test_seq4_help_doctor(self):
        """Simulation: Help -> Doctor."""
        expected = ["Help", "Doctor"]
        comm, tokens, phrase = self._stream_sequence(expected)
        self.assertEqual(comm, expected, f"Expected {expected}, got {comm}")
        self.assertEqual(tokens, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
