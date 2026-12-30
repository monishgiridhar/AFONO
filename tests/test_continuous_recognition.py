"""
tests.test_continuous_recognition
----------------------------------
Unit tests for continuous token accumulation, utterance lifecycle,
and deterministic phrase generation.

Verifies:
1. Committed tokens accumulated into current utterance.
2. Non-committed predictions (IDLE, DETECTING, STABLE, COOLDOWN) ignored.
3. Holding duplicate suppression (duplicate tokens rejected while held).
4. Confidence and timestamp preservation.
5. Manual finalization via finalize().
6. Empty finalization handled safely (no crash, empty result).
7. Clear and full reset operations.
8. Utterance history retention across multiple finalized utterances.
9. 1-token, 2-token, and 3-token phrase template generation.
10. Unsupported combination fallback (deterministic token-joining, zero hallucination).
11. Idle timeout auto-finalization.
"""

import os
import sys
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    GestureLifecycle,
)
from afono_core.stabilizer import PredictionResult, Candidate
from afono_core.phrase_generator import PhraseGenerator
from afono_core.continuous_recognizer import (
    ContinuousRecognizer,
    ContinuousRecognitionResult,
    TokenEntry,
)


def make_prediction_result(
    label: str,
    confidence: float,
    is_committed: bool,
    is_detecting: bool = True,
    is_stable: bool = True,
    lifecycle: GestureLifecycle = GestureLifecycle.COMMITTED,
) -> PredictionResult:
    """Helper to create standardized PredictionResult instances."""
    return PredictionResult(
        label=label,
        confidence=confidence,
        candidates=[Candidate(label=label, confidence=confidence)],
        lifecycle=lifecycle if is_committed else GestureLifecycle.DETECTING,
        is_stable=is_stable,
        is_detecting=is_detecting,
        is_ambiguous=False,
        is_committed=is_committed,
        telemetry={"motion_energy": 0.02, "left_hand": True, "right_hand": True},
    )


class TestPhraseGenerator(unittest.TestCase):
    """Test deterministic rule-based phrase generation."""

    def setUp(self):
        self.generator = PhraseGenerator()

    def test_01_single_token_templates(self):
        """Verify each of the 11 single-sign templates."""
        expected = {
            "Hello": "Hello.",
            "Help": "I need help.",
            "Doctor": "I need a doctor.",
            "Pain": "I am in pain.",
            "Allergy": "I have an allergy.",
            "Police": "Please call the police.",
            "Wait": "Please wait.",
            "Thank_you": "Thank you.",
            "Money": "I need money.",
            "Love": "Love.",
            "Accident": "There was an accident.",
        }
        for token, exp_phrase in expected.items():
            phrase, method = self.generator.generate([token])
            self.assertEqual(phrase, exp_phrase, f"Failed for token '{token}'")
            self.assertEqual(method, "template")

    def test_02_two_token_templates(self):
        """Verify required 2-token combinations."""
        cases = [
            (["Hello", "Help"], "Hello. I need help."),
            (["Hello", "Doctor"], "Hello, I need to see the doctor."),
            (["Help", "Doctor"], "I need help from the doctor."),
            (["Pain", "Doctor"], "I am in pain. I need the doctor."),
            (["Pain", "Help"], "I am in pain. I need help."),
            (["Allergy", "Doctor"], "I have an allergy. I need the doctor."),
            (["Accident", "Help"], "There has been an accident. I need help."),
            (["Accident", "Police"], "There has been an accident. Please call the police."),
            (["Thank_you", "Doctor"], "Thank you, doctor."),
            (["Wait", "Doctor"], "Please wait for the doctor."),
        ]
        for tokens, exp_phrase in cases:
            phrase, method = self.generator.generate(tokens)
            self.assertEqual(phrase, exp_phrase, f"Failed for pair {tokens}")
            self.assertEqual(method, "template")

    def test_03_three_token_templates(self):
        """Verify 3-token combinations."""
        cases = [
            (["Hello", "Help", "Doctor"], "Hello, I need help from the doctor."),
            (["Hello", "Pain", "Doctor"], "Hello. I am in pain. I need a doctor."),
            (["Hello", "Allergy", "Doctor"], "Hello. I have an allergy. I need a doctor."),
            (["Accident", "Help", "Doctor"], "There was an accident. I need help from a doctor."),
            (["Accident", "Help", "Police"], "There was an accident. I need help. Please call the police."),
        ]
        for tokens, exp_phrase in cases:
            phrase, method = self.generator.generate(tokens)
            self.assertEqual(phrase, exp_phrase, f"Failed for triplet {tokens}")
            self.assertEqual(method, "template")

    def test_04_unsupported_combinations_fallback(self):
        """Unsupported combinations must fall back to joined string with zero hallucination."""
        unsupported = ["Money", "Wait"]
        phrase, method = self.generator.generate(unsupported)
        self.assertEqual(phrase, "Money + Wait")
        self.assertEqual(method, "fallback")

        unsupported3 = ["Love", "Police", "Money"]
        phrase3, method3 = self.generator.generate(unsupported3)
        self.assertEqual(phrase3, "Love + Police + Money")
        self.assertEqual(method3, "fallback")

    def test_05_empty_input_handling(self):
        """Empty or whitespace-only inputs must return empty string safely."""
        self.assertEqual(self.generator.generate([]), ("", "empty"))
        self.assertEqual(self.generator.generate(["  ", ""]), ("", "empty"))

    def test_06_ten_specific_phrase_templates(self):
        """Verify all 10 specific phrase templates required for natural ISL interaction."""
        templates_to_verify = [
            (["Hello", "Help", "Doctor"], "Hello, I need help from the doctor."),
            (["Hello", "Doctor"], "Hello, I need to see the doctor."),
            (["Help", "Doctor"], "I need help from the doctor."),
            (["Pain", "Doctor"], "I am in pain. I need the doctor."),
            (["Allergy", "Doctor"], "I have an allergy. I need the doctor."),
            (["Accident", "Help"], "There has been an accident. I need help."),
            (["Accident", "Police"], "There has been an accident. Please call the police."),
            (["Money", "Help"], "I need help with money."),
            (["Hello", "Thank_you"], "Hello, thank you."),
            (["Help", "Thank_you"], "I need help. Thank you."),
        ]
        for tokens, expected_phrase in templates_to_verify:
            phrase, method = self.generator.generate(tokens)
            self.assertEqual(phrase, expected_phrase, f"Template mismatch for {tokens}")
            self.assertEqual(method, "template")


class TestContinuousRecognizer(unittest.TestCase):
    """Test token accumulation, duplicate suppression, and utterance lifecycle."""

    def setUp(self):
        self.recognizer = ContinuousRecognizer(idle_timeout_seconds=2.0)

    def test_06_committed_tokens_accumulate(self):
        """Only is_committed=True events append tokens to the active utterance."""
        t = 1.0

        # DETECTING should not accumulate
        res = self.recognizer.process(make_prediction_result("Hello", 0.85, is_committed=False), timestamp=t)
        self.assertEqual(res.token_count, 0)
        self.assertEqual(res.recognized_tokens, [])

        # COMMITTED appends
        t += 0.1
        res = self.recognizer.process(make_prediction_result("Hello", 0.96, is_committed=True), timestamp=t)
        self.assertEqual(res.token_count, 1)
        self.assertEqual(res.recognized_tokens, ["Hello"])
        self.assertTrue(res.just_committed)

        # Transition DETECTING does not append
        t += 0.5
        res = self.recognizer.process(make_prediction_result("Doctor", 0.75, is_committed=False), timestamp=t)
        self.assertEqual(res.token_count, 1)

        # COMMITTED Doctor appends
        t += 0.2
        res = self.recognizer.process(make_prediction_result("Doctor", 0.94, is_committed=True), timestamp=t)
        self.assertEqual(res.token_count, 2)
        self.assertEqual(res.recognized_tokens, ["Hello", "Doctor"])
        self.assertEqual(res.generated_phrase, "Hello, I need to see the doctor.")

    def test_07_duplicate_suppression_while_holding(self):
        """Holding the same sign continuously across multiple frames must NOT add duplicates."""
        t = 10.0

        # First commit: added
        res = self.recognizer.process(make_prediction_result("Help", 0.95, is_committed=True), timestamp=t)
        self.assertEqual(res.token_count, 1)

        # Subsequent frames holding the exact same sign
        for _ in range(5):
            t += 0.05
            res = self.recognizer.process(make_prediction_result("Help", 0.96, is_committed=True), timestamp=t)
            self.assertEqual(res.token_count, 1)
            self.assertFalse(res.just_committed)

        self.assertEqual(res.recognized_tokens, ["Help"])

    def test_08_confidence_and_timestamp_preservation(self):
        """Token confidences and timestamps must be strictly tracked and accessible."""
        t1, c1 = 12.34, 0.925
        t2, c2 = 14.56, 0.981

        self.recognizer.process(make_prediction_result("Pain", c1, is_committed=True), timestamp=t1)
        res = self.recognizer.process(make_prediction_result("Doctor", c2, is_committed=True), timestamp=t2)

        self.assertEqual(res.token_timestamps, [t1, t2])
        self.assertAlmostEqual(res.token_confidences[0], c1, places=3)
        self.assertAlmostEqual(res.token_confidences[1], c2, places=3)

    def test_09_manual_finalization_via_finalize(self):
        """Calling finalize() stores utterance in history and resets active buffer."""
        self.recognizer.process(make_prediction_result("Hello", 0.95, is_committed=True), timestamp=1.0)
        self.recognizer.process(make_prediction_result("Help", 0.92, is_committed=True), timestamp=2.0)

        # Before finalize: 2 tokens in buffer
        self.assertEqual(self.recognizer.current_tokens, ["Hello", "Help"])

        # Finalize
        res = self.recognizer.finalize()
        self.assertTrue(res.just_finalized)
        self.assertEqual(res.token_count, 0)
        self.assertEqual(res.finalized_utterance, ["Hello", "Help"])
        self.assertEqual(res.generated_phrase, "Hello. I need help.")
        self.assertEqual(res.generation_method, "template")
        self.assertEqual(self.recognizer.utterance_history, [["Hello", "Help"]])

    def test_10_empty_finalization_is_safe(self):
        """Calling finalize() when buffer is empty must return safely without error."""
        res = self.recognizer.finalize()
        self.assertFalse(res.just_finalized)
        self.assertEqual(res.token_count, 0)
        self.assertEqual(res.finalized_utterance, [])
        self.assertEqual(res.generated_phrase, "")
        self.assertEqual(res.generation_method, "empty")
        self.assertEqual(self.recognizer.utterance_history, [])

    def test_11_clear_and_reset_all(self):
        """clear() clears active buffer, reset_all() wipes active buffer and history."""
        # Add and finalize utterance 1
        self.recognizer.process(make_prediction_result("Hello", 0.95, is_committed=True), timestamp=1.0)
        self.recognizer.finalize()
        self.assertEqual(len(self.recognizer.utterance_history), 1)

        # Add active tokens
        self.recognizer.process(make_prediction_result("Doctor", 0.95, is_committed=True), timestamp=2.0)
        self.assertEqual(self.recognizer.current_tokens, ["Doctor"])

        # clear() should discard active tokens, but history remains
        self.recognizer.clear()
        self.assertEqual(self.recognizer.current_tokens, [])
        self.assertEqual(len(self.recognizer.utterance_history), 1)

        # reset_all() should clear active and history
        self.recognizer.reset_all()
        self.assertEqual(self.recognizer.current_tokens, [])
        self.assertEqual(self.recognizer.utterance_history, [])
        self.assertEqual(self.recognizer.last_finalized_phrase, "")

    def test_12_utterance_history_sequence(self):
        """Multiple distinct utterances must be cleanly logged in history in chronological order."""
        # Utterance 1: Hello
        self.recognizer.process(make_prediction_result("Hello", 0.95, is_committed=True), timestamp=1.0)
        self.recognizer.finalize()

        # Utterance 2: Pain -> Doctor
        self.recognizer.process(make_prediction_result("Pain", 0.91, is_committed=True), timestamp=3.0)
        self.recognizer.process(make_prediction_result("Doctor", 0.97, is_committed=True), timestamp=4.0)
        self.recognizer.finalize()

        # Utterance 3: Thank_you
        self.recognizer.process(make_prediction_result("Thank_you", 0.98, is_committed=True), timestamp=6.0)
        self.recognizer.finalize()

        self.assertEqual(
            self.recognizer.utterance_history,
            [
                ["Hello"],
                ["Pain", "Doctor"],
                ["Thank_you"],
            ]
        )

    def test_13_idle_timeout_auto_finalization(self):
        """Inactivity exceeding idle_timeout_seconds auto-finalizes the utterance."""
        rec = ContinuousRecognizer(idle_timeout_seconds=1.5)

        # Commit sign at t = 10.0
        rec.process(make_prediction_result("Police", 0.95, is_committed=True), timestamp=10.0)
        self.assertEqual(rec.current_tokens, ["Police"])

        # Active hand but not exceeding timeout at t = 11.0 (elapsed = 1.0 < 1.5)
        res = rec.process(make_prediction_result("Police", 0.20, is_committed=False, is_detecting=False), timestamp=11.0)
        self.assertFalse(res.just_finalized)
        self.assertEqual(len(rec.utterance_history), 0)

        # Exceed timeout at t = 11.6 (elapsed = 1.6 > 1.5)
        res = rec.process(make_prediction_result("Police", 0.10, is_committed=False, is_detecting=False), timestamp=11.6)
        self.assertTrue(res.just_finalized)
        self.assertEqual(rec.current_tokens, [])
        self.assertEqual(rec.utterance_history, [["Police"]])
        self.assertEqual(res.generated_phrase, "Please call the police.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
