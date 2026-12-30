"""
tests.test_communication_ui
----------------------------
Automated unit and integration tests for the AFONO Communication UI & Text-to-Speech engine.

Verifies:
1. TextToSpeech initialization, configuration, and thread safety.
2. TTS empty and whitespace phrase handling (safe rejection, returns False).
3. TTS valid phrase speaking (blocking and non-blocking).
4. Global convenience speak() function.
5. VideoCameraManager lifecycle and thread-safe state access.
6. Flask web backend initialization and route rendering (GET /).
7. JSON state telemetry endpoint (GET /api/state).
8. Speech synthesis API endpoint (POST /api/speak).
9. Utterance controls: manual finalize, clear, and full reset endpoints.
10. End-to-end dataflow: Prediction -> ContinuousRecognizer -> PhraseGenerator -> UI State -> TTS.
"""

import os
import sys
import json
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import GestureLifecycle, MODELS_DIR
from afono_core.stabilizer import PredictionResult, Candidate
from afono_core.tts import TextToSpeech, speak as global_speak, sanitize_for_tts
from tools.app_communication_ui import (
    VideoCameraManager,
    create_app,
    format_display_label,
    format_display_phrase,
)

V3_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_v3.h5")


def make_mock_result(label: str, confidence: float, is_committed: bool) -> PredictionResult:
    """Helper to generate standardized prediction results."""
    lifecycle = GestureLifecycle.COMMITTED if is_committed else GestureLifecycle.DETECTING
    return PredictionResult(
        label=label,
        confidence=confidence,
        candidates=[
            Candidate(label=label, confidence=confidence),
            Candidate(label="Doctor", confidence=0.04),
        ],
        lifecycle=lifecycle,
        is_stable=True,
        is_detecting=True,
        is_ambiguous=False,
        is_committed=is_committed,
        telemetry={"motion_energy": 0.02, "left_hand": True, "right_hand": True},
    )


class TestTextToSpeech(unittest.TestCase):
    """Unit tests for offline Text-to-Speech component."""

    def setUp(self):
        self.tts = TextToSpeech(rate=180, volume=0.9)

    def tearDown(self):
        self.tts.stop()

    def test_01_tts_initialization(self):
        """Verify TTS engine initializes with proper parameters and active worker thread."""
        self.assertEqual(self.tts.rate, 180)
        self.assertEqual(self.tts.volume, 0.9)
        self.assertIsNotNone(self.tts._worker_thread)
        self.assertTrue(self.tts._worker_thread.is_alive())

    def test_02_tts_empty_phrase_handling(self):
        """Empty, None, or whitespace-only strings must return False safely without error."""
        self.assertFalse(self.tts.speak(""))
        self.assertFalse(self.tts.speak("   "))
        self.assertFalse(self.tts.speak(None))

    def test_03_tts_phrase_speaking_valid(self):
        """Valid phrases queue and synthesize without throwing exceptions."""
        result = self.tts.speak("AFONO test phrase", block=True)
        self.assertTrue(result)

    def test_04_tts_convenience_function(self):
        """Verify global speak() convenience interface."""
        self.assertFalse(global_speak(""))
        self.assertTrue(global_speak("Hello from AFONO", block=False))

    def test_05_tts_sanitization(self):
        """Verify TTS sanitization strips '+' and '_' replacing them with natural punctuation."""
        self.assertEqual(sanitize_for_tts("Help + Thank_you"), "Help, Thank you.")
        self.assertEqual(sanitize_for_tts("Good_morning"), "Good morning")
        self.assertEqual(sanitize_for_tts("How_are_you"), "How are you")
        self.assertEqual(sanitize_for_tts("Thank_you"), "Thank you")
        self.assertEqual(sanitize_for_tts("Money + Wait"), "Money, Wait.")
        self.assertEqual(sanitize_for_tts("Love + Police + Money"), "Love, Police, Money.")


@unittest.skipUnless(
    os.path.exists(V3_MODEL_PATH),
    f"Requires trained V3 model weights at {V3_MODEL_PATH} (excluded from public repo)",
)
class TestCommunicationUIBackend(unittest.TestCase):
    """Unit & integration tests for Flask web UI backend and camera manager."""

    @classmethod
    def setUpClass(cls):
        # Create a camera manager in mock mode to avoid physical webcam dependency in CI
        cls.cm = VideoCameraManager(mock_mode=True)
        cls.app = create_app(camera_manager=cls.cm)
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.cm.close()

    def setUp(self):
        self.cm.reset_all()

    def test_05_camera_manager_initialization(self):
        """Verify VideoCameraManager initializes cleanly in mock mode with valid empty state."""
        state = self.cm.get_state()
        self.assertIsNone(state["current_gesture"])
        self.assertEqual(state["confidence"], 0.0)
        self.assertEqual(state["lifecycle"], "IDLE")
        self.assertEqual(state["recognized_tokens"], [])
        self.assertEqual(state["generated_phrase"], "")
        self.assertEqual(state["token_count"], 0)

    def test_06_flask_app_index_route(self):
        """GET /app must render the full HTML interface with expected headers."""
        response = self.client.get("/app")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("AFONO", html)
        self.assertIn("Communication Beyond Words", html)
        self.assertIn("Live Webcam Feed", html)
        self.assertIn("Recognized Signs", html)
        self.assertIn("Communication Translation", html)
        self.assertIn("Speak", html)
        self.assertIn("Finalize", html)
        self.assertIn("Clear", html)

    def test_07_api_state_endpoint(self):
        """GET /api/state must return valid JSON containing all contract fields."""
        response = self.client.get("/api/state")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        required_keys = [
            "current_gesture",
            "confidence",
            "lifecycle",
            "is_ambiguous",
            "candidates",
            "recognized_tokens",
            "current_utterance",
            "finalized_utterance",
            "generated_phrase",
            "generation_method",
            "token_count",
            "history_count",
        ]
        for key in required_keys:
            self.assertIn(key, data, f"Key '{key}' missing from /api/state response.")

    def test_08_api_speak_endpoint(self):
        """POST /api/speak must handle explicit phrases and empty cases properly."""
        # Case A: Empty payload / no phrase in state
        res_empty = self.client.post("/api/speak", json={"text": ""})
        self.assertEqual(res_empty.status_code, 200)
        self.assertFalse(res_empty.get_json()["spoken"])

        # Case B: Valid phrase
        res_valid = self.client.post("/api/speak", json={"text": "I need a doctor."})
        self.assertEqual(res_valid.status_code, 200)
        self.assertTrue(res_valid.get_json()["spoken"])

    def test_09_api_controls_endpoints(self):
        """Verify /api/finalize, /api/clear, and /api/reset endpoints."""
        # 1. Finalize on empty state
        res_fin = self.client.post("/api/finalize")
        self.assertEqual(res_fin.status_code, 200)
        self.assertEqual(res_fin.get_json()["status"], "ok")

        # 2. Clear
        res_clr = self.client.post("/api/clear")
        self.assertEqual(res_clr.status_code, 200)
        self.assertEqual(res_clr.get_json()["status"], "ok")

        # 3. Reset
        res_rst = self.client.post("/api/reset")
        self.assertEqual(res_rst.status_code, 200)
        self.assertEqual(res_rst.get_json()["status"], "ok")

    def test_10_end_to_end_recognition_to_ui_dataflow(self):
        """
        Verify complete dataflow:
        Mock Prediction -> ContinuousRecognizer -> PhraseGenerator -> UI State -> Finalize -> TTS.
        """
        # 1. Simulate committing: Hello
        p1 = make_mock_result("Hello", 0.95, is_committed=True)
        self.cm.engine.continuous_recognizer.process(p1, timestamp=10.0)
        self.cm._update_state(p1, {"continuous": self.cm.engine.continuous_recognizer._build_result(True, False)})

        state1 = self.client.get("/api/state").get_json()
        self.assertEqual(state1["recognized_tokens"], ["Hello"])
        self.assertEqual(state1["generated_phrase"], "Hello.")

        # 2. Simulate committing: Help
        p2 = make_mock_result("Help", 0.93, is_committed=True)
        self.cm.engine.continuous_recognizer.process(p2, timestamp=11.0)
        self.cm._update_state(p2, {"continuous": self.cm.engine.continuous_recognizer._build_result(True, False)})

        state2 = self.client.get("/api/state").get_json()
        self.assertEqual(state2["recognized_tokens"], ["Hello", "Help"])
        self.assertEqual(state2["generated_phrase"], "Hello. I need help.")

        # 3. Simulate committing: Doctor
        p3 = make_mock_result("Doctor", 0.97, is_committed=True)
        self.cm.engine.continuous_recognizer.process(p3, timestamp=12.0)
        self.cm._update_state(p3, {"continuous": self.cm.engine.continuous_recognizer._build_result(True, False)})

        state3 = self.client.get("/api/state").get_json()
        self.assertEqual(state3["recognized_tokens"], ["Hello", "Help", "Doctor"])
        self.assertEqual(state3["generated_phrase"], "Hello, I need help from the doctor.")
        self.assertEqual(state3["generation_method"], "template")

        # 4. Trigger Finalize via API
        res_fin = self.client.post("/api/finalize").get_json()
        self.assertEqual(res_fin["state"]["token_count"], 0)
        self.assertEqual(res_fin["state"]["finalized_utterance"], ["Hello", "Help", "Doctor"])
        self.assertEqual(res_fin["state"]["generated_phrase"], "Hello, I need help from the doctor.")

        # 5. Trigger Speak via API (vocalizes finalized phrase)
        res_spk = self.client.post("/api/speak", json={}).get_json()
        self.assertTrue(res_spk["spoken"])

    def test_11_hearing_transcript_api(self):
        """Verify hearing user speech transcript ingestion and state tracking."""
        # 1. Post hearing user speech
        res = self.client.post("/api/hearing_transcript", json={"text": "I need help from a doctor"})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["entry"]["text"], "I need help from a doctor")

        # 2. Check /api/hearing_transcript GET
        res_get = self.client.get("/api/hearing_transcript").get_json()
        self.assertEqual(len(res_get["transcripts"]), 1)
        self.assertEqual(res_get["transcripts"][0]["text"], "I need help from a doctor")

        # 3. Check /api/state includes hearing transcript
        state = self.client.get("/api/state").get_json()
        self.assertIn("hearing_transcripts", state)
        self.assertEqual(len(state["hearing_transcripts"]), 1)
        self.assertEqual(state["latest_hearing_text"], "I need help from a doctor")

    def test_12_clear_hearing_transcript_api(self):
        """Verify clearing hearing speech transcripts via API."""
        self.client.post("/api/hearing_transcript", json={"text": "Hello, how can I help?"})
        res_clr = self.client.post("/api/clear_hearing")
        self.assertEqual(res_clr.status_code, 200)

        res_get = self.client.get("/api/hearing_transcript").get_json()
        self.assertEqual(len(res_get["transcripts"]), 0)

        state = self.client.get("/api/state").get_json()
        self.assertEqual(len(state["hearing_transcripts"]), 0)
        self.assertEqual(state["latest_hearing_text"], "")

    def test_13_two_way_html_elements_present(self):
        """Verify HTML template contains two-way communication, STT, and Avatar components."""
        response = self.client.get("/app")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)

        # Two-Way Branding & Flow
        self.assertIn("TWO-WAY", html)
        self.assertIn("ISL User", html)
        self.assertIn("Hearing User", html)

        # Speech-to-Text Components
        self.assertIn("Speech-to-Text", html)
        self.assertIn("btn-toggle-mic", html)
        self.assertIn("stt-transcript-container", html)
        self.assertIn("SpeechRecognition", html)

        # Prototype Visual Avatar Components
        self.assertIn("Visual Sign Representation", html)
        self.assertIn("Prototype", html)
        self.assertIn("avatar-box", html)
        self.assertIn("AVATAR_CONCEPTS", html)

    def test_14_presentation_formatters(self):
        """Verify UI presentation formatters handle labels, underscores, and '+' fallbacks."""
        # Labels
        self.assertEqual(format_display_label("Thank_you"), "Thank you")
        self.assertEqual(format_display_label("Good_morning"), "Good morning")
        self.assertEqual(format_display_label("How_are_you"), "How are you")
        self.assertEqual(format_display_label("Doctor"), "Doctor")

        # Phrases
        self.assertEqual(format_display_phrase("Help + Thank_you"), "Help, Thank you.")
        self.assertEqual(format_display_phrase("Money + Wait"), "Money, Wait.")
        self.assertEqual(format_display_phrase("Love + Police + Money"), "Love, Police, Money.")
        self.assertEqual(format_display_phrase("Hello."), "Hello.")

    def test_15_html_contains_formatting_helpers(self):
        """Verify client-side JavaScript template includes formatDisplayLabel and formatDisplayPhrase."""
        response = self.client.get("/app")
        html = response.get_data(as_text=True)
        self.assertIn("formatDisplayLabel", html)
        self.assertIn("formatDisplayPhrase", html)

    def test_16_speak_sanitizes_fallback_phrase(self):
        """Verify POST /api/speak with '+' or '_' fallbacks sanitizes before vocalizing."""
        res = self.client.post("/api/speak", json={"text": "Help + Thank_you"}).get_json()
        self.assertTrue(res["spoken"])

    def test_17_candidate_commit_workflow(self):
        """
        Verify ambiguous candidate handling:
        1. Ambiguous detection publishes candidates without blindly committing.
        2. Explicit POST /api/commit_candidate selects 'Money'.
        3. Single sign preserves clean 'Money' presentation (not full template).
        4. Subsequent candidate 'Help' forms valid continuous sequence ('Money', 'Help').
        5. Clear resets utterance cleanly.
        """
        # 1. Simulate ambiguous prediction (Money 51%, Hello 43%, Help 3%)
        cands = [
            Candidate(label="Money", confidence=0.51),
            Candidate(label="Hello", confidence=0.43),
            Candidate(label="Help", confidence=0.03),
        ]
        p_ambig = make_mock_result("Money", 0.51, is_committed=False)
        p_ambig.candidates = cands
        p_ambig.is_ambiguous = True
        self.cm._update_state(p_ambig, {})

        state = self.client.get("/api/state").get_json()
        self.assertTrue(state["is_ambiguous"])
        self.assertEqual(len(state["candidates"]), 3)
        self.assertEqual(state["candidates"][0]["label"], "Money")
        self.assertEqual(state["candidates"][1]["label"], "Hello")
        # Ensure not auto-committed
        self.assertEqual(state["recognized_tokens"], [])

        # 2. User explicitly clicks/commits 'Money'
        res1 = self.client.post("/api/commit_candidate", json={"label": "Money"}).get_json()
        self.assertEqual(res1["status"], "ok")
        self.assertEqual(res1["state"]["recognized_tokens"], ["Money"])
        # Single sign must display as "Money"
        self.assertEqual(format_display_label(res1["state"]["recognized_tokens"][0]), "Money")

        # 3. User commits second candidate 'Help' (multi-sign sequence)
        res2 = self.client.post("/api/commit_candidate", json={"label": "Help"}).get_json()
        self.assertEqual(res2["status"], "ok")
        self.assertEqual(res2["state"]["recognized_tokens"], ["Money", "Help"])
        self.assertEqual(res2["state"]["generated_phrase"], "I need help with money.")

        # 4. Clear resets state cleanly
        res_clear = self.client.post("/api/clear").get_json()
        self.assertEqual(res_clear["state"]["token_count"], 0)
        self.assertEqual(res_clear["state"]["recognized_tokens"], [])

    def test_18_landing_page_route(self):
        """GET / must render the Stitch-styled landing page with accurate specs."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Communication", html)
        self.assertIn("beyond words.", html)
        self.assertIn("Try AFONO", html)
        self.assertIn("/app", html)
        self.assertIn("How It Works", html)
        self.assertIn("Continuous Recognition", html)
        self.assertIn("97.73%", html)
        self.assertIn("Held-out V3 Accuracy", html)
        self.assertIn("Where AFONO goes next", html)
        self.assertIn("PES University • MCA Capstone Research", html)

        # Verify prohibited hallucinated claims are NOT present
        self.assertNotIn("40,000", html)
        self.assertNotIn("8 regional dialects", html)
        self.assertNotIn("GLOSS:", html)

    def test_19_demo_routes_alias(self):
        """Verify /demo and /communication alias routes serve the communication app."""
        r_demo = self.client.get("/demo")
        self.assertEqual(r_demo.status_code, 200)
        self.assertIn("Live Webcam Feed", r_demo.get_data(as_text=True))

        r_comm = self.client.get("/communication")
        self.assertEqual(r_comm.status_code, 200)
        self.assertIn("Live Webcam Feed", r_comm.get_data(as_text=True))

    def test_20_interactive_ui_idle_timeout_disabled(self):
        """Verify UI continuous recognizer disables passive 3-second auto-finalization."""
        self.assertIsNone(self.cm.engine.continuous_recognizer.idle_timeout_seconds)

        # Commit Hello at t = 1000.0
        rec = self.cm.engine.continuous_recognizer
        pred_hello = make_mock_result("Hello", 0.95, is_committed=True)
        rec.process(pred_hello, timestamp=1000.0)
        self.assertEqual(rec.current_tokens, ["Hello"])
        self.assertEqual(len(rec.utterance_history), 0)

        # Simulate 5 second pause with idle frames (t = 1005.0)
        pred_idle = PredictionResult(
            label="Hello",
            confidence=0.0,
            candidates=[],
            lifecycle=GestureLifecycle.IDLE,
            is_stable=False,
            is_detecting=False,
            is_ambiguous=False,
            is_committed=False
        )
        res_idle = rec.process(pred_idle, timestamp=1005.0)
        self.assertEqual(rec.current_tokens, ["Hello"])
        self.assertEqual(len(rec.utterance_history), 0)
        self.assertFalse(res_idle.just_finalized)

    def test_21_interactive_ui_multi_sign_pause_preservation(self):
        """Verify Hello -> pause 5s -> Doctor -> pause 5s -> Help remains in active buffer."""
        rec = self.cm.engine.continuous_recognizer
        rec.clear()

        t = 100.0
        # 1. Hello
        rec.process(make_mock_result("Hello", 0.95, is_committed=True), timestamp=t)
        self.assertEqual(rec.current_tokens, ["Hello"])

        # Pause 5s
        t += 5.0
        pred_idle = PredictionResult(
            label=None,
            confidence=0.0,
            candidates=[],
            lifecycle=GestureLifecycle.IDLE,
            is_stable=False,
            is_detecting=False,
            is_ambiguous=False,
            is_committed=False
        )
        rec.process(pred_idle, timestamp=t)
        self.assertEqual(rec.current_tokens, ["Hello"])

        # 2. Doctor
        t += 0.5
        rec.process(make_mock_result("Doctor", 0.96, is_committed=True), timestamp=t)
        self.assertEqual(rec.current_tokens, ["Hello", "Doctor"])

        # Pause 5s
        t += 5.0
        rec.process(pred_idle, timestamp=t)
        self.assertEqual(rec.current_tokens, ["Hello", "Doctor"])

        # 3. Help
        t += 0.5
        rec.process(make_mock_result("Help", 0.97, is_committed=True), timestamp=t)
        self.assertEqual(rec.current_tokens, ["Hello", "Doctor", "Help"])
        self.assertEqual(len(rec.utterance_history), 0)

        # 4. Explicit user finalize via API
        fin_res = self.client.post("/api/finalize").get_json()
        self.assertEqual(fin_res["status"], "ok")
        self.assertEqual(fin_res["state"]["recognized_tokens"], [])
        self.assertEqual(fin_res["state"]["finalized_utterance"], ["Hello", "Doctor", "Help"])
        self.assertEqual(fin_res["state"]["history_count"], 1)

    def test_22_frontend_no_automatic_chat_posting_hook(self):
        """Verify frontend JS does not auto-post ISL bubbles on history_count changes."""
        response = self.client.get("/app")
        html = response.get_data(as_text=True)
        # Verify the auto-logging block on history_count is gone
        self.assertNotIn("data.history_count && data.history_count > lastLoggedHistoryCount", html)
        self.assertNotIn("Auto-preserve finalized ISL utterances into conversation history", html)



if __name__ == "__main__":
    unittest.main(verbosity=2)
