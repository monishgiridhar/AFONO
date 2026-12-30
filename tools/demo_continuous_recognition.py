"""
tools.demo_continuous_recognition
---------------------------------
Demonstration of Continuous ISL Sign Recognition & Deterministic Phrase Generation.

SCIENTIFIC SCOPE NOTE
---------------------
This tool demonstrates continuous recognition of the trained 11-sign vocabulary
with deterministic phrase assembly. It is NOT full continuous sentence-level
ISL translation; it recognizes discrete sign tokens executed in sequence and
assembles them via rule-based templates.

Demonstration sequence:
1. Scenario A: Emergency Consultation Sequence
   Hello (COMMITTED) -> Help (COMMITTED) -> Doctor (COMMITTED) -> FINALIZE
   Output: "Hello. I need help from the doctor."

2. Scenario B: Duplicate Suppression Verification
   Holding "Help" over multiple frames without generating duplicate tokens.

3. Scenario C: Unsupported Combination Fallback
   Money (COMMITTED) -> Wait (COMMITTED) -> FINALIZE
   Output: "Money + Wait" (Safe fallback, zero hallucination).
"""

import os
import sys
import time

# Ensure repository root is on Python path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from afono_core.config import GestureLifecycle
from afono_core.stabilizer import PredictionResult, Candidate
from afono_core.continuous_recognizer import ContinuousRecognizer
from afono_core.phrase_generator import PhraseGenerator


def make_mock_result(label: str, confidence: float, is_committed: bool, is_detecting: bool = True) -> PredictionResult:
    """Create a mock PredictionResult object for simulation."""
    lifecycle = GestureLifecycle.COMMITTED if is_committed else GestureLifecycle.DETECTING
    return PredictionResult(
        label=label,
        confidence=confidence,
        candidates=[Candidate(label=label, confidence=confidence)],
        lifecycle=lifecycle,
        is_stable=True,
        is_detecting=is_detecting,
        is_ambiguous=False,
        is_committed=is_committed,
        telemetry={"motion_energy": 0.02, "left_hand": True, "right_hand": True},
    )


def run_demo():
    print("\n" + "=" * 76)
    print("  AFONO CONTINUOUS RECOGNITION & DETERMINISTIC PHRASE GENERATION DEMO")
    print("=" * 76)
    print("  Scientific Scope:")
    print("  Continuous recognition of the trained 11-sign vocabulary with")
    print("  deterministic phrase assembly (discrete sign recognition in sequence).")
    print("=" * 76)

    generator = PhraseGenerator()
    recognizer = ContinuousRecognizer(phrase_generator=generator, idle_timeout_seconds=2.0)

    # -----------------------------------------------------------------------
    # Scenario A: Emergency Medical Consultation
    # -----------------------------------------------------------------------
    print("\n" + "-" * 76)
    print("  SCENARIO A: Sequence [Hello -> Help -> Doctor] -> FINALIZE")
    print("-" * 76)

    t = 100.0
    sequence_events = [
        # Frame 1-2: Detecting Hello
        ("Hello", 0.88, False, "Detecting 'Hello'..."),
        # Frame 3: Committed Hello
        ("Hello", 0.96, True,  "COMMITTED 'Hello'"),
        # Frame 4: Detecting Help
        ("Help", 0.82, False,  "Transition / Detecting 'Help'..."),
        # Frame 5: Committed Help
        ("Help", 0.94, True,   "COMMITTED 'Help'"),
        # Frame 6: Detecting Doctor
        ("Doctor", 0.85, False,"Transition / Detecting 'Doctor'..."),
        # Frame 7: Committed Doctor
        ("Doctor", 0.98, True, "COMMITTED 'Doctor'"),
    ]

    for label, conf, committed, desc in sequence_events:
        mock = make_mock_result(label, conf, is_committed=committed)
        result = recognizer.process(mock, timestamp=t)
        t += 0.5
        status_tag = "[COMMITTED]" if committed else "[DETECTING]"
        token_trail = " -> ".join(result.recognized_tokens) if result.recognized_tokens else "(none)"
        print(f"  {status_tag:<13} {label:<8} (Conf: {conf * 100:.1f}%) | Tokens: {token_trail}")

    print("\n  User pauses or presses SPACE -> Manual Finalization...")
    final_result = recognizer.finalize()

    print("\n  [FINAL UTTERANCE RESULT]")
    print(f"  Finalized Tokens  : {' -> '.join(final_result.finalized_utterance)}")
    print(f"  Token Count       : {len(final_result.finalized_utterance)}")
    print(f"  Token Timestamps  : {[f'{ts:.1f}s' for ts in final_result.token_timestamps]}")
    print(f"  Token Confidences : {[f'{c * 100:.1f}%' for c in final_result.token_confidences]}")
    print(f"  Generated Phrase  : \"{final_result.generated_phrase}\"")
    print(f"  Generation Method : {final_result.generation_method}")

    # -----------------------------------------------------------------------
    # Scenario B: Duplicate Suppression (Holding Sign)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 76)
    print("  SCENARIO B: Duplicate Suppression (Holding 'Help' across multiple frames)")
    print("-" * 76)

    recognizer.clear()
    t = 200.0

    # User holds 'Help'
    print("  Frame 1: 'Help' committed once...")
    mock1 = make_mock_result("Help", 0.95, is_committed=True)
    res1 = recognizer.process(mock1, timestamp=t)

    print("  Frames 2-5: Signer holds the 'Help' posture continuously...")
    for i in range(4):
        t += 0.2
        # Stabilizer or engine might emit frames while held; recognizer must deduplicate
        mock_hold = make_mock_result("Help", 0.96, is_committed=True)
        res_hold = recognizer.process(mock_hold, timestamp=t)

    print(f"  Accumulated Tokens: {res_hold.recognized_tokens}")
    print(f"  Token Count       : {res_hold.token_count} (Expected: 1, duplicate suppressed)")
    assert res_hold.token_count == 1, "Duplicate suppression failed!"

    # -----------------------------------------------------------------------
    # Scenario C: Unsupported Combination (Deterministic Fallback)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 76)
    print("  SCENARIO C: Unsupported Combination Fallback [Money -> Wait]")
    print("-" * 76)

    recognizer.clear()
    t = 300.0

    m1 = make_mock_result("Money", 0.91, is_committed=True)
    recognizer.process(m1, timestamp=t)
    t += 0.5
    m2 = make_mock_result("Wait", 0.89, is_committed=True)
    recognizer.process(m2, timestamp=t)

    fallback_res = recognizer.finalize()
    print(f"  Tokens            : {' -> '.join(fallback_res.finalized_utterance)}")
    print(f"  Generated Phrase  : \"{fallback_res.generated_phrase}\"")
    print(f"  Generation Method : {fallback_res.generation_method} (Zero hallucination)")

    # -----------------------------------------------------------------------
    # Summary of All History
    # -----------------------------------------------------------------------
    print("\n" + "-" * 76)
    print(f"  Utterance History ({len(recognizer.utterance_history)} utterances recorded):")
    for idx, utt in enumerate(recognizer.utterance_history, 1):
        phrase, method = generator.generate(utt)
        print(f"    {idx}. {' -> '.join(utt)} => \"{phrase}\"")

    print("=" * 76 + "\n")
    return True


if __name__ == "__main__":
    run_demo()
