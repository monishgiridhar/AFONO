"""
afono_core.continuous_recognizer
---------------------------------
Continuous ISL Sign Recognition — Token Accumulation & Utterance Management.

SCIENTIFIC SCOPE NOTE
---------------------
This module implements continuous recognition of the 11 trained AFONO
vocabulary signs and deterministic phrase generation. It is NOT
full continuous sentence-level ISL translation. The system recognizes
individual committed signs from the RealtimeStabilizer and assembles
them into token sequences using rule-based phrase templates.

Responsibilities:
- Accept PredictionResult events from RealtimeStabilizer.
- Consume only `is_committed == True` results as recognized sign tokens.
- Prevent duplicate token insertion while a gesture is being held
  (duplicate suppression is enforced by RealtimeStabilizer and reinforced here).
- Preserve token confidence and timestamps.
- Support configurable idle timeout to auto-finalize an utterance.
- Support manual finalization (SPACE / API call) and clear/reset.
- Maintain finalized utterance history.
- Generate natural phrases via PhraseGenerator.
- Return structured ContinuousRecognitionResult.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from .stabilizer import PredictionResult
from .phrase_generator import PhraseGenerator


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TokenEntry:
    """A single recognized sign token with its commit timestamp and confidence."""
    token: str
    timestamp: float
    confidence: float

    def __repr__(self) -> str:
        return f"{self.token}@{self.timestamp:.2f}s({self.confidence * 100:.1f}%)"


@dataclass
class ContinuousRecognitionResult:
    """
    Structured result returned by ContinuousRecognizer.

    Fields
    ------
    recognized_tokens   : List of tokens in the active utterance (or finalized if just finalized).
    token_timestamps    : Parallel timestamps for each token in seconds.
    token_confidences   : Parallel confidence scores for each token (0.0 to 1.0).
    current_utterance   : Arrow-joined string of current tokens.
    finalized_utterance : The most recently finalized utterance tokens.
    generated_phrase    : Natural language phrase from current tokens (or last finalized).
    generation_method   : "template" | "fallback" | "empty".
    token_count         : Number of tokens currently in active buffer.
    just_committed      : True if a new token was appended on this frame.
    just_finalized      : True if an utterance was finalized on this frame.
    utterance_history   : List of all previously finalized token lists.
    """
    recognized_tokens: List[str]
    token_timestamps: List[float]
    token_confidences: List[float]
    current_utterance: str
    finalized_utterance: List[str]
    generated_phrase: str
    generation_method: str      # "template" | "fallback" | "empty"
    token_count: int
    just_committed: bool
    just_finalized: bool
    utterance_history: List[List[str]]

    def display_summary(self) -> str:
        """Return a compact human-readable summary for HUD or terminal display."""
        active_list = self.recognized_tokens or self.finalized_utterance
        token_str = " → ".join(active_list) if active_list else "(none)"
        phrase_str = f'"{self.generated_phrase}"' if self.generated_phrase else "(none)"
        lines = [
            f"Recognized : {token_str}",
            f"Phrase     : {phrase_str} [{self.generation_method}]",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ContinuousRecognizer Engine
# ---------------------------------------------------------------------------

class ContinuousRecognizer:
    """
    Stateful token stream accumulator that converts discrete committed signs
    into multi-sign utterances and deterministic phrases.

    Enforces:
    1. Committed-only filtering (ignores DETECTING / STABLE until COMMITTED).
    2. Holding duplicate suppression (duplicate tokens rejected while held).
    3. Token confidence and timestamp preservation.
    4. Configurable idle timeout auto-finalization.
    5. Manual finalization (SPACE key) and clear/reset controls.
    6. Utterance history retention.
    """

    def __init__(
        self,
        phrase_generator: Optional[PhraseGenerator] = None,
        idle_timeout_seconds: Optional[float] = 3.0,
        max_tokens_per_utterance: int = 10,
    ):
        self.phrase_generator = phrase_generator if phrase_generator is not None else PhraseGenerator()
        self.idle_timeout_seconds = idle_timeout_seconds
        self.max_tokens_per_utterance = max_tokens_per_utterance

        # ── Current utterance state ──────────────────────────────────
        self._tokens: List[TokenEntry] = []          # tokens in current utterance
        self._last_commit_time: float = -1.0         # wall-clock of last committed token
        self._last_token: Optional[str] = None       # most recently committed label

        # ── Finalized state ──────────────────────────────────────────
        self._finalized_tokens: List[str] = []
        self._finalized_timestamps: List[float] = []
        self._finalized_confidences: List[float] = []
        self._finalized_phrase: str = ""
        self._finalized_method: str = "empty"
        self._utterance_history: List[List[str]] = []

    # ------------------------------------------------------------------
    # Public Processing API
    # ------------------------------------------------------------------

    def process(
        self,
        prediction_result: PredictionResult,
        timestamp: Optional[float] = None,
    ) -> ContinuousRecognitionResult:
        """
        Process a single PredictionResult frame from RealtimeStabilizer.

        Args:
            prediction_result: PredictionResult with is_committed, label, confidence.
            timestamp: Optional monotonic timestamp (defaults to time.time()).

        Returns:
            ContinuousRecognitionResult with live tokens and phrase.
        """
        now = time.time() if timestamp is None else timestamp
        just_committed = False
        just_finalized = False

        # ── 1. Accept only committed predictions ─────────────────────
        if prediction_result.is_committed and prediction_result.label is not None:
            label = prediction_result.label
            conf = float(prediction_result.confidence)

            # Extra utterance-level dedup guard: do not re-append the same token
            # consecutively if still being held.
            if label != self._last_token:
                self._tokens.append(TokenEntry(token=label, timestamp=now, confidence=conf))
                self._last_token = label
                self._last_commit_time = now
                just_committed = True

        # If a non-committed or idle frame occurs, unlock the consecutive token guard
        # if hands dropped or went idle, allowing the same sign to be signed again.
        if not prediction_result.is_detecting and not prediction_result.is_committed:
            # Signer returned to rest / idle; next identical sign can be committed
            self._last_token = None

        # ── 2. Idle timeout auto-finalization ────────────────────────
        if (
            self.idle_timeout_seconds is not None
            and self.idle_timeout_seconds > 0
            and self._tokens
            and self._last_commit_time > 0
            and (now - self._last_commit_time) >= self.idle_timeout_seconds
        ):
            just_finalized = self._finalize()

        # ── 3. Max-tokens auto-finalization ──────────────────────────
        if len(self._tokens) >= self.max_tokens_per_utterance:
            just_finalized = self._finalize()

        return self._build_result(just_committed=just_committed, just_finalized=just_finalized)

    def finalize(self) -> ContinuousRecognitionResult:
        """
        Manually finalize the current utterance (SPACE key / user action).
        Translates accumulated tokens to phrase, adds to history, resets buffer.
        """
        just_finalized = self._finalize()
        return self._build_result(just_committed=False, just_finalized=just_finalized)

    def clear(self) -> ContinuousRecognitionResult:
        """
        Clear the current active utterance buffer without finalizing.
        History and previous finalized phrase are preserved.
        """
        self._tokens.clear()
        self._last_token = None
        self._last_commit_time = -1.0
        return self._build_result(just_committed=False, just_finalized=False)

    def reset_all(self) -> None:
        """Full reset: clears current utterance and wipes all history."""
        self._tokens.clear()
        self._last_token = None
        self._last_commit_time = -1.0
        self._finalized_tokens = []
        self._finalized_timestamps = []
        self._finalized_confidences = []
        self._finalized_phrase = ""
        self._finalized_method = "empty"
        self._utterance_history.clear()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_tokens(self) -> List[str]:
        """List of string tokens in the active utterance."""
        return [e.token for e in self._tokens]

    @property
    def recognized_tokens(self) -> List[str]:
        """List of string tokens in the active (or last finalized) utterance."""
        return self.current_tokens or list(self._finalized_tokens)

    @property
    def generated_phrase(self) -> str:
        """Current generated phrase for active (or last finalized) tokens."""
        return self._build_result(False, False).generated_phrase

    @property
    def current_token_timestamps(self) -> List[float]:
        """Timestamps for each token in the active utterance."""
        return [e.timestamp for e in self._tokens]

    @property
    def current_token_confidences(self) -> List[float]:
        """Confidences for each token in the active utterance."""
        return [e.confidence for e in self._tokens]

    @property
    def last_finalized_tokens(self) -> List[str]:
        """List of tokens in the last finalized utterance."""
        return list(self._finalized_tokens)

    @property
    def last_finalized_phrase(self) -> str:
        """The most recently finalized natural language phrase."""
        return self._finalized_phrase

    @property
    def utterance_history(self) -> List[List[str]]:
        """All previously finalized utterances (oldest first)."""
        return list(self._utterance_history)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _finalize(self) -> bool:
        """Internal finalization logic."""
        if not self._tokens:
            return False

        token_list = [e.token for e in self._tokens]
        ts_list = [e.timestamp for e in self._tokens]
        conf_list = [e.confidence for e in self._tokens]
        phrase, method = self.phrase_generator.generate(token_list)

        self._finalized_tokens = list(token_list)
        self._finalized_timestamps = list(ts_list)
        self._finalized_confidences = list(conf_list)
        self._finalized_phrase = phrase
        self._finalized_method = method
        self._utterance_history.append(list(token_list))

        self._tokens.clear()
        self._last_token = None
        self._last_commit_time = -1.0
        return True

    def _build_result(
        self, just_committed: bool, just_finalized: bool
    ) -> ContinuousRecognitionResult:
        tokens = self.current_tokens
        timestamps = self.current_token_timestamps
        confidences = self.current_token_confidences

        # If active buffer has tokens, use active buffer's data & generate live phrase
        if tokens:
            live_phrase, live_method = self.phrase_generator.generate(tokens)
            active_tokens = list(tokens)
            active_ts = list(timestamps)
            active_conf = list(confidences)
            cur_utt = " → ".join(tokens)
        elif self._finalized_tokens:
            # Buffer empty, but we have a finalized utterance
            live_phrase = self._finalized_phrase
            live_method = self._finalized_method
            active_tokens = list(self._finalized_tokens)
            active_ts = list(self._finalized_timestamps)
            active_conf = list(self._finalized_confidences)
            cur_utt = " → ".join(self._finalized_tokens)
        else:
            live_phrase, live_method = "", "empty"
            active_tokens, active_ts, active_conf = [], [], []
            cur_utt = ""

        return ContinuousRecognitionResult(
            recognized_tokens=active_tokens,
            token_timestamps=active_ts,
            token_confidences=active_conf,
            current_utterance=cur_utt,
            finalized_utterance=list(self._finalized_tokens),
            generated_phrase=live_phrase,
            generation_method=live_method,
            token_count=len(tokens),
            just_committed=just_committed,
            just_finalized=just_finalized,
            utterance_history=list(self._utterance_history),
        )
