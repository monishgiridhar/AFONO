"""
afono_core.stabilizer
---------------------
Realtime Recognition Stabilization, Confidence Thresholding, and Top-K Candidates.

Provides:
- Candidate: dataclass for candidate predictions with confidence percentages.
- PredictionResult: structured telemetry API with Top-1, Top-3, ambiguity status,
  temporal stability state, and single-fire commitment events.
- RealtimeStabilizer: pure state-machine engine managing the 5-stage gesture lifecycle:
  IDLE -> DETECTING -> STABLE -> COMMITTED -> COOLDOWN
  with duplicate suppression while a gesture is held.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .config import (
    GESTURES,
    NUM_CLASSES,
    CONFIDENCE_THRESHOLD,
    COMMIT_THRESHOLD,
    AMBIGUITY_MARGIN,
    MIN_DETECTING_THRESHOLD,
    STABILITY_WINDOW,
    GESTURE_COOLDOWN_SECONDS,
    MOTION_ENERGY_THRESHOLD,
    IDLE_TIMEOUT_SECONDS,
    GestureLifecycle,
)


@dataclass
class Candidate:
    """Represents a candidate prediction with class label and confidence."""
    label: str
    confidence: float

    @property
    def percentage(self) -> float:
        return self.confidence * 100.0

    def __repr__(self) -> str:
        return f"{self.label} ({self.percentage:.1f}%)"


@dataclass
class PredictionResult:
    """
    Standardized result contract returned by the AFONO real-time prediction API.
    """
    label: Optional[str]
    confidence: float
    candidates: List[Candidate]
    lifecycle: GestureLifecycle
    is_stable: bool
    is_detecting: bool
    is_ambiguous: bool
    is_committed: bool
    telemetry: Dict[str, Any] = field(default_factory=dict)

    @property
    def percentage(self) -> float:
        return self.confidence * 100.0

    def format_display(self) -> str:
        """
        Format prediction in the standardized human-readable HUD/demo format:

        Gesture: Money
        Confidence: 82.4%
        Status: STABLE

        Alternatives:
        1. Money — 82.4%
        2. Hello — 11.7%
        3. Help — 3.2%
        """
        if self.lifecycle == GestureLifecycle.IDLE or not self.label:
            return (
                "Gesture: IDLE\n"
                "Confidence: 0.0%\n"
                "Status: IDLE\n\n"
                "Alternatives:\n"
                "(None - Hand absence / idle motion)"
            )

        status_str = self.lifecycle.value
        if self.is_ambiguous and self.lifecycle in (GestureLifecycle.DETECTING, GestureLifecycle.STABLE):
            status_str += " [AMBIGUOUS]"

        lines = [
            f"Gesture: {self.label}",
            f"Confidence: {self.percentage:.1f}%",
            f"Status: {status_str}",
            "",
            "Alternatives:",
        ]

        if self.candidates:
            for idx, cand in enumerate(self.candidates, start=1):
                lines.append(f"{idx}. {cand.label} — {cand.percentage:.1f}%")
        else:
            lines.append("1. None")

        return "\n".join(lines)


class RealtimeStabilizer:
    """
    Deterministic state-machine that stabilizes real-time model outputs.

    Enforces:
    1. Hand presence & motion gating (suppresses idle hallucinations).
    2. Minimum detection threshold (avoids acting on noise).
    3. Temporal stability window (rejects instantaneous flicker).
    4. Ambiguity margin detection (exposes Top-3 when Top-1 vs Top-2 is close).
    5. Single-fire event commitment (prevents repeated tokens while holding a sign).
    6. Post-commit cooldown and idle reset.
    """

    def __init__(
        self,
        label_map: Optional[Dict[int, str]] = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        commit_threshold: float = COMMIT_THRESHOLD,
        ambiguity_margin: float = AMBIGUITY_MARGIN,
        min_detecting_threshold: float = MIN_DETECTING_THRESHOLD,
        stability_window: int = STABILITY_WINDOW,
        cooldown_seconds: float = GESTURE_COOLDOWN_SECONDS,
        motion_threshold: float = MOTION_ENERGY_THRESHOLD,
        idle_timeout_seconds: float = IDLE_TIMEOUT_SECONDS,
    ):
        self.label_map = label_map or {i: GESTURES[i] for i in range(NUM_CLASSES)}
        self.confidence_threshold = confidence_threshold
        self.commit_threshold = commit_threshold
        self.ambiguity_margin = ambiguity_margin
        self.min_detecting_threshold = min_detecting_threshold
        self.stability_window = max(2, stability_window)
        self.cooldown_seconds = cooldown_seconds
        self.motion_threshold = motion_threshold
        self.idle_timeout_seconds = idle_timeout_seconds

        # Internal state tracking
        self.recent_labels: deque[str] = deque(maxlen=self.stability_window)
        self.recent_confidences: deque[float] = deque(maxlen=self.stability_window)

        self.current_lifecycle: GestureLifecycle = GestureLifecycle.IDLE
        self.committed_gesture: Optional[str] = None
        self.last_commit_time: float = -100.0
        self.last_active_time: float = -100.0

        self.last_stable_gesture: Optional[str] = None
        self.last_stable_conf: float = 0.0

    def reset(self) -> None:
        """Completely reset the stabilizer state."""
        self.recent_labels.clear()
        self.recent_confidences.clear()
        self.current_lifecycle = GestureLifecycle.IDLE
        self.committed_gesture = None
        self.last_commit_time = -100.0
        self.last_active_time = -100.0
        self.last_stable_gesture = None
        self.last_stable_conf = 0.0

    def compute_motion_energy(self, sequence_258: np.ndarray) -> float:
        """
        Compute frame-to-frame motion energy across hand coordinates (features 132:258).
        """
        if len(sequence_258) < 3:
            return 0.0
        hand_features = sequence_258[:, 132:]  # 126 hand coordinates
        diffs = np.diff(hand_features, axis=0)
        return float(np.mean(np.abs(diffs)))

    def process_prediction(
        self,
        probs: Optional[np.ndarray],
        has_left_hand: bool,
        has_right_hand: bool,
        motion_energy: float,
        timestamp: Optional[float] = None,
    ) -> PredictionResult:
        """
        Process a single prediction frame through the stabilization state machine.

        Args:
            probs: 1D probability distribution of length NUM_CLASSES (or None if buffer filling).
            has_left_hand: Whether left hand landmarks were detected.
            has_right_hand: Whether right hand landmarks were detected.
            motion_energy: Normalized movement magnitude across hand keypoints.
            timestamp: Monotonic or real timestamp in seconds (defaults to time.time()).

        Returns:
            PredictionResult with lifecycle state and Top-3 candidate ranking.
        """
        now = time.time() if timestamp is None else timestamp
        any_hand = bool(has_left_hand or has_right_hand)
        active_motion = bool(motion_energy >= self.motion_threshold)

        telemetry = {
            "has_left_hand": has_left_hand,
            "has_right_hand": has_right_hand,
            "motion_energy": motion_energy,
            "timestamp": now,
        }

        # ----------------------------------------------------------------------
        # 1. GATING: Hand Absence or Inactive Motion
        # ----------------------------------------------------------------------
        if not any_hand or not active_motion or probs is None:
            # Check idle timeout to unlock committed gesture hold
            time_since_active = now - self.last_active_time
            if time_since_active >= self.idle_timeout_seconds:
                self.committed_gesture = None
                self.recent_labels.clear()
                self.recent_confidences.clear()
                self.current_lifecycle = GestureLifecycle.IDLE

            # Check if still in cooldown holding period
            time_since_commit = now - self.last_commit_time
            if time_since_commit < self.cooldown_seconds:
                lifecycle = GestureLifecycle.COOLDOWN
            else:
                lifecycle = GestureLifecycle.IDLE
                self.current_lifecycle = GestureLifecycle.IDLE

            return PredictionResult(
                label=None,
                confidence=0.0,
                candidates=[],
                lifecycle=lifecycle,
                is_stable=False,
                is_detecting=False,
                is_ambiguous=False,
                is_committed=False,
                telemetry=telemetry,
            )

        # Active hands and motion confirmed
        self.last_active_time = now

        # ----------------------------------------------------------------------
        # 2. TOP-3 CANDIDATE RANKING
        # ----------------------------------------------------------------------
        sorted_indices = np.argsort(probs)[::-1]
        top3_indices = sorted_indices[: min(3, len(sorted_indices))]

        candidates = [
            Candidate(
                label=self.label_map.get(int(idx), GESTURES[int(idx)]),
                confidence=float(probs[idx]),
            )
            for idx in top3_indices
        ]

        top1 = candidates[0]
        top2 = candidates[1] if len(candidates) > 1 else Candidate("None", 0.0)

        # Ambiguity calculation
        margin = top1.confidence - top2.confidence
        is_ambiguous = bool(margin < self.ambiguity_margin)
        telemetry["margin"] = margin

        # ----------------------------------------------------------------------
        # 3. MINIMUM DETECTION THRESHOLD
        # ----------------------------------------------------------------------
        if top1.confidence < self.min_detecting_threshold:
            self.recent_labels.clear()
            self.recent_confidences.clear()
            self.current_lifecycle = GestureLifecycle.IDLE
            return PredictionResult(
                label=top1.label,
                confidence=top1.confidence,
                candidates=candidates,
                lifecycle=GestureLifecycle.IDLE,
                is_stable=False,
                is_detecting=False,
                is_ambiguous=is_ambiguous,
                is_committed=False,
                telemetry=telemetry,
            )

        # We are detecting a meaningful candidate gesture
        is_detecting = True
        self.recent_labels.append(top1.label)
        self.recent_confidences.append(top1.confidence)

        # ----------------------------------------------------------------------
        # 4. TEMPORAL STABILITY DETECTION
        # ----------------------------------------------------------------------
        # Requires full stability window and all window frames agreeing on same label
        is_temporally_consistent = (
            len(self.recent_labels) == self.stability_window
            and self.recent_labels.count(top1.label) == self.stability_window
        )
        is_confident = bool(top1.confidence >= self.confidence_threshold)
        is_stable = bool(is_temporally_consistent and is_confident)

        # ----------------------------------------------------------------------
        # 5. GESTURE LIFECYCLE & DUPLICATE SUPPRESSION
        # ----------------------------------------------------------------------
        is_committed = False

        if not is_stable:
            # Stabilizing, accumulating frames or ambiguous
            self.current_lifecycle = GestureLifecycle.DETECTING
            return PredictionResult(
                label=top1.label,
                confidence=top1.confidence,
                candidates=candidates,
                lifecycle=GestureLifecycle.DETECTING,
                is_stable=False,
                is_detecting=True,
                is_ambiguous=is_ambiguous,
                is_committed=False,
                telemetry=telemetry,
            )

        # State is STABLE. Check commitment eligibility and duplicate suppression.
        self.last_stable_gesture = top1.label
        self.last_stable_conf = top1.confidence

        time_since_commit = now - self.last_commit_time

        # Condition A: User is STILL holding the exact sign that was already committed
        if self.committed_gesture == top1.label:
            # Prevent duplicate emission while held
            self.current_lifecycle = (
                GestureLifecycle.COOLDOWN
                if time_since_commit < self.cooldown_seconds
                else GestureLifecycle.STABLE
            )
            return PredictionResult(
                label=top1.label,
                confidence=top1.confidence,
                candidates=candidates,
                lifecycle=self.current_lifecycle,
                is_stable=True,
                is_detecting=True,
                is_ambiguous=is_ambiguous,
                is_committed=False,  # Suppressed!
                telemetry=telemetry,
            )

        # Condition B: In cooldown period from a previous different gesture
        if time_since_commit < self.cooldown_seconds and self.committed_gesture is not None:
            self.current_lifecycle = GestureLifecycle.COOLDOWN
            return PredictionResult(
                label=top1.label,
                confidence=top1.confidence,
                candidates=candidates,
                lifecycle=GestureLifecycle.COOLDOWN,
                is_stable=True,
                is_detecting=True,
                is_ambiguous=is_ambiguous,
                is_committed=False,
                telemetry=telemetry,
            )

        # Condition C: Eligible for new commitment
        # Must exceed COMMIT_THRESHOLD and not be critically ambiguous
        if top1.confidence >= self.commit_threshold and not is_ambiguous:
            self.current_lifecycle = GestureLifecycle.COMMITTED
            self.committed_gesture = top1.label
            self.last_commit_time = now
            is_committed = True
        else:
            self.current_lifecycle = GestureLifecycle.STABLE

        return PredictionResult(
            label=top1.label,
            confidence=top1.confidence,
            candidates=candidates,
            lifecycle=self.current_lifecycle,
            is_stable=True,
            is_detecting=True,
            is_ambiguous=is_ambiguous,
            is_committed=is_committed,
            telemetry=telemetry,
        )
