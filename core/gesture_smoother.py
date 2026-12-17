"""
Temporal gesture stability layer.

Responsibilities:
  * landmark smoothing (delegates to landmark_features.smooth_landmarks)
  * palm motion estimation (finite difference over recent hand centers)
  * confirmation window: a raw gesture must appear >= confirm_min_hits
    times in the last confirm_window_frames to become "confirmed"
  * cooldown / debounce: discrete commands cannot retrigger inside
    gesture_cooldown_s
  * hand-lost handling: reports NONE after lost_hand_timeout_s, never the
    stale last gesture
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Optional

import numpy as np

from core.gesture_classifier import Gesture, GestureReading
from core.landmark_features import HandFeatures, smooth_landmarks

DISCRETE_GESTURES = {
    Gesture.FIST,
    Gesture.INDEX_POINT,
    Gesture.OPEN_PALM,
    Gesture.TWO_FINGERS,
    Gesture.THREE_FINGERS,
    Gesture.THUMB_PINKY,
    Gesture.PINCH,
    Gesture.PINCH_MIDDLE,
}


class GestureSmoother:
    """Converts a stream of raw classifier readings into stable commands."""

    def __init__(self, config, clock=time.monotonic) -> None:
        self.config = config
        self._clock = clock                    # injectable for deterministic tests
        self._prev_landmarks: Optional[np.ndarray] = None
        self._raw_history: deque = deque(maxlen=config.gesture.confirm_window_frames)
        self._confirmed: GestureReading = GestureReading()
        self._previous_confirmed: GestureReading = GestureReading()
        self._last_trigger: dict = {}         # Gesture -> monotonic time
        self._center_history: deque = deque(maxlen=12)   # (t, center)
        self._hand_seen_at: Optional[float] = None
        self._hand_lost = True

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._prev_landmarks = None
        self._raw_history.clear()
        self._center_history.clear()
        self._hand_seen_at = None
        self._hand_lost = True
        self._confirmed = GestureReading()
        self._previous_confirmed = GestureReading()
        self._last_trigger.clear()

    # ------------------------------------------------------------------
    def _motion_vector(self) -> Optional[np.ndarray]:
        """Palm velocity over the recent history (normalized units / second)."""
        if len(self._center_history) < 2:
            return None
        (t0, c0), (t1, c1) = self._center_history[0], self._center_history[-1]
        dt = t1 - t0
        if dt < 0.05:
            return None
        return (c1 - c0) / dt

    # ------------------------------------------------------------------
    def update(
        self,
        features: Optional[HandFeatures],
        classifier,
        hand_visible: bool,
    ) -> GestureReading:
        """Feed one frame. Returns the current stable reading."""
        now = self._clock()
        cfg = self.config

        if not hand_visible or features is None:
            self._raw_history.append(Gesture.NONE)
            self._center_history.clear()
            self._prev_landmarks = None
            if self._hand_seen_at is not None and (
                now - self._hand_seen_at > cfg.tracking.lost_hand_timeout_s
            ):
                self._hand_lost = True
                self._previous_confirmed = self._confirmed
                self._confirmed = GestureReading()
            return self._confirmed

        self._hand_seen_at = now
        self._hand_lost = False

        # 1) landmark smoothing
        smoothed = smooth_landmarks(
            self._prev_landmarks, features.landmarks, cfg.tracking.landmark_smooth_alpha,
            deadzone=cfg.tracking.landmark_deadzone,
        )
        self._prev_landmarks = smoothed
        features.landmarks = smoothed

        # 2) palm motion estimate
        self._center_history.append((now, features.hand_center.copy()))
        motion = self._motion_vector()

        # 3) raw classification
        reading = classifier.classify(features, motion, hand_visible=True)

        # 4) confirmation window
        self._raw_history.append(reading.gesture)
        counts = Counter(self._raw_history)
        best, hits = counts.most_common(1)[0]
        enough = (
            hits >= cfg.gesture.confirm_min_hits
            or (len(self._raw_history) < cfg.gesture.confirm_window_frames
                and hits == len(self._raw_history))
        )

        if enough and best != self._confirmed.gesture:
            if best == Gesture.NONE:
                self._previous_confirmed = self._confirmed
                self._confirmed = GestureReading()
            else:
                self._previous_confirmed = self._confirmed
                self._confirmed = GestureReading(best, reading.confidence, motion, reading.description)

        # keep motion vector fresh for continuous gestures
        if self._confirmed.gesture.name.startswith("MOVE_"):
            self._confirmed.motion = motion
        return self._confirmed

    # ------------------------------------------------------------------
    def ready_to_trigger(self, gesture: Gesture) -> bool:
        """Cooldown gate for discrete gestures."""
        if gesture not in DISCRETE_GESTURES:
            return True
        now = self._clock()
        last = self._last_trigger.get(gesture, -1e9)
        if now - last >= self.config.gesture.gesture_cooldown_s:
            self._last_trigger[gesture] = now
            return True
        return False

    # ------------------------------------------------------------------
    @property
    def confirmed(self) -> GestureReading:
        return self._confirmed

    @property
    def previous(self) -> GestureReading:
        return self._previous_confirmed

    @property
    def hand_lost(self) -> bool:
        return self._hand_lost
