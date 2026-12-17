"""
Rule-based gesture classification.

Input: one frame of :class:`HandFeatures` plus the palm motion vector.
Output: a :class:`Gesture` label + confidence in (0..1].

Classification order encodes priority: pinch composites first (they need
the pinch to be *active*), then finger-count gestures, then motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np

from core.landmark_features import HandFeatures


class Gesture(str, Enum):
    NONE = "NONE"
    FIST = "FIST"
    INDEX_POINT = "INDEX_POINT"
    OPEN_PALM = "OPEN_PALM"
    TWO_FINGERS = "TWO_FINGERS"
    THREE_FINGERS = "THREE_FINGERS"
    THUMB_PINKY = "THUMB_PINKY"
    PINCH = "PINCH"
    PINCH_MIDDLE = "PINCH_MIDDLE"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"


@dataclass
class GestureReading:
    gesture: Gesture = Gesture.NONE
    confidence: float = 0.0
    motion: Optional[np.ndarray] = None    # palm velocity (normalized units/s)
    description: str = ""


# Human-readable labels used by the HUD
LABELS = {
    Gesture.NONE: "No gesture",
    Gesture.FIST: "Closed fist",
    Gesture.INDEX_POINT: "Index finger",
    Gesture.OPEN_PALM: "Open palm",
    Gesture.TWO_FINGERS: "Two fingers",
    Gesture.THREE_FINGERS: "Three fingers",
    Gesture.THUMB_PINKY: "Thumb + pinky",
    Gesture.PINCH: "Pinch (thumb-index)",
    Gesture.PINCH_MIDDLE: "Pinch + middle",
    Gesture.MOVE_LEFT: "Palm move left",
    Gesture.MOVE_RIGHT: "Palm move right",
    Gesture.MOVE_UP: "Palm move up",
    Gesture.MOVE_DOWN: "Palm move down",
}


class GestureClassifier:
    """Deterministic geometric classifier (no ML inference after landmarks)."""

    def __init__(self, config) -> None:
        self.config = config

    # ------------------------------------------------------------------
    def _static_gesture(self, f: HandFeatures) -> Tuple[Gesture, float]:
        """Classify finger configuration. Returns (gesture, confidence)."""
        cfg = self.config.gesture
        t, i, m, r, p = f.finger_extended
        extended = f.extended_count
        score = f.score

        # --- pinch composites (checked first: they are the most specific)
        if f.pinch_active:
            if m and not (i and r and p):
                return Gesture.PINCH_MIDDLE, min(1.0, 0.55 + 0.45 * score)
            if not (m and r and p):  # pinch with other fingers mostly folded
                return Gesture.PINCH, min(1.0, 0.55 + 0.45 * score)

        # --- finger-count gestures
        if extended == 0:
            # FIST: everything folded. Pinch check above already covered
            # thumb touching index; here thumb may rest anywhere.
            return Gesture.FIST, min(1.0, 0.5 + 0.5 * score)

        if extended == 1:
            if i and not t:
                return Gesture.INDEX_POINT, min(1.0, 0.5 + 0.5 * score)
            if t and not p:
                # lone thumb is not mapped; report best fit to avoid flicker
                return Gesture.FIST, 0.45
            if p and not t:
                return Gesture.FIST, 0.45

        if extended == 2:
            if i and m and not (t and p):
                return Gesture.TWO_FINGERS, min(1.0, 0.5 + 0.5 * score)
            if t and p:
                return Gesture.THUMB_PINKY, min(1.0, 0.5 + 0.5 * score)

        if extended == 3:
            if i and m and r and not t:
                return Gesture.THREE_FINGERS, min(1.0, 0.5 + 0.5 * score)
            if t and i and m:
                return Gesture.THREE_FINGERS, min(1.0, 0.45 + 0.45 * score)

        if extended >= 4:
            return Gesture.OPEN_PALM, min(1.0, 0.5 + 0.5 * score)

        return Gesture.NONE, 0.0

    # ------------------------------------------------------------------
    def classify(
        self,
        features: HandFeatures,
        motion: Optional[np.ndarray] = None,
        hand_visible: bool = True,
    ) -> GestureReading:
        if not hand_visible or features is None:
            return GestureReading(Gesture.NONE, 0.0)

        static, conf = self._static_gesture(features)

        # Motion gestures only trigger with a flat-ish hand (open palm or
        # two fingers) so pointing/selection does not cause accidental moves.
        motion_gesture: Optional[Gesture] = None
        motion_conf = 0.0
        if motion is not None and static in (
            Gesture.OPEN_PALM, Gesture.TWO_FINGERS
        ):
            speed = float(np.linalg.norm(motion))
            threshold = self.config.scaled(self.config.gesture.move_activation_ratio) * features.hand_scale
            if speed > threshold and speed > 1e-6:
                direction = motion / speed
                moved = False
                if abs(direction[0]) >= abs(direction[1]) * self.config.gesture.move_axis_dominance:
                    motion_gesture = Gesture.MOVE_LEFT if direction[0] < 0 else Gesture.MOVE_RIGHT
                    moved = True
                elif abs(direction[1]) >= abs(direction[0]) * self.config.gesture.move_axis_dominance:
                    motion_gesture = Gesture.MOVE_UP if direction[1] < 0 else Gesture.MOVE_DOWN
                    moved = True
                if moved:
                    motion_conf = min(1.0, 0.6 + 0.4 * min(1.0, speed / max(1e-6, threshold * 2)))

        if motion_gesture is not None and motion_conf >= conf * 0.9:
            return GestureReading(motion_gesture, motion_conf, motion, LABELS[motion_gesture])

        return GestureReading(static, conf, motion, LABELS[static])
