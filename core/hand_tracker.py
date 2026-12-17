"""
MediaPipe hand landmarker wrapper.

Uses MediaPipe's bundled ``mp.solutions.hands`` Hand Landmarker (the model
file ships inside the mediapipe wheel, so **no external model download is
required**). The import is lazy: demo mode and the unit tests run without
MediaPipe present, which also makes failures diagnosable.

If a future MediaPipe release drops the solutions API, run
``python scripts/check_system.py`` - it reports the exact incompatibility
instead of crashing inside the render loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class TrackedHand:
    """Raw detector output for one hand (pre-smoothing)."""

    landmarks: np.ndarray            # (21, 3) normalized x, y, z
    handedness: str                  # "Left" / "Right"
    score: float                     # detection confidence 0..1
    timestamp: float = field(default_factory=time.monotonic)


class HandTrackerError(RuntimeError):
    pass


class HandTracker:
    """Detects up to ``max_num_hands`` hands and returns 21 landmarks each."""

    def __init__(self, config) -> None:
        self.config = config
        self._mp = None
        self._hands = None
        self.available = False
        self.last_error: Optional[str] = None
        self._init_mediapipe()

    # ------------------------------------------------------------------
    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp  # lazy import
        except ImportError as exc:
            self.last_error = (
                "MediaPipe is not installed or incompatible with this Python "
                f"version ({exc}). Demo mode still works: python main.py --demo"
            )
            return
        try:
            self._mp = mp
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.config.tracking.max_num_hands,
                model_complexity=self.config.tracking.model_complexity,
                min_detection_confidence=self.config.tracking.detection_confidence,
                min_tracking_confidence=self.config.tracking.tracking_confidence,
            )
            self.available = True
        except Exception as exc:  # pragma: no cover - native lib failure
            self.last_error = f"MediaPipe Hand Landmarker failed to load: {exc}"

    # ------------------------------------------------------------------
    def process(self, frame_bgr: np.ndarray) -> List[TrackedHand]:
        """Run detection on one BGR frame. Returns [] when nothing is found.

        Never raises inside the loop: on internal failure it returns [] and
        records the error for the HUD.
        """
        if not self.available or self._hands is None:
            return []
        try:
            rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB view, no full copy
            result = self._hands.process(
                np.ascontiguousarray(rgb)
            )
        except Exception as exc:
            self.last_error = f"MediaPipe process() failed: {exc}"
            return []

        out: List[TrackedHand] = []
        if result.multi_hand_landmarks:
            now = time.monotonic()
            labels = {}
            if result.multi_handedness:
                for i, cls in enumerate(result.multi_handedness):
                    labels[i] = (cls.classification[0].label, float(cls.classification[0].score))
            for i, lm in enumerate(result.multi_hand_landmarks):
                pts = np.array(
                    [[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32
                )
                handed, score = labels.get(i, ("Right", 0.9))
                out.append(TrackedHand(landmarks=pts, handedness=handed, score=score, timestamp=now))
        return out

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:  # pragma: no cover
                pass
            self._hands = None
