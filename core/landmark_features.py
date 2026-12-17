"""
Geometric feature extraction from 21 hand landmarks.

Landmark index map (MediaPipe standard):

    0  wrist
    1-4   thumb  (CMC, MCP, IP, TIP)
    5-8   index  (MCP, PIP, DIP, TIP)
    9-12  middle
    13-16 ring
    17-20 pinky

All distances are normalised by ``hand_scale`` (distance wrist -> middle
MCP) so thresholds behave the same at every hand-to-camera distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

# Landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_PIPS = (THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)
FINGER_MCPS = (THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
PALM_CORNER_INDICES = (INDEX_MCP, RING_MCP)  # used for curl-target computation

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class HandFeatures:
    """Per-frame geometric description of one detected hand."""

    landmarks: np.ndarray            # (21, 3) smoothed, normalized coords
    handedness: str
    score: float
    finger_extended: List[bool]      # [thumb, index, middle, ring, pinky]
    extended_count: int
    pinch_distance: float            # thumb-index tip distance / hand scale
    pinch_active: bool
    hand_center: np.ndarray          # (x, y) palm centroid, normalized
    hand_scale: float                # wrist -> middle MCP distance
    palm_angle_deg: float            # roll of wrist->middle-MCP vector (deg, 0 = up)
    palm_facing: float               # z-spread sign: >0 palm toward camera-ish
    tracking_confidence: float


class LandmarkFeatureExtractor:
    """Turns a raw landmark array into an :class:`HandFeatures` record."""

    def __init__(self, config) -> None:
        self.config = config

    # ------------------------------------------------------------------
    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a[:2] - b[:2]))

    # ------------------------------------------------------------------
    def finger_states(self, lm: np.ndarray, hand_scale: float) -> List[bool]:
        cfg = self.config.gesture
        extended: List[bool] = []

        # Thumb: compare tip-vs-IP distance to the pinky MCP (classic test).
        thumb_margin = cfg.thumb_extension_margin
        extended.append(
            self._dist(lm[THUMB_TIP], lm[PINKY_MCP])
            > self._dist(lm[THUMB_IP], lm[PINKY_MCP]) * thumb_margin
        )

        # Index..pinky: tip farther from the wrist than the PIP joint, with
        # margin so half-curled fingers do not flicker.
        margin = cfg.extension_margin
        for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
            extended.append(
                self._dist(lm[WRIST], lm[tip]) > self._dist(lm[WRIST], lm[pip]) * margin
            )
        return extended

    # ------------------------------------------------------------------
    def extract(
        self,
        landmarks: np.ndarray,
        handedness: str = "Right",
        score: float = 1.0,
    ) -> HandFeatures:
        cfg = self.config.gesture
        lm = np.asarray(landmarks, dtype=np.float32)

        hand_scale = max(1e-5, self._dist(lm[WRIST], lm[MIDDLE_MCP]))

        finger_extended = self.finger_states(lm, hand_scale)

        pinch = self._dist(lm[THUMB_TIP], lm[INDEX_TIP]) / hand_scale
        pinch_active = pinch < cfg.pinch_ratio_threshold

        # Palm centroid: wrist plus the four finger MCP joints.
        palm_idx = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
        hand_center = lm[palm_idx, :2].mean(axis=0)

        up = lm[MIDDLE_MCP, :2] - lm[WRIST, :2]
        palm_angle_deg = float(np.degrees(np.arctan2(up[0], -up[1])))  # 0 = pointing up

        # Rough palm-facing proxy: tips are usually more negative z than
        # MCPs when the palm faces the camera.
        palm_facing = float(
            (lm[[INDEX_MCP, MIDDLE_MCP, RING_MCP], 2].mean()
             - lm[[INDEX_TIP, MIDDLE_TIP, RING_TIP], 2].mean())
        )

        return HandFeatures(
            landmarks=lm,
            handedness=handedness,
            score=float(score),
            finger_extended=finger_extended,
            extended_count=int(sum(finger_extended)),
            pinch_distance=float(pinch),
            pinch_active=bool(pinch_active),
            hand_center=hand_center,
            hand_scale=float(hand_scale),
            palm_angle_deg=palm_angle_deg,
            palm_facing=palm_facing,
            tracking_confidence=float(score),
        )


def smooth_landmarks(
    previous: Optional[np.ndarray], current: np.ndarray, alpha: float,
    deadzone: float = 0.0,
) -> np.ndarray:
    """Exponential smoothing over landmark positions.

    ``alpha`` in (0..1]; 1 means no smoothing. Clamp-jumps larger than 0.15
    of the frame are passed through unscaled so a genuinely moved hand does
    not lag. ``deadzone`` (normalized units) freezes landmarks whose motion
    is smaller than the sensor noise floor.
    """
    if previous is None or previous.shape != current.shape:
        return current.copy()
    delta = np.abs(current - previous)
    jump = delta[:, :2].max()
    if jump > 0.15:
        return current.copy()
    smoothed = previous + alpha * (current - previous)
    if deadzone > 0:
        still = delta[:, :2].max(axis=1) < deadzone
        smoothed[still] = previous[still]
    return smoothed
