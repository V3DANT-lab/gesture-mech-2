"""
Procedural hand landmark generator.

Builds physically-plausible 21-landmark hands (MediaPipe layout) for:
  * demo mode (``python main.py --demo``) - no webcam needed
  * the automated unit tests

The SAME gesture-processing pipeline runs on these landmarks as on real
camera input: feature extraction -> classification -> smoothing -> control.
Nothing here bypasses the application architecture.

Coordinates are normalized image space: x right, y DOWN, wrist origin.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from core.gesture_classifier import Gesture

# Landmark indices (mirrored from landmark_features for convenience)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")

# Finger-chain layout in units of hand scale s (wrist -> middle MCP).
# Base directions point "up" (-y) with a natural spread.
_FINGER_BASES = {
    "index": ((-0.45, -1.00), (-0.06, -0.998)),
    "middle": ((0.00, -1.05), (0.0, -1.0)),
    "ring": ((0.42, -1.00), (0.07, -0.998)),
    "pinky": ((0.72, -0.85), (0.14, -0.99)),
}
_THUMB_BASE = ((-0.75, -0.30), (-0.83, -0.55))  # cmc, extended direction
_SEG = 0.52   # finger segment length / hand scale
_CURL_STEP = 75.0  # degrees rotated per joint at full curl


def _rot(v: Tuple[float, float], deg: float) -> Tuple[float, float]:
    """Rotate a 2D vector (y-down screen space)."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def _chain(base: Tuple[float, float], direction: Tuple[float, float],
           curl_deg: float, invert: bool) -> np.ndarray:
    """MCP-relative positions of (pip, dip, tip) for a curling finger."""
    d = direction
    p = np.zeros(2, dtype=np.float32)
    pts = []
    step = _CURL_STEP * curl_deg * (-1.0 if invert else 1.0)
    for _ in range(3):
        d = _rot(d, step)
        p = p + np.array(d, dtype=np.float32) * _SEG
        pts.append(p.copy())
    return np.stack([np.array(base, dtype=np.float32) + q for q in pts])


def make_hand(
    fingers: Dict[str, bool],
    pinch: bool = False,
    center: Tuple[float, float] = (0.5, 0.5),
    scale: float = 0.20,
    roll_deg: float = 0.0,
    mirror: bool = False,
) -> np.ndarray:
    """Create a (21, 3) landmark array for the requested finger states.

    fingers: which of thumb/index/middle/ring/pinky are fully extended.
    pinch: force thumb tip and index tip together (pinch gestures).
    """
    s = float(scale)
    lm = np.zeros((21, 3), dtype=np.float32)

    flip = -1.0 if mirror else 1.0

    wrist = np.array([0.0, 0.0], dtype=np.float32)
    lm[WRIST] = (*wrist, 0.0)

    # palm joints
    palm = {
        INDEX_MCP: (-0.45, -1.00),
        MIDDLE_MCP: (0.00, -1.05),
        RING_MCP: (0.42, -1.00),
        PINKY_MCP: (0.72, -0.85),
        THUMB_CMC: (-0.75, -0.30),
    }
    for idx, (x, y) in palm.items():
        lm[idx] = (x * s * flip, y * s, 0.0)

    # --- thumb
    thumb_ext = fingers.get("thumb", False)
    thumb_mcp = np.array([_THUMB_BASE[0][0] * s * flip, _THUMB_BASE[0][1] * s], dtype=np.float32)
    lm[THUMB_MCP] = (*thumb_mcp, 0.0)
    d = (_THUMB_BASE[1][0] * flip, _THUMB_BASE[1][1])
    if pinch:
        # thumb reaches toward the pinch point (partially extended)
        pinch_pt = np.array([-0.55 * s * flip, -1.75 * s], dtype=np.float32)
        lm[THUMB_IP] = (*((thumb_mcp + pinch_pt) / 2 + np.array([0.0, -0.08 * s])), 0.0)
        lm[THUMB_TIP] = (*pinch_pt, 0.0)
    elif thumb_ext:
        p = thumb_mcp.copy()
        for _ in range(2):
            p = p + np.array([d[0] * s * _SEG, d[1] * s * _SEG], dtype=np.float32)
        lm[THUMB_IP] = (*((thumb_mcp + (p - thumb_mcp) / 2)), 0.0)
        lm[THUMB_TIP] = (*p, 0.0)
    else:
        pts = _chain(thumb_mcp / s, d, 1.0, invert=True)
        for i, idx in enumerate((THUMB_IP, THUMB_TIP)):
            lm[idx] = (pts[i][0] * s, pts[i][1] * s, 0.0)

    # --- four fingers
    for name, tip_idx in (("index", INDEX_TIP), ("middle", MIDDLE_TIP),
                          ("ring", RING_TIP), ("pinky", PINKY_TIP)):
        base_idx = {"index": INDEX_MCP, "middle": MIDDLE_MCP,
                    "ring": RING_MCP, "pinky": PINKY_MCP}[name]
        mcp = np.array([palm[base_idx][0] * s * flip, palm[base_idx][1] * s], dtype=np.float32)
        base_dir = (_FINGER_BASES[name][1][0] * flip, _FINGER_BASES[name][1][1])

        if pinch and name == "index":
            pinch_pt = np.array([-0.55 * s * flip, -1.75 * s], dtype=np.float32)
            lm[base_idx + 1] = (*((mcp + pinch_pt) / 2 + np.array([-0.03 * s, -0.05 * s])), 0.0)
            lm[base_idx + 2] = (*((mcp + pinch_pt) / 2 + np.array([-0.03 * s, -0.02 * s])), 0.0)
            lm[tip_idx] = (*pinch_pt, 0.0)
            continue

        if fingers.get(name, False):
            chain = _chain(mcp / s, base_dir, 0.0, invert=False)
        else:
            chain = _chain(mcp / s, base_dir, 1.0, invert=False)
        for i in range(3):
            lm[base_idx + 1 + i] = (chain[i][0] * s, chain[i][1] * s, 0.0)

    # --- pinch: also pull thumb tip to the index tip exactly
    if pinch:
        lm[THUMB_TIP] = lm[INDEX_TIP]

    # --- roll around the wrist
    if roll_deg:
        a = np.radians(roll_deg)
        c, sn = np.cos(a), np.sin(a)
        xy = lm[:, :2].copy()
        lm[:, 0] = xy[:, 0] * c - xy[:, 1] * sn
        lm[:, 1] = xy[:, 0] * sn + xy[:, 1] * c

    # --- translate to center
    lm[:, 0] += center[0]
    lm[:, 1] += center[1]
    return lm


# --------------------------------------------------------------------------
# Gesture -> pose table used by demo mode and tests.
# --------------------------------------------------------------------------
def gesture_pose(gesture: Gesture, t: float = 0.0) -> Tuple[np.ndarray, float]:
    """Return (landmarks, score) simulating a gesture at time t (seconds).

    ``t`` drives small natural jitter and the motion gestures, which move
    the palm center along their direction exactly like a real hand would.
    """
    full = {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}

    if gesture == Gesture.OPEN_PALM:
        full = {k: True for k in full}
    elif gesture == Gesture.FIST:
        pass
    elif gesture == Gesture.INDEX_POINT:
        full["index"] = True
    elif gesture == Gesture.TWO_FINGERS:
        full["index"] = full["middle"] = True
    elif gesture == Gesture.THREE_FINGERS:
        full["index"] = full["middle"] = full["ring"] = True
    elif gesture == Gesture.THUMB_PINKY:
        full["thumb"] = full["pinky"] = True
    elif gesture in (Gesture.PINCH, Gesture.PINCH_MIDDLE):
        if gesture == Gesture.PINCH_MIDDLE:
            full["middle"] = True
        lm = make_hand(full, pinch=True)
        return lm + _jitter(t), 0.93
    elif gesture.name.startswith("MOVE_"):
        # movement gestures are performed with a flat open palm
        full = {k: True for k in full}

    center = [0.5, 0.5]
    # MOVE gestures sweep the palm at ~0.5 units/s (well above the
    # move_activation_ratio threshold scaled by hand_scale=0.2).
    if gesture == Gesture.MOVE_LEFT:
        center[0] -= 0.6 * (t % 1.2) / 1.2 + 0.02
    elif gesture == Gesture.MOVE_RIGHT:
        center[0] += 0.6 * (t % 1.2) / 1.2 + 0.02
    elif gesture == Gesture.MOVE_UP:
        center[1] -= 0.6 * (t % 1.2) / 1.2 + 0.02
    elif gesture == Gesture.MOVE_DOWN:
        center[1] += 0.6 * (t % 1.2) / 1.2 + 0.02

    lm = make_hand(full, center=tuple(center), roll_deg=2.0 * np.sin(t * 2.0))
    return lm + _jitter(t), 0.95


def _jitter(t: float, amp: float = 0.0015) -> np.ndarray:
    """Tiny deterministic wobble so the demo hand looks alive."""
    phase = t * 7.0
    return np.array(
        [[np.sin(phase + i * 0.7) * amp, np.cos(phase * 0.8 + i * 0.9) * amp, 0.0]
         for i in range(21)],
        dtype=np.float32,
    )


class SyntheticGestureSequencer:
    """Scripted gesture sequence driver for demo mode.

    Produces (landmarks, handedness, score, timestamp) frames from the same
    interface the camera+tracker path produces, so downstream code cannot
    tell the difference.
    """

    DEFAULT_SCRIPT = [
        (Gesture.OPEN_PALM, 3.0),     # idle
        (Gesture.FIST, 3.0),          # push-ups
        (Gesture.OPEN_PALM, 2.0),
        (Gesture.INDEX_POINT, 3.0),   # running
        (Gesture.TWO_FINGERS, 3.0),   # scanning
        (Gesture.THREE_FINGERS, 3.0), # deploying
        (Gesture.PINCH, 2.2),         # select/confirm
        (Gesture.PINCH_MIDDLE, 3.0),  # compiling
        (Gesture.THUMB_PINKY, 4.0),   # autonomous
        (Gesture.MOVE_LEFT, 2.0),
        (Gesture.MOVE_RIGHT, 2.0),
        (Gesture.MOVE_UP, 2.0),
        (Gesture.MOVE_DOWN, 2.0),
        (Gesture.OPEN_PALM, 2.0),
    ]

    def __init__(self, script=None, hand_scale: float = 0.20) -> None:
        self.script = list(script or self.DEFAULT_SCRIPT)
        self.hand_scale = hand_scale
        self._index = 0
        self._t_in_step = 0.0
        self.t = 0.0

    # ------------------------------------------------------------------
    def update(self, dt: float):
        """Advance the script. Returns (landmarks, handedness, score) or
        (None, ...) when simulating a brief 'hand lost' gap."""
        self.t += dt
        self._t_in_step += dt
        gesture, duration = self.script[self._index]
        if self._t_in_step >= duration:
            self._t_in_step = 0.0
            self._index = (self._index + 1) % len(self.script)
            gesture, duration = self.script[self._index]

        # simulate a brief hand disappearance at each script transition
        if self._t_in_step < 0.25 and self._index > 0:
            return None, "Right", 0.0

        lm, score = gesture_pose(gesture, self.t)
        return lm, "Right", score
