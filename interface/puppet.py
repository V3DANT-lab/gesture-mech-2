"""
Marionette-style "control strings" overlay.

Draws the tracked hand directly on the robot arena (which shows the live
camera feed):

  * red/yellow landmark skeleton - red for the palm/wrist core, yellow for
    the fingertips
  * glowing control strings tying the palm and each fingertip to the robot
    joints they drive, like a puppet

Everything is rendered onto a small SRCALPHA layer covering only the arena
rect, so per-pixel alpha (tracking-confidence fade) stays cheap.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import pygame

from core.landmark_features import CONNECTIONS, FINGER_TIPS

RED = (255, 72, 72)
RED_DEEP = (196, 38, 38)
ORANGE = (255, 158, 60)
YELLOW = (255, 216, 64)
STRING_COL = (126, 228, 255)
STRING_DIM = (64, 140, 180)

PALM_INDICES = (0, 1, 2, 5, 9, 13, 17)          # wrist + thumb CMC/MCP + finger MCPs
MID_INDICES = tuple(i for i in range(21)
                    if i not in PALM_INDICES and i not in FINGER_TIPS)

# fingertip landmark -> robot joint its control string attaches to
TIP_JOINTS = (
    (4, "hand_R"),    # thumb
    (8, "head"),      # index
    (12, "chest"),    # middle
    (16, "hand_L"),   # ring
    (20, "pelvis"),   # pinky
)
PALM_JOINT = "neck"
PALM_SOURCE = (0, 5, 9, 13, 17)                 # wrist + finger MCPs centroid


def project_landmarks(landmarks: np.ndarray, rect: pygame.Rect,
                      mirror_x: bool = False) -> np.ndarray:
    """Normalized (21,3) landmarks -> absolute pixel points inside ``rect``."""
    pts = np.empty((len(landmarks), 2), dtype=np.float32)
    xs = landmarks[:, 0]
    if mirror_x:
        xs = 1.0 - xs
    pts[:, 0] = rect.x + xs.astype(np.float32) * rect.width
    pts[:, 1] = rect.y + landmarks[:, 1].astype(np.float32) * rect.height
    return pts


def _string_curve(p0, p1, t: float, seed: float):
    """Quadratic bezier with a sagging, swaying control point (marionette string)."""
    mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
    sway = math.sin(t * 1.9 + seed * 1.7) * 9.0
    cx = mx + sway
    cy = my + 30.0 + 8.0 * math.sin(t * 1.3 + seed)
    pts = []
    for i in range(17):
        u = i / 16.0
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * cx + u * u * p1[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * cy + u * u * p1[1]
        pts.append((x, y))
    return pts


def draw_puppet_overlay(
    surface: pygame.Surface,
    arena: pygame.Rect,
    landmarks: Optional[np.ndarray],
    joint_pos: Optional[Dict[str, Tuple[float, float]]],
    *,
    mirror_x: bool = False,
    t: float = 0.0,
    score: float = 1.0,
) -> None:
    """Draw hand landmarks + control strings inside ``arena``.

    ``landmarks`` are normalized (21,3); ``joint_pos`` is the solved robot
    skeleton in absolute screen pixels (as returned by RobotRenderer.render).
    """
    if landmarks is None or len(landmarks) != 21 or not joint_pos:
        return

    pts = project_landmarks(landmarks, arena, mirror_x)
    ox, oy = arena.x, arena.y
    score = max(0.0, min(1.0, score))
    alpha = int(70 + 150 * score)

    layer = pygame.Surface(arena.size, pygame.SRCALPHA)

    def L(x, y):
        return (x - ox, y - oy)

    # --- control strings (under the landmark dots)
    palm = pts[list(PALM_SOURCE)].mean(axis=0)
    links = [(tip, joint, float(i)) for i, (tip, joint) in enumerate(TIP_JOINTS)]
    links.append((-1, PALM_JOINT, 5.5))
    for tip_idx, joint, seed in links:
        anchor = joint_pos.get(joint)
        if anchor is None:
            continue
        src = palm if tip_idx < 0 else pts[tip_idx]
        curve = _string_curve(src, anchor, t, seed)
        dim = (*STRING_DIM, int(alpha * 0.45))
        bright = (*STRING_COL, alpha)
        pygame.draw.lines(layer, dim, False, [L(x, y) for x, y in curve], 3)
        pygame.draw.lines(layer, bright, False, [L(x, y) for x, y in curve], 1)
        # anchor node on the robot joint
        ax, ay = L(*anchor)
        pygame.draw.circle(layer, (*YELLOW, alpha), (int(ax), int(ay)), 4, 1)
        pygame.draw.circle(layer, (*YELLOW, int(alpha * 0.35)), (int(ax), int(ay)), 7)

    # --- hand skeleton: red bones, red palm, yellow fingertips
    for a, b in CONNECTIONS:
        pygame.draw.line(layer, (*RED, int(alpha * 0.55)),
                         L(*pts[a]), L(*pts[b]), 1)
    for i in PALM_INDICES:
        x, y = L(*pts[i])
        pygame.draw.circle(layer, (*RED, alpha), (int(x), int(y)), 3)
    for i in MID_INDICES:
        x, y = L(*pts[i])
        pygame.draw.circle(layer, (*ORANGE, int(alpha * 0.8)), (int(x), int(y)), 2)
    for i in FINGER_TIPS:
        x, y = L(*pts[i])
        pygame.draw.circle(layer, (*YELLOW, int(alpha * 0.35)), (int(x), int(y)), 7)
        pygame.draw.circle(layer, (*YELLOW, alpha), (int(x), int(y)), 4)
        pygame.draw.circle(layer, (255, 255, 255, int(alpha * 0.8)),
                           (int(x), int(y)), 1)

    # palm center reticle
    cx, cy = L(*palm)
    pygame.draw.lines(layer, (*RED, alpha), False,
                      [(cx - 6, cy), (cx + 6, cy), (cx, cy),
                       (cx, cy - 6), (cx, cy + 6)], 1)

    surface.blit(layer, arena.topleft)
