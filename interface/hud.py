"""
JARVIS-inspired HUD.

Layout (1440x860 reference, scales to the configured window):

    +--------------------------------------------------------------+
    | A. TOP STATUS BAR                                            |
    +-----------+----------------------------------+---------------+
    | C. HAND   |                                  | E. TELEMETRY  |
    |  TRACKING |        B. MAIN ROBOT VIEW        | G. FINGER     |
    |  PANEL    |        (+ overlays)              |    CHANNELS   |
    +-----------+                                  +---------------+
    | D. GESTURE|                                  | F. TERMINAL   |
    |  PANEL    |                                  |               |
    +-----------+----------------------------------+---------------+
    | keyboard shortcuts strip                                     |
    +--------------------------------------------------------------+

All information shown is derived from the real application state - the
terminal receives explicit log calls from the pipeline, never invented text.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pygame

from core.gesture_classifier import Gesture, LABELS
from core.landmark_features import CONNECTIONS, FINGER_NAMES, FINGER_TIPS
from interface import effects, panels
from robot.robot_states import STATE_LABELS, RobotState

CYAN = (64, 224, 240)
CYAN_DIM = (40, 130, 150)
BLUE = (70, 130, 255)
PURPLE = (150, 110, 230)
GREEN = (90, 230, 140)
AMBER = (255, 180, 80)
RED = (255, 90, 90)
TEXT = (160, 200, 215)
TEXT_DIM = (110, 140, 155)
WHITE = (220, 245, 250)

TAG_COLORS = {
    "CAMERA": GREEN, "VISION": CYAN, "TRACKING": BLUE, "GESTURE": PURPLE,
    "CONTROL": AMBER, "ROBOT": CYAN, "SYSTEM": TEXT, "INPUT": GREEN,
    "ERROR": RED, "PERF": TEXT_DIM,
}

SHORTCUTS = ("Q/ESC quit | SPACE pause | H landmarks | A auto mode | "
             "S screenshot | F fullscreen | R reset | M manual | "
             "T tracking | X estop | +/- sensitivity | [ ] anim speed")


@dataclass
class AppStatus:
    """Everything the HUD needs, filled by the application each frame."""

    fps: float = 0.0
    vision_fps: float = 0.0
    camera_connected: bool = False
    camera_label: str = "demo"
    tracking_state: str = "NO HAND"          # TRACKING / SEARCHING / LOST / OFF
    landmarks_count: int = 0
    hand_score: float = 0.0
    handedness: str = "-"
    finger_extended: Tuple[bool, ...] = (False,) * 5
    pinch_distance: float = 0.0
    hand_center: Tuple[float, float] = (0.5, 0.5)
    confirmed_gesture: Gesture = Gesture.NONE
    confirmed_confidence: float = 0.0
    previous_gesture: Gesture = Gesture.NONE
    command: str = "IDLE"
    robot_state: RobotState = RobotState.IDLE
    robot_position: Tuple[float, float] = (0.5, 0.55)
    moving_direction: str = "-"
    animation_blending: bool = False
    control_mode: str = "GESTURE"
    tracking_enabled: bool = True
    paused: bool = False
    emergency: bool = False
    autonomous: bool = False
    sensitivity: float = 1.0
    anim_speed: float = 1.0
    camera_preview: Optional[pygame.Surface] = None   # pre-converted RGB surface
    mirror_hand: bool = False                        # flip landmark x for mirrored preview
    confirm_flash: bool = False
    landmarks: Optional[np.ndarray] = None             # (21, 3) normalized, for skeleton overlay


class TerminalLog:
    def __init__(self, max_lines: int = 200) -> None:
        self.lines: deque = deque(maxlen=max_lines)
        self.seq = 0

    def log(self, tag: str, message: str) -> None:
        self.seq += 1
        self.lines.append((tag, message, time.strftime("%H:%M:%S")))

    def last(self, n: int):
        return list(self.lines)[-n:]


class HUD:
    def __init__(self, config) -> None:
        self.config = config
        self.fonts = None                      # set in build_fonts() after pygame init
        self.terminal = TerminalLog(config.hud.terminal_max_lines * 4)
        self._finger_activity = [0.0] * 5
        self._last_gesture_for_log: Gesture = Gesture.NONE
        self._last_command_for_log: str = ""
        self._t = 0.0

    # ------------------------------------------------------------------
    def build_fonts(self) -> None:
        from interface.typography import FontManager

        self.fonts = FontManager(self.config)

    # ------------------------------------------------------------------
    def log(self, tag: str, message: str) -> None:
        self.terminal.log(tag, message)

    # ------------------------------------------------------------------
    def update_finger_activity(self, finger_extended, dt: float) -> None:
        decay = math.exp(-dt * 3.0)
        for i in range(5):
            target = 1.0 if (i < len(finger_extended) and finger_extended[i]) else 0.0
            self._finger_activity[i] = max(target, self._finger_activity[i] * decay)

    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface, status: AppStatus) -> None:
        if not self.config.hud.show_hud:
            return
        self._t += 1 / max(1.0, status.fps) if status.fps > 0 else 0.016
        w, h = surface.get_size()
        self.fonts.small = self.fonts.get(13)
        self.fonts.mid = self.fonts.get(15)
        self.fonts.big = self.fonts.get(20, bold=True)
        self.fonts.title = self.fonts.get(22, bold=True)

        top_h = 46
        bottom_h = 28
        side_w = 330

        self._draw_top_bar(surface, pygame.Rect(0, 0, w, top_h), status)
        arena = pygame.Rect(side_w + 8, top_h + 6, w - 2 * side_w - 16,
                            h - top_h - bottom_h - 12)
        left = pygame.Rect(6, top_h + 6, side_w - 8, h - top_h - bottom_h - 12)
        right = pygame.Rect(w - side_w + 2, top_h + 6, side_w - 8,
                            h - top_h - bottom_h - 12)

        self._draw_robot_view(surface, arena, status)
        half_h = left.height // 2
        self._draw_hand_panel(surface, left, status)
        self._draw_gesture_panel(surface, pygame.Rect(left.x, left.y + half_h,
                                                      left.width, half_h - 8), status)
        self._draw_telemetry(surface, pygame.Rect(right.x, right.y, right.width,
                                                  right.height // 2 - 8), status)
        self._draw_finger_channels(surface, pygame.Rect(right.x, right.y + right.height // 2 - 2,
                                                        right.width, 150), status)
        self._draw_terminal(surface, pygame.Rect(right.x, right.bottom - right.height // 2 + 152,
                                                 right.width, right.height // 2 - 158), status)
        self._draw_shortcuts(surface, pygame.Rect(0, h - bottom_h, w, bottom_h))

        if status.emergency:
            self._emergency_banner(surface, w, top_h)
        if status.paused:
            self._paused_banner(surface, w, top_h)

    # ------------------------------------------------------------------
    def _draw_top_bar(self, surface, rect, status: AppStatus) -> None:
        bg = pygame.Surface(rect.size, pygame.SRCALPHA)
        bg.fill((8, 16, 26, 200))
        surface.blit(bg, rect.topleft)
        pygame.draw.line(surface, CYAN_DIM, rect.bottomleft, rect.bottomright, 1)

        f = self.fonts.title
        surface.blit(f.render("GESTURE MECH 2.0", True, CYAN), (14, 10))
        x = 320
        online_col = GREEN if not status.emergency else RED
        surface.blit(self.fonts.mid.render(
            "SYSTEM ONLINE" if not status.emergency else "SYSTEM HALTED",
            True, online_col), (x, 14))
        x += 150
        cam_text = ("CAMERA OK" if status.camera_connected else
                    "DEMO MODE" if status.camera_label == "demo" else "CAMERA OFF")
        cam_col = GREEN if status.camera_connected else AMBER
        surface.blit(self.fonts.mid.render(cam_text, True, cam_col), (x, 14))
        x += 130
        tr_col = CYAN if status.tracking_state == "TRACKING" else TEXT_DIM
        surface.blit(self.fonts.mid.render(f"HAND {status.tracking_state}", True, tr_col), (x, 14))
        x += 210
        surface.blit(self.fonts.mid.render(f"RENDER {status.fps:5.1f} FPS", True, TEXT), (x, 14))
        x += 150
        surface.blit(self.fonts.mid.render(f"VISION {status.vision_fps:5.1f} FPS", True, TEXT), (x, 14))
        # scan sweep line
        sweep = (math.sin(self._t * 0.8) + 1) / 2
        sx = int(rect.width * sweep)
        pygame.draw.line(surface, (*CYAN, ), (sx, rect.y + 2), (sx, rect.bottom - 2), 1)

    # ------------------------------------------------------------------
    def _draw_robot_view(self, surface, rect, status: AppStatus) -> None:
        # light panel: the live camera feed + robot show through the arena
        panels.draw_panel(surface, rect, "", accent=CYAN_DIM, alpha=110)
        f = self.fonts.mid
        # current robot state, big
        label = STATE_LABELS.get(status.robot_state, status.robot_state.value)
        surface.blit(self.fonts.big.render(f"STATE  {label}", True, CYAN), (rect.x + 14, rect.y + 10))
        surface.blit(f.render(f"COMMAND  {status.command}", True, AMBER),
                     (rect.x + 14, rect.y + 40))
        # animation indicator
        dot_col = PURPLE if status.animation_blending else CYAN
        pygame.draw.circle(surface, dot_col, (rect.x + 20, rect.y + 66), 5)
        surface.blit(f.render("ANIMATION " + ("BLENDING" if status.animation_blending else "STABLE"),
                              True, TEXT), (rect.x + 32, rect.y + 58))
        if status.autonomous:
            surface.blit(f.render("AUTONOMOUS MODE ACTIVE", True, PURPLE),
                         (rect.x + 14, rect.y + 82))
        if status.confirm_flash:
            surface.blit(self.fonts.big.render("CONFIRMED", True, GREEN),
                         (rect.right - 140, rect.y + 12))

    # ------------------------------------------------------------------
    def _draw_hand_panel(self, surface, rect, status: AppStatus) -> None:
        panel_rect = pygame.Rect(rect.x, rect.y, rect.width, rect.height // 2)
        content = panels.draw_panel(surface, panel_rect, "HAND TRACKING",
                                    self.fonts.small)
        view = pygame.Rect(content.x, content.y, content.width, content.height - 44)
        # camera preview or synthetic backdrop
        if status.camera_preview is not None:
            preview = pygame.transform.smoothscale(
                status.camera_preview, (view.width, view.height))
            surface.blit(preview, view.topleft)
        else:
            pygame.draw.rect(surface, (10, 18, 28), view)
            for i in range(0, view.width, 24):
                pygame.draw.line(surface, (18, 34, 46), (view.x + i, view.y),
                                 (view.x + i, view.bottom), 1)
        pygame.draw.rect(surface, CYAN_DIM, view, 1)

        if self.config.hud.show_landmarks:
            self._draw_hand_skeleton(surface, view, status)

        # stats under the preview
        y = view.bottom + 6
        small = self.fonts.small
        col = CYAN if status.tracking_state == "TRACKING" else TEXT_DIM
        surface.blit(small.render(
            f"LANDMARKS {status.landmarks_count}/21   HAND {status.handedness}   "
            f"SCORE {status.hand_score:.2f}", True, col), (content.x, y))
        y += 18
        surface.blit(small.render(
            f"PINCH {status.pinch_distance:.2f}   CENTER "
            f"({status.hand_center[0]:.2f}, {status.hand_center[1]:.2f})",
            True, TEXT), (content.x, y))

    # ------------------------------------------------------------------
    # landmark roles for the red/yellow overlay scheme
    _PALM = (0, 1, 2, 5, 9, 13, 17)
    _RED = (255, 80, 80)
    _RED_BONE = (205, 55, 55)
    _ORANGE = (255, 150, 60)
    _YELLOW = (255, 210, 60)

    def _draw_hand_skeleton(self, surface, view: pygame.Rect, status: AppStatus) -> None:
        if status.landmarks_count != 21 or status.landmarks is None:
            return
        lm = status.landmarks  # (21, 3) normalized, set externally

        def px(p):
            x = 1.0 - p[0] if status.mirror_hand else p[0]
            return (int(view.x + x * view.width),
                    int(view.y + p[1] * view.height))

        for a, b in CONNECTIONS:
            pygame.draw.line(surface, self._RED_BONE, px(lm[a]), px(lm[b]), 1)
        for i in range(21):
            if i in FINGER_TIPS:
                pygame.draw.circle(surface, self._YELLOW, px(lm[i]), 4)
                pygame.draw.circle(surface, (255, 255, 255), px(lm[i]), 1)
            elif i in self._PALM:
                pygame.draw.circle(surface, self._RED, px(lm[i]), 3)
            else:
                pygame.draw.circle(surface, self._ORANGE, px(lm[i]), 2)
        cx, cy = px(status.hand_center)
        pygame.draw.lines(surface, (255, 180, 80), False,
                          [(cx - 6, cy), (cx + 6, cy), (cx, cy),
                           (cx, cy - 6), (cx, cy + 6)], 1)

    # ------------------------------------------------------------------
    def _draw_gesture_panel(self, surface, rect, status: AppStatus) -> None:
        content = panels.draw_panel(surface, rect, "GESTURE RECOGNITION",
                                    self.fonts.small)
        small, mid = self.fonts.small, self.fonts.mid
        g = status.confirmed_gesture
        col = CYAN if g != Gesture.NONE else TEXT_DIM
        # confidence ring
        center = (content.x + 34, content.y + 40)
        effects.draw_status_ring(surface, center, 26, status.confirmed_confidence, col)
        surface.blit(small.render(f"{status.confirmed_confidence * 100:.0f}%", True, col),
                     (center[0] - 14, center[1] - 8))
        surface.blit(mid.render(LABELS[g], True, col), (content.x + 70, content.y + 8))
        surface.blit(small.render(
            f"PREVIOUS {LABELS[status.previous_gesture]}", True, TEXT_DIM),
            (content.x + 70, content.y + 34))
        surface.blit(small.render(f"COMMAND  {status.command}", True, AMBER),
                     (content.x + 4, content.y + 66))
        surface.blit(small.render(f"SENSITIVITY {status.sensitivity:.2f}x", True, TEXT_DIM),
                     (content.x + 4, content.y + 84))

    # ------------------------------------------------------------------
    def _draw_telemetry(self, surface, rect, status: AppStatus) -> None:
        content = panels.draw_panel(surface, rect, "ROBOT TELEMETRY", self.fonts.small)
        small = self.fonts.small
        y = content.y
        rows = (
            ("POSITION", f"({status.robot_position[0]:.2f}, {status.robot_position[1]:.2f})"),
            ("DIRECTION", status.moving_direction),
            ("ACTION", STATE_LABELS.get(status.robot_state, "-")),
            ("ANIMATION", "BLEND" if status.animation_blending else status.robot_state.value),
            ("MODE", status.control_mode),
            ("ANIM SPEED", f"{status.anim_speed:.2f}x"),
        )
        for label, value in rows:
            y = panels.draw_label_value(surface, small, label, value, (content.x, y))

    # ------------------------------------------------------------------
    def _draw_finger_channels(self, surface, rect, status: AppStatus) -> None:
        content = panels.draw_panel(surface, rect, "FINGER ACTIVITY", self.fonts.small)
        small = self.fonts.small
        names = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")
        y = content.y + 2
        for i, name in enumerate(names):
            act = self._finger_activity[i]
            col = CYAN if status.finger_extended[i] else CYAN_DIM
            surface.blit(small.render(f"{name:<6}", True, col), (content.x, y))
            bar = pygame.Rect(content.x + 62, y + 2, content.width - 62, 10)
            panels.draw_bar(surface, bar, act, col)
            y += 20

    # ------------------------------------------------------------------
    def _draw_terminal(self, surface, rect, status: AppStatus) -> None:
        content = panels.draw_panel(surface, rect, "SYSTEM TERMINAL", self.fonts.small)
        small = self.fonts.small
        lines = self.terminal.last(content.height // 16)
        y = content.y + 2
        for tag, msg, ts in lines:
            color = TAG_COLORS.get(tag, TEXT)
            surface.blit(small.render(f"[{tag}]", True, color), (content.x, y))
            surface.blit(small.render(msg, True, TEXT), (content.x + 78, y))
            y += 16

    # ------------------------------------------------------------------
    def _draw_shortcuts(self, surface, rect, ) -> None:
        bg = pygame.Surface(rect.size, pygame.SRCALPHA)
        bg.fill((8, 16, 26, 190))
        surface.blit(bg, rect.topleft)
        pygame.draw.line(surface, CYAN_DIM, rect.topleft, rect.topright, 1)
        surface.blit(self.fonts.small.render(SHORTCUTS, True, TEXT_DIM),
                     (rect.x + 10, rect.y + 7))

    # ------------------------------------------------------------------
    def _emergency_banner(self, surface, w, top_h) -> None:
        f = self.fonts.title
        text = f.render("EMERGENCY STOP ACTIVE - PRESS R TO RESET", True, RED)
        rect = text.get_rect(center=(w // 2, top_h + 26))
        bg = rect.inflate(24, 12)
        bgs = pygame.Surface(bg.size, pygame.SRCALPHA)
        bgs.fill((40, 8, 8, 200))
        surface.blit(bgs, bg.topleft)
        surface.blit(text, rect.topleft)

    def _paused_banner(self, surface, w, top_h) -> None:
        f = self.fonts.title
        text = f.render("PAUSED - SPACE TO RESUME", True, AMBER)
        rect = text.get_rect(center=(w // 2, top_h + 60))
        surface.blit(text, rect.topleft)
