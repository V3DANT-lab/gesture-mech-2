"""
Procedural robot renderer (pygame).

Draws the articulated skeleton with metallic capsules, a gradient torso,
glowing joints, a visor head and state-driven effects. All surfaces are
created procedurally - there are no external image assets.

Design notes:
  * capsule limbs = thick lines with rounded end caps + a specular stripe
  * glow = pre-rendered radial gradient surfaces blitted with BLEND_ADD
  * per-frame allocations are kept low; glow templates are cached
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import pygame

from robot.robot_model import BONES, JOINTS, RobotSkeleton
from robot.robot_states import MOVE_STATES, RobotState

# Metallic palette
METAL_DARK = (38, 46, 58)
METAL_MID = (72, 86, 104)
METAL_LIGHT = (132, 148, 168)
METAL_EDGE = (24, 30, 38)
CYAN = (64, 224, 240)
CYAN_DIM = (40, 130, 150)
BLUE = (70, 130, 255)
PURPLE = (150, 110, 230)
AMBER = (255, 170, 70)
RED = (255, 80, 80)
WHITE = (210, 235, 245)

_FX_COLORS = {
    "scan_ring": CYAN,
    "deploy_pulse": BLUE,
    "compile_pulse": PURPLE,
    "confirm_flash": CYAN,
    "emergency": RED,
}


def _lerp_color(c1, c2, t: float):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


class RobotRenderer:
    """Renders the robot at a pixel position with a given scale."""

    def __init__(self, config) -> None:
        self.config = config
        self._glow_cache: Dict[Tuple[int, tuple], pygame.Surface] = {}

    # ------------------------------------------------------------------
    def glow(self, radius: int, color) -> pygame.Surface:
        key = (radius, tuple(color))
        surf = self._glow_cache.get(key)
        if surf is None:
            surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            r, g, b = color
            steps = 5
            for i in range(steps, 0, -1):
                rr = int(radius * i / steps)
                alpha = int(28 * (1 - i / (steps + 1)) + 12)
                pygame.draw.circle(surf, (r, g, b, alpha), (radius, radius), rr)
            self._glow_cache[key] = surf
        return surf

    # ------------------------------------------------------------------
    @staticmethod
    def _capsule(surface, p1, p2, width, base, edge, light) -> None:
        """Metallic capsule between two points."""
        pygame.draw.line(surface, edge, p1, p2, width + 4)          # outline
        pygame.draw.line(surface, base, p1, p2, width)
        # specular stripe offset perpendicular to the limb
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        off = max(1, int(width * 0.22))
        s1 = (p1[0] + nx * off, p1[1] + ny * off)
        s2 = (p2[0] + nx * off, p2[1] + ny * off)
        pygame.draw.line(surface, light, s1, s2, max(1, width // 4))
        pygame.draw.circle(surface, edge, (int(p1[0]), int(p1[1])), width // 2 + 2)
        pygame.draw.circle(surface, edge, (int(p2[0]), int(p2[1])), width // 2 + 2)
        pygame.draw.circle(surface, base, (int(p1[0]), int(p1[1])), width // 2)
        pygame.draw.circle(surface, base, (int(p2[0]), int(p2[1])), width // 2)

    # ------------------------------------------------------------------
    def _torso(self, surface, pos: Dict[str, Tuple[float, float]],
               fx: Dict[str, float], t: float) -> None:
        chest = pos["chest"]; pelvis = pos["pelvis"]
        shL = pos["shoulder_L"]; shR = pos["shoulder_R"]
        hipL = pos["hip_L"]; hipR = pos["hip_R"]
        # torso polygon slightly wider at the shoulders
        pts = [
            (shL[0] - 8, shL[1] - 12), (shR[0] + 8, shR[1] - 12),
            (shR[0] + 13, shR[1] + 28),
            (hipR[0] + 16, pelvis[1] + 16), (hipL[0] - 16, pelvis[1] + 16),
            (shL[0] - 13, shL[1] + 28),
        ]
        pygame.draw.polygon(surface, METAL_EDGE, pts, 0)
        inner = [(x * 0.9 + (chest[0]) * 0.1, y * 0.9 + (chest[1]) * 0.1) for x, y in pts]
        pygame.draw.polygon(surface, METAL_DARK, [(int(x), int(y)) for x, y in inner], 0)
        pygame.draw.polygon(surface, CYAN_DIM, pts, 1)

        # glowing core
        pulse = fx.get("core_pulse", 0.5)
        core_color = _lerp_color(CYAN_DIM, CYAN, pulse)
        radius = int(11 + 3 * pulse)
        core_pos = (int(chest[0]), int(chest[1] + 6))
        g = self.glow(radius * 3, core_color)
        surface.blit(g, (core_pos[0] - g.get_width() // 2, core_pos[1] - g.get_height() // 2),
                     special_flags=pygame.BLEND_ADD)
        pygame.draw.circle(surface, core_color, core_pos, radius)
        pygame.draw.circle(surface, WHITE, (core_pos[0] - 3, core_pos[1] - 3), radius // 3)

    # ------------------------------------------------------------------
    def _head(self, surface, pos: Dict[str, Tuple[float, float]], t: float,
              scanning: float, unit_px: float = 130.0) -> None:
        hp = pos["head"]
        cx, cy = int(hp[0]), int(hp[1] - 4)
        r = max(16, int(0.13 * unit_px))
        # neck stem
        np_ = pos["neck"]
        pygame.draw.line(surface, METAL_EDGE, (int(np_[0]), int(np_[1])), (cx, cy + r), 8)
        pygame.draw.line(surface, METAL_MID, (int(np_[0]), int(np_[1])), (cx, cy + r), 5)
        # antenna
        pygame.draw.line(surface, METAL_MID, (cx, cy - r - 4), (cx, cy - r - 16), 2)
        tip = (cx, cy - r - 18)
        pygame.draw.circle(surface, RED if scanning > 0.2 else CYAN_DIM, tip, 3)
        if scanning > 0.2:
            g = self.glow(10, CYAN)
            surface.blit(g, (tip[0] - 10, tip[1] - 10), special_flags=pygame.BLEND_ADD)
        # skull
        pygame.draw.circle(surface, METAL_EDGE, (cx, cy), r + 3)
        pygame.draw.circle(surface, METAL_MID, (cx, cy), r)
        pygame.draw.circle(surface, METAL_LIGHT, (cx - r // 3, cy - r // 3), max(3, r // 3))
        # visor
        sweep = int(scanning * 10)
        visor_rect = pygame.Rect(cx - int(r * 0.65) + sweep // 3, cy - 5,
                                 int(r * 1.3), max(6, int(r * 0.4)))
        pygame.draw.rect(surface, METAL_EDGE, visor_rect, border_radius=4)
        pygame.draw.rect(surface, CYAN, visor_rect.inflate(-4, -4), border_radius=3)
        g = self.glow(18, CYAN)
        surface.blit(g, (visor_rect.centerx - 18, visor_rect.centery - 18),
                     special_flags=pygame.BLEND_ADD)
        # jaw
        pygame.draw.rect(surface, METAL_DARK, (cx - r // 2, cy + int(r * 0.5),
                                                r, max(3, r // 5)), border_radius=2)

    # ------------------------------------------------------------------
    def _fx(self, surface, pos, fx: Dict[str, float],
            t: float) -> None:
        # scanning ring around the raised right hand
        if fx.get("scan_ring", 0) > 0.05:
            hp = pos["hand_R"]
            r = int(10 + (t * 60) % 40)
            alpha_color = _lerp_color(CYAN_DIM, CYAN, fx["scan_ring"])
            pygame.draw.circle(surface, alpha_color, (int(hp[0]), int(hp[1])), r, 2)
            pygame.draw.circle(surface, CYAN_DIM, (int(hp[0]), int(hp[1])), int(r * 0.6), 1)

        if fx.get("deploy_pulse", 0) > 0.05:
            pp = pos["pelvis"]
            r = int(60 + 40 * fx["deploy_pulse"])
            c = _lerp_color(CYAN_DIM, BLUE, fx["deploy_pulse"])
            pygame.draw.circle(surface, c, (int(pp[0]), int(pp[1])), r, 2)
            pygame.draw.circle(surface, c, (int(pp[0]), int(pp[1])), int(r * 0.7), 1)

        if fx.get("compile_pulse", 0) > 0.05:
            # orbiting data motes around the head/torso
            ch = pos["chest"]
            for i in range(6):
                a = t * 2.4 + i * math.tau / 6
                rr = 34 + 8 * math.sin(t * 3 + i)
                x = ch[0] + math.cos(a) * rr
                y = ch[1] - 20 + math.sin(a) * rr * 0.4
                col = _lerp_color(PURPLE, WHITE, (math.sin(a * 2) + 1) / 2)
                pygame.draw.circle(surface, col, (int(x), int(y)), 3)
                g = self.glow(8, PURPLE)
                surface.blit(g, (x - 8, y - 8), special_flags=pygame.BLEND_ADD)

        if fx.get("confirm_flash", 0) > 0.05:
            hp = pos["pelvis"]
            r = int(40 + 50 * (1 - fx["confirm_flash"]))
            pygame.draw.circle(surface, CYAN, (int(hp[0]), int(hp[1])), r, 3)

        if fx.get("run_dust", 0) > 0.05:
            an = pos["ankle_L"]; anr = pos["ankle_R"]
            phase = (t * 3.0) % 1.0
            for ankle in (an, anr):
                x = ankle[0] + (phase - 0.5) * 26
                y = ankle[1] + 14
                a = max(0.0, 1.0 - phase)
                col = _lerp_color(METAL_MID, CYAN_DIM, a)
                pygame.draw.circle(surface, col, (int(x), int(y)), int(2 + 3 * a))

    # ------------------------------------------------------------------
    def render(self, surface: pygame.Surface, skeleton: RobotSkeleton,
               pose, root_pixel: Tuple[float, float], unit_px: float,
               t: float) -> Dict[str, Tuple[float, float]]:
        """Draw one frame. Returns solved joint positions (for the HUD)."""
        fx = pose.fx
        scanning = float(fx.get("scan_beam", 0.0))
        emergency = fx.get("emergency", 0.0) > 0.5

        # ground shadow
        gx, gy = int(root_pixel[0]), int(root_pixel[1] + 1.42 * unit_px)
        shadow = pygame.Surface((int(unit_px * 1.6), int(unit_px * 0.28)), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 110), shadow.get_rect())
        surface.blit(shadow, (gx - shadow.get_width() // 2, gy - shadow.get_height() // 2))

        # ground glow disc
        g = self.glow(int(unit_px * 0.55), CYAN_DIM)
        surface.blit(g, (gx - g.get_width() // 2, gy - g.get_height() // 2),
                     special_flags=pygame.BLEND_ADD)

        pos = skeleton.solve(pose, root_pixel, unit_px)

        limb_colors = (
            (RED if emergency else METAL_MID),
            (RED if emergency else METAL_LIGHT),
            (RED if emergency else WHITE),
        )

        # legs and arms (behind torso for hips, in front is fine in 2D)
        for bone in BONES:
            p1, p2 = pos[bone.start], pos[bone.end]
            w = int(bone.width * unit_px)
            if bone.style == "foot":
                self._capsule(surface, p1, p2, max(3, w), METAL_MID, METAL_EDGE, METAL_LIGHT)
            elif bone.style == "spine":
                continue  # torso drawn by _torso
            else:
                self._capsule(surface, p1, p2, w, *limb_colors)

        self._torso(surface, pos, fx, t)

        # shoulder pads
        for key in ("shoulder_L", "shoulder_R"):
            p = pos[key]
            pygame.draw.circle(surface, METAL_EDGE, (int(p[0]), int(p[1])), int(0.16 * unit_px) + 3)
            pygame.draw.circle(surface, METAL_MID, (int(p[0]), int(p[1])), int(0.16 * unit_px))
            pygame.draw.circle(surface, CYAN_DIM, (int(p[0]), int(p[1])), int(0.16 * unit_px), 1)

        # hands as gripper blocks
        for key in ("hand_L", "hand_R"):
            p = pos[key]
            r = int(0.09 * unit_px)
            pygame.draw.circle(surface, METAL_EDGE, (int(p[0]), int(p[1])), r + 2)
            pygame.draw.circle(surface, METAL_LIGHT, (int(p[0]), int(p[1])), r)
            pygame.draw.circle(surface, CYAN_DIM, (int(p[0]), int(p[1])), r, 1)

        self._head(surface, pos, t, scanning, unit_px)
        self._fx(surface, pos, fx, t)
        return pos

    # ------------------------------------------------------------------
    @staticmethod
    def unit_for(window_height: int) -> float:
        return max(40.0, window_height * 0.155)
