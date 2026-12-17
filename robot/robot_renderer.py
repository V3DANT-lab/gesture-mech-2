"""
Procedural robot renderer (pygame).

Draws the articulated skeleton with shaded metallic capsules, joint balls,
a layered torso shell, a helmeted visor head, gripper hands and booted feet.
All surfaces are created procedurally - there are no external image assets.

Design notes:
  * capsule limbs = outline + base + shade band + specular stripe +
    spherical end caps (directional lighting baked into every stroke)
  * glow = pre-rendered radial gradient surfaces blitted with BLEND_ADD
  * ground shadow = cached soft radial ellipse
  * per-frame allocations are kept low; glow/shadow templates are cached
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import pygame

from robot.robot_model import BONES, JOINTS, RobotSkeleton
from robot.robot_states import MOVE_STATES, RobotState

# Metallic palette
METAL_DARK = (34, 42, 54)
METAL_MID = (70, 84, 102)
METAL_LIGHT = (140, 156, 176)
METAL_EDGE = (18, 24, 32)
METAL_SHADE = (20, 26, 36)
RIVET = (150, 165, 185)
CYAN = (64, 224, 240)
CYAN_DIM = (40, 130, 150)
BLUE = (70, 130, 255)
PURPLE = (150, 110, 230)
AMBER = (255, 170, 70)
RED = (255, 80, 80)
RED_EDGE = (96, 18, 22)
RED_LIGHT = (255, 160, 160)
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


def _darken(c, t: float = 0.38):
    return _lerp_color(c, (0, 0, 0), t)


def _rot2(x: float, y: float, deg: float):
    """Rotate a 2D vector (skeleton convention: +y is 'down the limb')."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, y * c + x * s


class RobotRenderer:
    """Renders the robot at a pixel position with a given scale."""

    def __init__(self, config) -> None:
        self.config = config
        self._glow_cache: Dict[Tuple[int, tuple], pygame.Surface] = {}
        self._shadow_cache: Dict[Tuple[int, int], pygame.Surface] = {}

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

    def _shadow(self, rx: int, ry: int) -> pygame.Surface:
        """Soft radial contact shadow, darkest at the centre."""
        key = (rx, ry)
        surf = self._shadow_cache.get(key)
        if surf is None:
            surf = pygame.Surface((rx * 2, ry * 2), pygame.SRCALPHA)
            cx = cy = max(rx, ry)
            for i in range(6, 0, -1):
                f = i / 6.0
                alpha = int(6 + 30 * (1.0 - f))
                ex = max(1, int(rx * f))
                ey = max(1, int(ry * f))
                pygame.draw.ellipse(surf, (0, 0, 0, alpha),
                                    (cx - ex, cy - ey, ex * 2, ey * 2))
            self._shadow_cache[key] = surf
        return surf

    # ------------------------------------------------------------------
    @staticmethod
    def _capsule(surface, p1, p2, width, base, edge, light) -> None:
        """Shaded metallic capsule between two points.

        Layers: dark outline, base fill, shade band on the lower side,
        specular stripe on the upper side, then spherical end caps.
        """
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        shade = _darken(base)

        pygame.draw.line(surface, edge, p1, p2, width + 4)      # outline
        pygame.draw.line(surface, base, p1, p2, width)          # base fill

        # shade band (opposite the key light)
        off_s = max(1, int(width * 0.30))
        pygame.draw.line(surface, shade,
                         (p1[0] - nx * off_s, p1[1] - ny * off_s),
                         (p2[0] - nx * off_s, p2[1] - ny * off_s),
                         max(1, int(width * 0.45)))
        # specular stripe
        off = max(1, int(width * 0.22))
        pygame.draw.line(surface, light,
                         (p1[0] + nx * off, p1[1] + ny * off),
                         (p2[0] + nx * off, p2[1] + ny * off),
                         max(1, width // 4))

        # spherical end caps
        for p in (p1, p2):
            x, y = int(p[0]), int(p[1])
            r = width // 2
            pygame.draw.circle(surface, edge, (x, y), r + 2)
            pygame.draw.circle(surface, base, (x, y), r)
            pygame.draw.circle(surface, shade,
                               (x + max(1, r // 4), y + max(1, r // 4)),
                               max(1, r - 1))
            pygame.draw.circle(surface, light,
                               (x - max(1, r // 3), y - max(1, r // 3)),
                               max(1, r // 3))

    # ------------------------------------------------------------------
    @staticmethod
    def _joint_ball(surface, p, radius: float, ring=CYAN_DIM) -> None:
        """Riveted mechanical joint (elbow, knee, ankle, hip)."""
        x, y = int(p[0]), int(p[1])
        r = max(2, int(radius))
        pygame.draw.circle(surface, METAL_EDGE, (x, y), r + 2)
        pygame.draw.circle(surface, METAL_MID, (x, y), r)
        pygame.draw.circle(surface, METAL_SHADE, (x + 1, y + 1), max(1, r - 1))
        pygame.draw.circle(surface, METAL_LIGHT,
                           (x - r // 3, y - r // 3), max(1, r // 3))
        pygame.draw.circle(surface, ring, (x, y), r, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _boot(surface, ankle, toe, unit_px: float) -> None:
        """Armoured boot along the ankle->toe segment."""
        u = unit_px
        dx, dy = toe[0] - ankle[0], toe[1] - ankle[1]
        length = math.hypot(dx, dy) or 1.0
        fx, fy = dx / length, dy / length
        # screen-down normal to the foot direction
        nx, ny = -fy, fx
        if ny < 0:
            nx, ny = -nx, -ny

        heel = (ankle[0] - fx * 0.05 * u, ankle[1] - fy * 0.05 * u)
        toeend = (toe[0] + fx * 0.11 * u, toe[1] + fy * 0.11 * u)
        h_top, h_bot = 0.05 * u, 0.14 * u

        quad = [
            (heel[0] - nx * h_top, heel[1] - ny * h_top),
            (toeend[0] - nx * h_top * 0.45, toeend[1] - ny * h_top * 0.45),
            (toeend[0] + nx * h_bot, toeend[1] + ny * h_bot),
            (heel[0] + nx * h_bot, heel[1] + ny * h_bot),
        ]
        pygame.draw.polygon(surface, METAL_EDGE, quad)
        # inset upper shell
        cx = sum(p[0] for p in quad) / 4
        cy = sum(p[1] for p in quad) / 4
        inner = [(cx + (p[0] - cx) * 0.86, cy + (p[1] - cy) * 0.82) for p in quad]
        pygame.draw.polygon(surface, METAL_MID, inner)
        pygame.draw.polygon(surface, METAL_EDGE, inner, 1)
        # darker sole strip + accent line
        sole = [
            (heel[0] + nx * h_bot * 0.55, heel[1] + ny * h_bot * 0.55),
            (toeend[0] + nx * h_bot * 0.55, toeend[1] + ny * h_bot * 0.55),
            (toeend[0] + nx * h_bot, toeend[1] + ny * h_bot),
            (heel[0] + nx * h_bot, heel[1] + ny * h_bot),
        ]
        pygame.draw.polygon(surface, METAL_SHADE, sole)
        pygame.draw.line(surface, CYAN_DIM,
                         (heel[0] + nx * h_bot * 0.62, heel[1] + ny * h_bot * 0.62),
                         (toeend[0] + nx * h_bot * 0.62, toeend[1] + ny * h_bot * 0.62),
                         1)

    # ------------------------------------------------------------------
    def _torso(self, surface, pos: Dict[str, Tuple[float, float]],
               fx: Dict[str, float], unit_px: float, t: float) -> None:
        chest = pos["chest"]; pelvis = pos["pelvis"]
        shL = pos["shoulder_L"]; shR = pos["shoulder_R"]
        hipL = pos["hip_L"]; hipR = pos["hip_R"]
        u = unit_px

        # main shell
        pts = [
            (shL[0] - 8, shL[1] - 12), (shR[0] + 8, shR[1] - 12),
            (shR[0] + 13, shR[1] + 28),
            (hipR[0] + 16, pelvis[1] + 16), (hipL[0] - 16, pelvis[1] + 16),
            (shL[0] - 13, shL[1] + 28),
        ]
        pygame.draw.polygon(surface, METAL_EDGE, pts)
        inner = [(x * 0.9 + chest[0] * 0.1, y * 0.9 + chest[1] * 0.1)
                 for x, y in pts]
        pygame.draw.polygon(surface, METAL_DARK,
                            [(int(x), int(y)) for x, y in inner])
        pygame.draw.polygon(surface, METAL_MID, pts, 1)

        pcx = chest[0]
        sw = abs(shR[0] - shL[0]) or 0.7 * u

        # chest plate
        top_y = chest[1] + 0.04 * u
        bot_y = chest[1] + 0.46 * u
        plate = [
            (pcx - sw * 0.34, top_y), (pcx + sw * 0.34, top_y),
            (pcx + sw * 0.30, bot_y), (pcx - sw * 0.30, bot_y),
        ]
        pygame.draw.polygon(surface, METAL_MID, plate)
        pygame.draw.polygon(surface, METAL_EDGE, plate, 1)
        for sx in (-0.20, 0.20):
            x = pcx + sw * sx
            pygame.draw.line(surface, CYAN_DIM, (x, top_y + 4),
                             (x, bot_y - 4), 2)

        # abdomen panel with vents
        ax0, ax1 = pcx - sw * 0.26, pcx + sw * 0.26
        ay0, ay1 = chest[1] + 0.48 * u, pelvis[1] - 0.02 * u
        abd = [
            (ax0, ay0), (ax1, ay0),
            (ax1 + sw * 0.03, ay1), (ax0 - sw * 0.03, ay1),
        ]
        pygame.draw.polygon(surface, METAL_DARK, abd)
        pygame.draw.polygon(surface, METAL_EDGE, abd, 1)
        for i in range(3):
            vy = ay0 + (ay1 - ay0) * (0.22 + 0.24 * i)
            pygame.draw.line(surface, METAL_EDGE,
                             (ax0 + 5, vy), (ax1 - 5, vy), 1)

        # spine ridge
        pygame.draw.line(surface, METAL_EDGE,
                         (chest[0], chest[1] - 0.04 * u),
                         (pelvis[0], pelvis[1] + 0.06 * u), 3)
        pygame.draw.line(surface, CYAN_DIM,
                         (chest[0], chest[1] - 0.04 * u),
                         (pelvis[0], pelvis[1] + 0.06 * u), 1)

        # collar
        collar = [
            (pcx - sw * 0.17, chest[1] - 0.05 * u),
            (pcx + sw * 0.17, chest[1] - 0.05 * u),
            (pcx + sw * 0.13, chest[1] + 0.10 * u),
            (pcx - sw * 0.13, chest[1] + 0.10 * u),
        ]
        pygame.draw.polygon(surface, METAL_MID, collar)
        pygame.draw.polygon(surface, METAL_EDGE, collar, 1)

        # rivets along the torso side edges
        for i in range(1, 4):
            tt = i / 4.0
            for a, b in ((shL, hipL), (shR, hipR)):
                rx = a[0] + (b[0] - a[0]) * tt
                ry = a[1] + (b[1] - a[1]) * tt
                pygame.draw.circle(surface, RIVET, (int(rx), int(ry)), 1)

        # glowing core with bezel
        pulse = fx.get("core_pulse", 0.5)
        core_color = _lerp_color(CYAN_DIM, CYAN, pulse)
        radius = int(11 + 3 * pulse)
        core_pos = (int(chest[0]), int(chest[1] + 6))
        pygame.draw.circle(surface, METAL_EDGE, core_pos, radius + 5, 2)
        g = self.glow(radius * 3, core_color)
        surface.blit(g, (core_pos[0] - g.get_width() // 2,
                         core_pos[1] - g.get_height() // 2),
                     special_flags=pygame.BLEND_ADD)
        pygame.draw.circle(surface, core_color, core_pos, radius)
        pygame.draw.circle(surface, WHITE,
                           (core_pos[0] - 3, core_pos[1] - 3), radius // 3)

    # ------------------------------------------------------------------
    def _head(self, surface, pos: Dict[str, Tuple[float, float]], t: float,
              scanning: float, unit_px: float = 130.0) -> None:
        hp = pos["head"]
        cx, cy = int(hp[0]), int(hp[1] - 4)
        r = max(16, int(0.13 * unit_px))

        # neck stem + joint
        np_ = pos["neck"]
        pygame.draw.line(surface, METAL_EDGE,
                         (int(np_[0]), int(np_[1])), (cx, cy + r), 10)
        pygame.draw.line(surface, METAL_MID,
                         (int(np_[0]), int(np_[1])), (cx, cy + r), 7)
        pygame.draw.circle(surface, METAL_EDGE, (cx, cy + r), 6)
        pygame.draw.circle(surface, METAL_MID, (cx, cy + r), 4)

        # antenna
        pygame.draw.line(surface, METAL_MID, (cx, cy - r - 4),
                         (cx, cy - r - 16), 2)
        tip = (cx, cy - r - 18)
        pygame.draw.circle(surface, RED if scanning > 0.2 else CYAN_DIM,
                           tip, 3)
        if scanning > 0.2:
            g = self.glow(10, CYAN)
            surface.blit(g, (tip[0] - 10, tip[1] - 10),
                         special_flags=pygame.BLEND_ADD)

        # skull: rim, shell, spherical shading, highlight
        pygame.draw.circle(surface, METAL_EDGE, (cx, cy), r + 4)
        pygame.draw.circle(surface, METAL_MID, (cx, cy), r)
        pygame.draw.circle(surface, METAL_SHADE,
                           (cx + r // 5, cy + r // 5), int(r * 0.82))
        pygame.draw.circle(surface, METAL_MID,
                           (cx - r // 6, cy - r // 6), int(r * 0.8))
        pygame.draw.circle(surface, METAL_LIGHT,
                           (cx - r // 3, cy - r // 3), max(3, r // 3))
        # helmet rim highlight (top arc)
        pygame.draw.arc(surface, METAL_LIGHT,
                        (cx - r, cy - r, r * 2, r * 2),
                        math.pi * 1.15, math.pi * 1.85, 3)

        # side pods (ears / sensors)
        for s in (-1, 1):
            px = cx + s * int(r * 0.98)
            pygame.draw.circle(surface, METAL_EDGE, (px, cy), max(3, r // 4))
            pygame.draw.circle(surface, METAL_MID, (px, cy), max(2, r // 5))
            pygame.draw.circle(surface, CYAN_DIM, (px, cy), 1)

        # visor: bezel + glowing slit + travelling scan sweep
        sweep = int(scanning * 10)
        vw = int(r * 1.24)
        vh = max(6, int(r * 0.40))
        visor_rect = pygame.Rect(cx - vw // 2 + sweep // 3, cy - vh // 2 - 2,
                                 vw, vh)
        pygame.draw.rect(surface, METAL_EDGE, visor_rect,
                         border_radius=max(3, vh // 3))
        inner = visor_rect.inflate(-4, -4)
        pygame.draw.rect(surface, CYAN_DIM, inner,
                         border_radius=max(2, vh // 4))
        if scanning > 0.05:
            band_w = max(4, vw // 5)
            band_x = visor_rect.left + int((t * 90.0) % (vw + band_w)) - band_w
            pygame.draw.rect(surface, WHITE,
                             pygame.Rect(band_x, inner.top, band_w, inner.height),
                             border_radius=2)
        g = self.glow(18, CYAN)
        surface.blit(g, (visor_rect.centerx - 18, visor_rect.centery - 18),
                     special_flags=pygame.BLEND_ADD)

        # jaw grill
        jy = cy + int(r * 0.48)
        jh = max(4, int(r * 0.26))
        pygame.draw.rect(surface, METAL_EDGE,
                         (cx - int(r * 0.38), jy, int(r * 0.76), jh),
                         border_radius=2)
        pygame.draw.rect(surface, METAL_DARK,
                         (cx - int(r * 0.32), jy + 1, int(r * 0.64), jh - 2),
                         border_radius=1)
        for i in (-1, 0, 1):
            gx = cx + i * int(r * 0.18)
            pygame.draw.line(surface, METAL_EDGE,
                             (gx, jy + 1), (gx, jy + jh - 1), 1)

    # ------------------------------------------------------------------
    def _hand(self, surface, elbow, hand, rot_deg: float,
              thumb_sign: int, unit_px: float) -> None:
        """Palm + three fingers + thumb, oriented along the forearm."""
        u = unit_px
        a = math.radians(rot_deg)
        # skeleton limb direction is +y rotated by the joint chain
        fx, fy = _rot2(0.0, 1.0, rot_deg)
        px, py = _rot2(1.0, 0.0, rot_deg)
        hx, hy = hand

        # palm
        r = 0.085 * u
        pygame.draw.circle(surface, METAL_EDGE,
                           (int(hx), int(hy)), int(r) + 2)
        pygame.draw.circle(surface, METAL_MID, (int(hx), int(hy)), int(r))
        pygame.draw.circle(surface, METAL_SHADE,
                           (int(hx + px * r * 0.3), int(hy + py * r * 0.3)),
                           int(r * 0.75))
        pygame.draw.circle(surface, METAL_MID,
                           (int(hx - px * r * 0.25), int(hy - py * r * 0.25)),
                           int(r * 0.7))
        pygame.draw.circle(surface, METAL_LIGHT,
                           (int(hx - px * r * 0.35), int(hy - py * r * 0.35)),
                           int(r * 0.3))
        pygame.draw.circle(surface, CYAN_DIM, (int(hx), int(hy)), int(r), 1)

        # fingers fanned around the limb direction
        fw = max(2, int(0.030 * u))
        fl = 0.115 * u
        for i in (-1, 0, 1):
            spread = i * 0.30
            ca, sa = math.cos(spread), math.sin(spread)
            dx = fx * ca - fy * sa
            dy = fy * ca + fx * sa
            bx = hx + fx * 0.05 * u + px * i * 0.055 * u
            by = hy + fy * 0.05 * u + py * i * 0.055 * u
            self._capsule(surface, (bx, by),
                          (bx + dx * fl, by + dy * fl),
                          fw, METAL_LIGHT, METAL_EDGE, WHITE)

        # thumb
        tx = hx - fx * 0.02 * u + px * thumb_sign * 0.075 * u
        ty = hy - fy * 0.02 * u + py * thumb_sign * 0.075 * u
        tdx = fx * 0.75 + px * thumb_sign * 0.65
        tdy = fy * 0.75 + py * thumb_sign * 0.65
        tl = math.hypot(tdx, tdy) or 1.0
        self._capsule(surface, (tx, ty),
                      (tx + tdx / tl * 0.095 * u,
                       ty + tdy / tl * 0.095 * u),
                      fw, METAL_MID, METAL_EDGE, METAL_LIGHT)

    # ------------------------------------------------------------------
    def _fx(self, surface, pos, fx: Dict[str, float],
            t: float) -> None:
        # scanning ring around the raised right hand
        if fx.get("scan_ring", 0) > 0.05:
            hp = pos["hand_R"]
            r = int(10 + (t * 60) % 40)
            alpha_color = _lerp_color(CYAN_DIM, CYAN, fx["scan_ring"])
            pygame.draw.circle(surface, alpha_color,
                               (int(hp[0]), int(hp[1])), r, 2)
            pygame.draw.circle(surface, CYAN_DIM,
                               (int(hp[0]), int(hp[1])), int(r * 0.6), 1)

        if fx.get("deploy_pulse", 0) > 0.05:
            pp = pos["pelvis"]
            r = int(60 + 40 * fx["deploy_pulse"])
            c = _lerp_color(CYAN_DIM, BLUE, fx["deploy_pulse"])
            pygame.draw.circle(surface, c, (int(pp[0]), int(pp[1])), r, 2)
            pygame.draw.circle(surface, c, (int(pp[0]), int(pp[1])),
                               int(r * 0.7), 1)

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
            pygame.draw.circle(surface, CYAN,
                               (int(hp[0]), int(hp[1])), r, 3)

        if fx.get("run_dust", 0) > 0.05:
            an = pos["ankle_L"]; anr = pos["ankle_R"]
            phase = (t * 3.0) % 1.0
            for ankle in (an, anr):
                x = ankle[0] + (phase - 0.5) * 26
                y = ankle[1] + 14
                a = max(0.0, 1.0 - phase)
                col = _lerp_color(METAL_MID, CYAN_DIM, a)
                pygame.draw.circle(surface, col, (int(x), int(y)),
                                   int(2 + 3 * a))

    # ------------------------------------------------------------------
    @staticmethod
    def _chain_rot(pose, *keys: str) -> float:
        """World rotation of a limb tip = root rot + summed joint angles."""
        return pose.root_rot + sum(
            float(pose.angles.get(k, 0.0)) for k in keys)

    # ------------------------------------------------------------------
    def render(self, surface: pygame.Surface, skeleton: RobotSkeleton,
               pose, root_pixel: Tuple[float, float], unit_px: float,
               t: float) -> Dict[str, Tuple[float, float]]:
        """Draw one frame. Returns solved joint positions (for the HUD)."""
        fx = pose.fx
        scanning = float(fx.get("scan_beam", 0.0))
        emergency = fx.get("emergency", 0.0) > 0.5

        # soft contact shadow on the ground plane
        gx, gy = int(root_pixel[0]), int(root_pixel[1] + 1.42 * unit_px)
        sh = self._shadow(int(unit_px * 0.85), int(unit_px * 0.17))
        surface.blit(sh, (gx - sh.get_width() // 2,
                          gy - sh.get_height() // 2))

        # ground glow disc
        g = self.glow(int(unit_px * 0.55), CYAN_DIM)
        surface.blit(g, (gx - g.get_width() // 2, gy - g.get_height() // 2),
                     special_flags=pygame.BLEND_ADD)

        pos = skeleton.solve(pose, root_pixel, unit_px)

        # proximal segments darker, distal segments lighter
        PROXIMAL = {"shoulder_L", "shoulder_R", "hip_L", "hip_R"}
        DISTAL = {"elbow_L", "elbow_R", "knee_L", "knee_R"}

        def bone_colors(bone) -> Tuple[tuple, tuple, tuple]:
            if emergency:
                base = RED
                edge = RED_EDGE
                light = RED_LIGHT
            elif bone.start in PROXIMAL:
                base, edge, light = METAL_MID, METAL_EDGE, METAL_LIGHT
            elif bone.start in DISTAL or bone.style == "thigh":
                base, edge, light = METAL_LIGHT, METAL_EDGE, WHITE
            else:
                base, edge, light = METAL_MID, METAL_EDGE, METAL_LIGHT
            return base, edge, light

        # legs and arms
        for bone in BONES:
            p1, p2 = pos[bone.start], pos[bone.end]
            w = int(bone.width * unit_px)
            if bone.style == "foot":
                self._boot(surface, p1, p2, unit_px)
            elif bone.style == "spine":
                continue  # torso drawn by _torso
            else:
                self._capsule(surface, p1, p2, w, *bone_colors(bone))

        self._torso(surface, pos, fx, unit_px, t)

        # mechanical joint balls
        jr = 0.065 * unit_px
        for key in ("elbow_L", "elbow_R", "knee_L", "knee_R"):
            self._joint_ball(surface, pos[key], jr)
        for key in ("hip_L", "hip_R"):
            self._joint_ball(surface, pos[key], jr * 1.15)
        for key in ("ankle_L", "ankle_R"):
            self._joint_ball(surface, pos[key], jr * 0.8)

        # shoulder pads with rim light
        for key in ("shoulder_L", "shoulder_R"):
            p = pos[key]
            pad_r = int(0.16 * unit_px)
            pygame.draw.circle(surface, METAL_EDGE,
                               (int(p[0]), int(p[1])), pad_r + 3)
            pygame.draw.circle(surface, METAL_MID,
                               (int(p[0]), int(p[1])), pad_r)
            pygame.draw.circle(surface, METAL_SHADE,
                               (int(p[0] + pad_r * 0.25),
                                int(p[1] + pad_r * 0.25)),
                               int(pad_r * 0.8))
            pygame.draw.circle(surface, METAL_LIGHT,
                               (int(p[0] - pad_r // 3),
                                int(p[1] - pad_r // 3)),
                               max(2, pad_r // 3))
            pygame.draw.circle(surface, CYAN_DIM,
                               (int(p[0]), int(p[1])), pad_r, 1)

        # articulated gripper hands
        hand_rot = {
            "hand_L": self._chain_rot(
                pose, "root", "spine", "shoulder_L", "elbow_L", "hand_L"),
            "hand_R": self._chain_rot(
                pose, "root", "spine", "shoulder_R", "elbow_R", "hand_R"),
        }
        elbow_of = {"hand_L": "elbow_L", "hand_R": "elbow_R"}
        for key in ("hand_L", "hand_R"):
            self._hand(surface, pos[elbow_of[key]], pos[key],
                       hand_rot[key],
                       thumb_sign=1 if key == "hand_L" else -1,
                       unit_px=unit_px)

        self._head(surface, pos, t, scanning, unit_px)
        self._fx(surface, pos, fx, t)
        return pos

    # ------------------------------------------------------------------
    @staticmethod
    def unit_for(window_height: int) -> float:
        return max(40.0, window_height * 0.155)
