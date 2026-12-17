"""
Visual effects: background grid, scanlines, particles, status glow.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import pygame

CYAN = (64, 224, 240)
CYAN_DARK = (24, 60, 72)
PURPLE = (150, 110, 230)


class ParticleSystem:
    """Simple additive particle bursts (confirm flashes, compile motes)."""

    def __init__(self) -> None:
        self._parts: List[dict] = []

    def burst(self, pos: Tuple[float, float], color=CYAN, count: int = 18,
              speed: float = 130.0, life: float = 0.7) -> None:
        for _ in range(count):
            a = random.uniform(0, math.tau)
            v = random.uniform(0.3, 1.0) * speed
            self._parts.append({
                "x": pos[0], "y": pos[1],
                "vx": math.cos(a) * v, "vy": math.sin(a) * v,
                "life": life, "age": 0.0, "color": color,
            })

    def update(self, dt: float) -> None:
        for p in self._parts:
            p["age"] += dt
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vx"] *= 0.92
            p["vy"] *= 0.92
        self._parts = [p for p in self._parts if p["age"] < p["life"]]

    def draw(self, surface: pygame.Surface) -> None:
        for p in self._parts:
            t = 1.0 - p["age"] / p["life"]
            r = max(1, int(3 * t))
            col = tuple(int(c * t) for c in p["color"])
            pygame.draw.circle(surface, col, (int(p["x"]), int(p["y"])), r)

    def clear(self) -> None:
        self._parts.clear()


def draw_background(surface: pygame.Surface, t: float, grid: int = 56) -> None:
    """Dark gradient + subtle moving grid + vignette corners."""
    w, h = surface.get_size()
    surface.fill((4, 8, 14))
    # horizontal gradient bands
    for i in range(6):
        alpha = 6 - i
        band = pygame.Surface((w, h // 6), pygame.SRCALPHA)
        band.fill((10, 26, 40, alpha))
        surface.blit(band, (0, i * h // 6))
    # grid
    offset = (t * 8) % grid
    for x in range(-int(grid), w + grid, grid):
        pygame.draw.line(surface, CYAN_DARK, (x + offset, 0), (x + offset, h), 1)
    for y in range(0, h, grid):
        pygame.draw.line(surface, CYAN_DARK, (0, y), (w, y), 1)


def draw_scanlines(surface: pygame.Surface, alpha: int = 14) -> None:
    w, h = surface.get_size()
    lines = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(0, h, 4):
        pygame.draw.line(lines, (0, 0, 0, alpha), (0, y), (w, y), 1)
    surface.blit(lines, (0, 0))


def draw_corner_vignette(surface: pygame.Surface, color=CYAN, size: int = 26) -> None:
    w, h = surface.get_size()
    for (x1, y1, x2, y2, x3, y3) in (
        (0, 0, size, 0, 0, size),
        (w, 0, w - size, 0, w, size),
        (0, h, size, h, 0, h - size),
        (w, h, w - size, h, w, h - size),
    ):
        pygame.draw.lines(surface, color, False, [(x2, y2), (x1, y1), (x3, y3)], 2)


def draw_status_ring(surface, center, radius: int, value: float,
                     color=CYAN, width: int = 3) -> None:
    """Partial arc ring showing a 0..1 value (used for confidence)."""
    rect = pygame.Rect(0, 0, radius * 2, radius * 2)
    rect.center = (int(center[0]), int(center[1]))
    pygame.draw.arc(surface, (30, 50, 62), rect, 0, math.tau, width)
    if value > 0.003:
        pygame.draw.arc(surface, color, rect, -math.pi / 2,
                        -math.pi / 2 + value * math.tau, width)
