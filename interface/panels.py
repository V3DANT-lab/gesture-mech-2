"""
Reusable translucent HUD panels with technical corner brackets.
"""

from __future__ import annotations

import pygame

CYAN = (64, 224, 240)
CYAN_DIM = (40, 110, 130)
PANEL_BG = (8, 16, 26)
PURPLE = (150, 110, 230)


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, title: str = "",
               font: pygame.font.Font = None, accent=CYAN,
               alpha: int = 170) -> pygame.Rect:
    """Draw a translucent panel; returns the content rect below the header."""
    bg = pygame.Surface(rect.size, pygame.SRCALPHA)
    bg.fill((*PANEL_BG, alpha))
    surface.blit(bg, rect.topleft)
    pygame.draw.rect(surface, accent, rect, 1, border_radius=3)

    # corner brackets
    b = 10
    cx, cy, cw, ch = rect.topleft[0], rect.topleft[1], rect.width, rect.height
    for (x1, y1, x2, y2) in (
        (cx, cy, cx + b, cy), (cx, cy, cx, cy + b),
        (cx + cw - b, cy, cx + cw, cy), (cx + cw, cy, cx + cw, cy + b),
        (cx, cy + ch - b, cx, cy + ch), (cx, cy + ch, cx + b, cy + ch),
        (cx + cw - b, cy + ch, cx + cw, cy + ch),
        (cx + cw, cy + ch - b, cx + cw, cy + ch),
    ):
        pygame.draw.line(surface, accent, (x1, y1), (x2, y2), 2)

    content = rect.inflate(-16, -12)
    if title and font:
        header = pygame.Rect(rect.x, rect.y, rect.width, 24)
        hb = pygame.Surface(header.size, pygame.SRCALPHA)
        hb.fill((*accent, 40))
        surface.blit(hb, header.topleft)
        surface.blit(font.render(title, True, accent), (rect.x + 8, rect.y + 5))
        content = pygame.Rect(rect.x + 8, rect.y + 28, rect.width - 16, rect.height - 34)
    elif title:
        content = rect.inflate(-12, -24)
    return content


def draw_bar(surface: pygame.Surface, rect: pygame.Rect, value: float,
             color=CYAN, bg=(30, 44, 56)) -> None:
    """Horizontal progress bar, value in 0..1."""
    pygame.draw.rect(surface, bg, rect, border_radius=2)
    w = max(0, min(1.0, value)) * rect.width
    if w >= 1:
        pygame.draw.rect(surface, color, pygame.Rect(rect.x, rect.y, int(w), rect.height),
                         border_radius=2)
    pygame.draw.rect(surface, color, rect, 1, border_radius=2)


def draw_label_value(surface, font, label, value, pos, color=CYAN,
                     label_color=(140, 180, 200)) -> int:
    """Render 'LABEL   value' line; returns the y for the next line."""
    lf = font.render(label, True, label_color)
    vf = font.render(value, True, color)
    surface.blit(lf, pos)
    surface.blit(vf, (pos[0] + 130, pos[1]))
    return pos[1] + lf.get_height() + 4
