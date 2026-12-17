"""
Font management.

Order of preference:
  1. TTF files dropped into ``assets/fonts/`` (e.g. Orbitron-Regular.ttf)
  2. Known techy system fonts via pygame.font.SysFont
  3. pygame's bundled freesansbold (always available)

All sizes are cached. No font download happens at runtime.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import pygame


class FontManager:
    def __init__(self, config) -> None:
        self.config = config
        self._cache: Dict[Tuple[str, int, bool], pygame.font.Font] = {}
        self._primary_path: Optional[str] = self._find_asset_font()
        self._sysname = self._find_system_font()
        pygame.font.init()

    # ------------------------------------------------------------------
    def _find_asset_font(self) -> Optional[str]:
        fonts_dir = os.path.join(self.config.project_root, "assets", "fonts")
        if not os.path.isdir(fonts_dir):
            return None
        for name in sorted(os.listdir(fonts_dir)):
            if name.lower().endswith((".ttf", ".otf")):
                return os.path.join(fonts_dir, name)
        return None

    # ------------------------------------------------------------------
    def _find_system_font(self) -> Optional[str]:
        try:
            names = list(self.config.hud.font_candidates)
            match = pygame.font.match_font(",".join(names))
            return match
        except Exception:
            return None

    # ------------------------------------------------------------------
    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = ("primary", size, bold)
        font = self._cache.get(key)
        if font is None:
            try:
                if self._primary_path:
                    font = pygame.font.Font(self._primary_path, size)
                    font.set_bold(bold)
                elif self._sysname:
                    font = pygame.font.SysFont(self._sysname, size, bold=bold)
                else:
                    font = pygame.font.Font(None, int(size * 1.35))
                    font.set_bold(bold)
            except Exception:
                font = pygame.font.Font(None, int(size * 1.35))
                font.set_bold(bold)
            self._cache[key] = font
        return font

    # ------------------------------------------------------------------
    @property
    def font_name(self) -> str:
        if self._primary_path:
            return os.path.basename(self._primary_path)
        if self._sysname:
            return os.path.basename(self._sysname)
        return "freesansbold (built-in)"
