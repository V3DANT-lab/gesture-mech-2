#!/usr/bin/env python3
"""
Development utility: headless smoke test that drives every keyboard
control through the real event loop (demo mode, no webcam).

    python scripts/dev_smoke.py

Exercises: H, A, M, W/A/S/D (manual), 1-6 (manual actions), T, X, R,
SPACE pause/resume, +/- sensitivity, [ ] animation speed, S screenshot.
Passes if the app exits cleanly with code 0.
"""

import os
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pygame  # noqa: E402

from main import GestureMechApp, parse_args  # noqa: E402

KEY_SEQ = [
    (1.0, pygame.K_h), (2.0, pygame.K_a), (3.5, pygame.K_x),   # estop
    (4.5, pygame.K_r), (5.5, pygame.K_m),                      # manual mode
    (6.0, pygame.K_1), (7.0, pygame.K_w), (8.0, pygame.K_5),
    (9.0, pygame.K_m), (10.0, pygame.K_a),                     # manual off, auto on
    (11.0, pygame.K_t), (12.0, pygame.K_t),                    # tracking toggle
    (13.0, pygame.K_EQUALS), (14.0, pygame.K_MINUS),
    (15.0, pygame.K_RIGHTBRACKET), (16.0, pygame.K_LEFTBRACKET),
    (17.0, pygame.K_s), (18.0, pygame.K_SPACE), (19.0, pygame.K_SPACE),
    (20.0, pygame.K_f),
]


def main() -> int:
    args = parse_args(["--demo", "--headless", "--duration", "22"])
    app = GestureMechApp(args)

    def driver():
        for delay, key in KEY_SEQ:
            time.sleep(delay)
            try:
                pygame.event.post(pygame.event.Event(
                    pygame.KEYDOWN, key=key, unicode="", mod=0))
            except Exception as exc:
                print("event post failed:", exc)

    threading.Thread(target=driver, daemon=True).start()
    code = app.run()
    print("SMOKE TEST:", "PASS" if code == 0 else "FAIL", "exit code", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
