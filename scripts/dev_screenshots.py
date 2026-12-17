#!/usr/bin/env python3
"""
Development utility: run demo mode headless and capture screenshots at
set times. Used to verify rendering without a display or webcam.

    python scripts/dev_screenshots.py [output_dir]

Screenshots land in assets/screenshots/ (or the given directory).
"""

import os
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pygame  # noqa: E402

from main import GestureMechApp, parse_args  # noqa: E402


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        PROJECT_ROOT, "assets", "screenshots")
    args = parse_args(["--demo", "--headless"])
    args.duration = 20.0
    app = GestureMechApp(args)
    app.screenshot_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)

    def shooter():
        # capture different scripted gestures over the 20s run
        for delay in (5.5, 11.0, 16.5):
            time.sleep(delay)
            try:
                pygame.event.post(pygame.event.Event(
                    pygame.KEYDOWN, key=pygame.K_s, unicode="s", mod=0))
            except Exception as exc:
                print("post failed:", exc)

    threading.Thread(target=shooter, daemon=True).start()
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
