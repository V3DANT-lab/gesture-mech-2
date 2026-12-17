#!/usr/bin/env python3
"""
System compatibility checker for Gesture Mech 2.0.

Verifies, in order:
  1. Python version (3.10 - 3.12)
  2. All required imports
  3. MediaPipe Hand Landmarker model load + inference on a synthetic frame
  4. pygame display backend (falls back to the dummy driver headless)
  5. Camera availability (informational - may be absent on servers)

Run with the project venv:  python scripts/check_system.py
Exit code 0 = all critical checks passed.
"""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
critical_failed = False


def check(label: str, fn, critical: bool = True):
    global critical_failed
    try:
        detail = fn()
        print(f"{OK} {label}" + (f" - {detail}" if detail else ""))
    except Exception as exc:
        if critical:
            critical_failed = True
            print(f"{FAIL} {label} - {exc}")
        else:
            print(f"{WARN} {label} - {exc}")


def check_python() -> str:
    v = sys.version_info
    if v.major != 3 or not (10 <= v.minor <= 12):
        raise RuntimeError(f"Python 3.10-3.12 required, found {v.major}.{v.minor}")
    return f"Python {v.major}.{v.minor}.{v.micro}"


def check_imports() -> str:
    import numpy
    import cv2
    import mediapipe
    import pygame

    return (f"numpy {numpy.__version__}, opencv {cv2.__version__}, "
            f"mediapipe {mediapipe.__version__}, pygame {pygame.__version__}")


def check_hand_landmarker() -> str:
    import numpy as np
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1, model_complexity=0,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    img = (np.random.rand(240, 320, 3) * 255).astype("uint8")
    hands.process(img)
    hands.close()
    return "model loaded and ran one inference (bundled model, no download needed)"


def check_pygame_display() -> str:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    pygame.init()
    pygame.display.set_mode((640, 480))
    driver = pygame.display.get_driver()
    pygame.quit()
    return f"pygame display driver: {driver}"


def check_camera() -> str:
    import cv2

    cap = cv2.VideoCapture(0)
    opened = cap.isOpened()
    cap.release()
    if not opened:
        raise RuntimeError("no camera at index 0 (demo mode still works)")
    return "camera index 0 opens"


def main() -> int:
    print("=" * 60)
    print("Gesture Mech 2.0 - system check")
    print("=" * 60)
    check("Python version", check_python)
    check("Required packages", check_imports)
    check("MediaPipe Hand Landmarker", check_hand_landmarker)
    check("pygame display", check_pygame_display)
    check("Camera (optional)", check_camera, critical=False)
    print("=" * 60)
    if critical_failed:
        print("RESULT: FAILED - fix the [FAIL] items above, then retry.")
        return 1
    print("RESULT: PASS - ready to run: python main.py --demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
