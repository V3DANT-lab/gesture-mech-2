# Troubleshooting

## Setup

### `pip install -r requirements.txt` fails on mediapipe
MediaPipe 0.10.21 ships wheels for **Python 3.10-3.12** only. Check
`python --version`. On 3.13+ there is currently no compatible wheel — use a
3.10-3.12 interpreter (e.g. `PYTHON_BIN=python3.11 ./scripts/setup.sh`).

### `python3: command not found` / wrong version
Set `PYTHON_BIN` to the interpreter you want:
`PYTHON_BIN=/usr/bin/python3.11 ./scripts/setup.sh`.

## Camera

### `Cannot open camera device N`
1. Close other apps that may hold the camera (Zoom, OBS, browser tabs).
2. Try another index: `python main.py --list-cameras`, then `--camera 1`.
3. On Linux, check permissions: `ls -l /dev/video*` and add yourself to the
   `video` group if needed.
4. No camera at all? Everything except live tracking works in demo mode:
   `python main.py --demo`.

### Camera opens but the preview is black
Some cameras need a few seconds to warm up. If it stays black, try a lower
capture size: `--width 640 --height 480`.

### The hand skeleton shows but gestures do not fire
- Increase lighting and keep your hand 0.4-1.0 m from the camera, palm
  facing the lens.
- Adjust sensitivity: `--sensitivity 1.3` (or `+` / `-` at runtime).
- Watch the HAND TRACKING panel: the 21-landmark skeleton shows exactly
  what the classifier sees.

## Gestures

### Gestures flicker between two actions
The smoother requires 4 of the last 6 frames to agree; if it still flickers,
lower `--sensitivity` (cleaner poses required) or raise
`gesture_cooldown_s` in `config.py`.

### Movement gestures trigger while pointing
They should not — motion gestures require a flat hand. If it happens, your
middle/ring fingers may be partially extended; raise `extension_margin`
in `config.py` so half-curled fingers count as folded.

### Pinch does not trigger
Pinch the fingertip pads together close to the camera; distance is
normalized by hand size, so distance from the camera does not matter much.
If needed, raise `pinch_ratio_threshold` in `config.py`.

## Rendering

### Window opens but is black / crash on startup
Remote/headless machines have no display. Use the dummy backend for testing:
`SDL_VIDEODRIVER=dummy python main.py --demo --headless`.

### Low FPS
- `--frame-skip 1` halves vision work.
- Lower the window: `--window-w 1024 --window-h 700`.
- The vision FPS counter (top bar) reflects MediaPipe cost; the render FPS
  reflects drawing cost. Fix whichever is lower.

### ALSA / audio warnings in the console
Harmless — the app plays no sound; they come from SDL probing audio devices.

## Tests

### `python -m pytest -q` fails with `ModuleNotFoundError`
Run pytest from the project root so `tests/conftest.py` can add the project
to `sys.path`, or activate the venv first: `source .venv/bin/activate`.

## Cleaning up

Delete `.venv/` and `__pycache__/` directories to reset the environment
completely; `./scripts/setup.sh` recreates everything.
