# 🤖 Gesture Mech 2.0

**AI-powered hand gesture robot control.** A real-time computer-vision application that reads your hand through a webcam, recognizes gestures with MediaPipe, and drives an animated mechanical humanoid inside a JARVIS-style control HUD.

> The robot is **fully simulated**. Nothing in this project connects to or controls physical hardware.

<p align="center">
  <img src="assets/screenshots/gesture_mech_20261217_075142.png" alt="Gesture Mech 2.0 — robot deploying over the live camera feed" width="720"/>
</p>

<p align="center">
  <b>Hand tracking → gesture recognition → articulated robot → HUD feedback</b>
</p>

---

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/MediaPipe-0.10.21-000000" />
  <img src="https://img.shields.io/badge/OpenCV-4.11.0-contrib-5C3EE8" />
  <img src="https://img.shields.io/badge/pygame-2.6.1-FFD93D" />
  <img src="https://img.shields.io/badge/NumPy-1.26.4-013243?logo=numpy" />
  <img src="https://img.shields.io/badge/pytest-8.3.3-0A9EDC?logo=pytest" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Webcam--free%20demo-blue" />
  <img src="https://img.shields.io/badge/Simulated--only-no%20hardware-gray" />
</p>

---

## 👁️ Visual preview

<p align="center">
  <img src="assets/screenshots/gesture_mech_20261217_075131.png" alt="Push-ups gesture (fist)" width="340"/>
  <img src="assets/screenshots/gesture_mech_20261217_075142.png" alt="Deploying gesture (three fingers)" width="340"/>
  <img src="assets/screenshots/gesture_mech_20261217_134153.png" alt="Idle pose over camera feed" width="340"/>
</p>

<p align="center">
  <b>Left to right:</b> push-ups (fist) · deploying (three fingers) · idle over live camera feed.
  <br/>
  Screenshots captured from the real demo mode via <code>scripts/dev_screenshots.py</code>.
</p>

---

## About the project

Gesture Mech 2.0 lets you control a simulated mechanical robot with your bare hands. A webcam feed is processed frame-by-frame: MediaPipe extracts 21 hand landmarks, a rule-based classifier plus a temporal smoothing layer turns them into confirmed gestures, and those gestures drive an 18-joint articulated robot rendered with pygame inside a cinematic HUD.

The robot hovers over your live camera feed, and marionette-style control strings tie your palm (red) and fingertips (yellow) to the robot's joints. A webcam-free **demo mode** runs the exact same pipeline with synthetic landmarks, so you can try everything without a camera.

Inspired by [tubakhxn/robocontrolbyhands](https://github.com/tubakhxn/robocontrolbyhands) and rebuilt from the ground up as an independent, modular implementation.

---

## Features

All features below are implemented and verified by the test suite.

- **Real-time hand tracking** — 21-landmark MediaPipe Hand Landmarker, CPU only, lazy import so demo/tests run without MediaPipe.
- **12 gesture mappings** — fist, index point, open palm, two/three fingers, thumb+pinky, pinch, pinch+middle, and four directional palm movements.
- **Temporal stability layer** — consecutive-frame confirmation, per-gesture cooldown, debouncing, hand-lost handling, configurable sensitivity.
- **Procedural articulated robot** — 18 joints with forward kinematics, metallic capsule rendering, glowing core, visor head, state-driven effects.
- **8 animation behaviours** — idle, running, push-ups, scanning, deploying, compiling, autonomous cycle, directional movement — with cross-fade blending.
- **Cinematic HUD** — top status bar, hand-tracking panel with live skeleton, gesture recognition panel, robot telemetry, finger activity channels, live system terminal, keyboard shortcut strip.
- **Marionette overlay** — red/yellow landmarks and control strings tying your hand to the robot joints.
- **Webcam-free demo mode** — synthetic hand landmarks flowing through the real pipeline.
- **Threaded camera capture** — downscaled processing, frame skipping, measured (not claimed) FPS counters.
- **Automated test suite** — 63 pytest tests covering features, gestures, smoothing, control, and an end-to-end demo run.

### Gesture → robot action

| Gesture | How to perform it | Robot action |
|---------|-------------------|--------------|
| Closed fist | Close all fingers | Push-ups |
| Index finger | Index only extended | Running |
| Open palm | Open hand, fingers spread | Idle / Standby |
| Two fingers | Index + middle (V sign) | Scanning |
| Three fingers | Index + middle + ring | Deploying |
| Thumb + pinky | "Call me" sign | Autonomous mode |
| Thumb-index pinch | Touch thumb tip to index tip | Select / Confirm |
| Pinch + middle | Pinch while middle finger up | Compiling |
| Palm left / right / up / down | Open palm or V sign, sweep ~1.6 hand-sizes | Move robot in that direction |

Full definitions: [docs/GESTURES.md](docs/GESTURES.md).

---

## Technology stack

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python%203.10-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/Vision-MediaPipe%200.10.21-black" />
  <img src="https://img.shields.io/badge/Imaging-OpenCV%20contrib-5C3EE8" />
  <img src="https://img.shields.io/badge/Rendering-pygame%202.6-FFD93D" />
  <img src="https://img.shields.io/badge/Math-NumPy%201.26-black" />
  <img src="https://img.shields.io/badge/Tests-pytest-blue" />
</p>

| Layer | Technology | Role |
|-------|------------|------|
| Language | Python 3.10 – 3.12 (tested on 3.12) | Application logic |
| Vision | MediaPipe 0.10.21 (Hand Landmarker) | 21-hand-landmark detection |
| Imaging | OpenCV (`opencv-contrib-python`) | Camera capture, frame resize, color conversion |
| Rendering | pygame 2.6 | Procedural 2D robot + HUD (no image assets) |
| Math | NumPy 1.26 | Landmark geometry and feature math |
| Testing | pytest | 63-test automated suite |

MediaPipe ships the hand-landmark model inside the wheel — **no model download is required**. `scripts/check_system.py` verifies the landmarker loads and runs one inference.

---

## How it works

```
WEBCAM -> OPENCV -> MEDIAPIPE -> 21 LANDMARKS -> FEATURE EXTRACTION ->
GESTURE CLASSIFIER -> TEMPORAL SMOOTHER -> ROBOT CONTROLLER ->
ANIMATION MIXER -> ROBOT RENDERER -> HUD FEEDBACK
```

In demo mode the `webcam → OpenCV → MediaPipe` stages are replaced by a `SyntheticGestureSequencer` producing the same landmark arrays, so everything downstream is identical between camera and demo modes.

### Pipeline stages

1. **Camera source** (`core/camera.py`) — a dedicated reader thread grabs frames continuously and serves the latest one non-blocking, so render-loop hitches never cause a backlog. Frames are downscaled before MediaPipe runs.
2. **Hand tracker** (`core/hand_tracker.py`) — wraps MediaPipe's Hand Landmarker. Failures are caught and surfaced through the HUD instead of crashing the loop.
3. **Landmark features** (`core/landmark_features.py`) — converts the `(21, 3)` landmark array into finger-extension, pinch-distance, palm-centroid, roll-angle, and hand-scale features, with EMA smoothing.
4. **Gesture classifier** (`core/gesture_classifier.py`) — deterministic rules over the features. Pinch composites first, then finger-count gestures, then motion gestures (flat hand + dominant axis only).
5. **Gesture smoother** (`core/gesture_smoother.py`) — confirmation window (≥ 4 hits in 6 frames), cooldown debounce, hand-lost handling.
6. **Robot controller** (`core/robot_controller.py`) — maps confirmed gestures to commands; owns emergency stop, autonomous flag, position, and priority ladder.
7. **Robot model / animation / renderer** (`robot/`) — 18-joint forward-kinematics skeleton, per-state pose generators with smoothstep easing, cross-fade mixing, metallic capsule rendering with glow and effects.
8. **HUD** (`interface/hud.py`) — renders all panels from an `AppStatus` snapshot filled each frame by `main.py`.

Everything tunable lives in `config.py` as dataclasses (camera, tracking, gesture thresholds, robot speeds, HUD, performance). CLI flags overlay the defaults. No pipeline module hardcodes magic numbers.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Project structure

```
gesture-mech-2/
├── main.py                  # application, CLI, event loop, keyboard control
├── config.py                # every tunable threshold in one place
├── requirements.txt         # pinned, tested dependencies
├── run.sh                   # root launcher (runs inside project venv)
├── .env.example             # optional environment overrides (placeholders)
├── LICENSE                  # MIT
├── README.md
├── core/                    # vision pipeline
│   ├── camera.py            # threaded webcam source
│   ├── hand_tracker.py      # MediaPipe wrapper (lazy import)
│   ├── landmark_features.py # 21-landmark geometry → features
│   ├── gesture_classifier.py# rule-based gesture recognition
│   ├── gesture_smoother.py  # confirmation window, cooldown, hand-lost logic
│   ├── robot_controller.py  # gesture → command mapping, movement, priorities
│   └── synthetic_landmarks.py# procedural hands (demo + tests)
├── robot/                   # simulated robot
│   ├── robot_model.py       # joint tree + forward kinematics
│   ├── robot_animation.py   # pose generators, easing, cross-fade mixer
│   ├── robot_renderer.py    # metallic capsules, glow, visor, effects
│   └── robot_states.py      # state enum, pose dataclass
├── interface/               # HUD (pygame)
│   ├── hud.py               # layout + all HUD components
│   ├── puppet.py            # red/yellow landmarks + marionette strings
│   ├── panels.py            # translucent panels, bars
│   ├── effects.py           # grid, scanlines, particles, rings
│   └── typography.py        # font discovery and caching
├── scripts/                 # setup.sh, run.sh, check_system.py, dev tools
├── tests/                   # pytest suite (63 tests)
├── docs/                    # ARCHITECTURE.md, GESTURES.md, TROUBLESHOOTING.md
└── assets/screenshots/      # real captures from demo mode
```

---

## Installation and setup

### Prerequisites

- Python 3.10, 3.11, or 3.12 (MediaPipe 0.10.21 ships wheels for these versions only)
- A webcam (optional — demo mode runs without one)

### Linux / macOS — one command

```bash
chmod +x scripts/setup.sh scripts/run.sh
./scripts/setup.sh
```

### Manual (any platform)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_system.py
```

Setup scripts never install anything globally — everything lives in `.venv/`.

### Windows

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\check_system.py
python main.py --demo
```

---

## Environment variables

The application works with zero configuration. Optional overrides (all placeholders — set only if you want to change defaults):

| Variable | Section | Example | Purpose |
|----------|---------|---------|---------|
| `GESTURE_MECH_CAMERA` | camera | `0` | Webcam device index (same as `--camera`) |
| `GESTURE_MECH_WIDTH` | camera | `1280` | Requested capture width (px) |
| `GESTURE_MECH_HEIGHT` | camera | `720` | Requested capture height (px) |
| `GESTURE_MECH_SENSITIVITY` | gesture | `1.0` | Gesture sensitivity multiplier (higher = easier trigger) |

Copy `.env.example` to `.env` and uncomment a line to use it. The project has **no secrets** and no API keys are required.

See `.env.example` for the commented template.

---

## Usage

```bash
# webcam-free demo (synthetic hand, exercises the real pipeline) — recommended first run
python main.py --demo

# live webcam control
python main.py --camera 0
python main.py --camera 1

# probe available cameras
python main.py --list-cameras

# useful options
python main.py --camera 0 --width 1280 --height 720 \
               --sensitivity 1.2 --speed 1.0 --fullscreen
```

Common flags: `--demo` · `--camera N` · `--list-cameras` · `--width/--height` · `--window-w/--window-h` · `--sensitivity` · `--speed` · `--process-width PX` · `--fast-tracking` · `--frame-skip N` · `--no-hud` · `--fullscreen` · `--headless` · `--duration SEC` · `--screenshot-dir DIR`.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| Q / ESC | Exit |
| SPACE | Pause / resume simulation |
| H | Toggle hand landmark overlay |
| A | Toggle autonomous mode |
| S | Save screenshot (`assets/screenshots/`) |
| F | Toggle fullscreen |
| R | Reset robot |
| M | Toggle manual mode |
| T | Start / stop tracking |
| X | Emergency simulation stop |
| + / - | Gesture sensitivity |
| [ / ] | Robot animation speed |

Manual mode keys: `W/A/S/D` move the robot, `1-6` trigger running, push-ups, scanning, deploying, compiling, autonomous.

---

## Performance notes

- Rendering and gesture processing are separate stages; camera capture runs on a reader thread and the render loop never blocks on frame capture.
- Camera frames are downscaled before MediaPipe (tunable via `--process-width`; `--fast-tracking` uses the lite model + smaller frames for weak CPUs).
- `--frame-skip N` processes every (N+1)-th camera frame for slow machines.
- The HUD shows **measured** render and vision FPS — the numbers you see are the numbers your machine produces. On the reference headless CI container (CPU-only) the demo measured ~60 FPS render and ~60 FPS vision; real results depend on your hardware.

---

## Testing

```bash
python -m pytest -q
```

63 tests cover landmark feature extraction, every gesture mapping, motion classification, the temporal smoother (confirmation, cooldown, hand-lost), controller priorities, movement integration, emergency stop, and a full end-to-end run of the demo script through the real pipeline.

---

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Quick hits:

- **Camera fails to open** — close other apps using it, try `--camera 1`, or run `--list-cameras`. No webcam? Use `--demo`.
- **Gestures flicker** — lower `--sensitivity`; the smoother already requires 4+ consecutive frames before confirming.
- **MediaPipe will not install** — it ships wheels for Python 3.10–3.12 only; check `python --version`.
- **No audio device warnings (ALSA)** — harmless; the app has no sound.

---

## Known limitations

- Single-hand tracking (the first detected hand drives control).
- Simulated robot only — no serial/OSC/robot-hardware output.
- Rule-based classifier: extreme camera angles or very fast motion can confuse finger-count gestures; the smoothing layer suppresses most noise.
- Movement gestures are relative (palm velocity), not absolute position.

---

## Roadmap

Genuinely planned improvements (not yet implemented):

- Two-hand operation (left hand selects, right hand steers)
- On-device gesture model (e.g. a small LSTM over landmark sequences)
- Export robot state over WebSocket for external 3D renderers
- Real hardware bridge (Arduino / Raspberry Pi / ESP32) behind the same `RobotController` interface

---

## Contributing

Contributions are welcome. To contribute:

1. Fork the repository and create a feature branch from `main`.
2. Install the pinned dependencies (`pip install -r requirements.txt`).
3. Make your change, add or update tests, and run `python -m pytest -q`.
4. Ensure the project still runs in demo mode (`python main.py --demo`).
5. Open a pull request describing the change and why it's useful.

Please keep changes modular and avoid hardcoding magic numbers — add tunables to `config.py`.

---

## License and acknowledgements

Distributed under the **MIT License**. See [LICENSE](LICENSE).

**Acknowledgements**

- [tubakhxn/robocontrolbyhands](https://github.com/tubakhxn/robocontrolbyhands) — original inspiration
- Google MediaPipe team — Hand Landmarker
- The pygame community

---

<p align="center">
  <b>Gesture Mech 2.0</b> — control a robot with your hands. Simulated, open-source, MIT-licensed.
</p>

<p align="center">
  <a href="#readme">Back to top</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/GESTURES.md">Gesture reference</a> ·
  <a href="docs/TROUBLESHOOTING.md">Troubleshooting</a>
</p>
