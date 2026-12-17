# GESTURE MECH 2.0

**AI-powered hand gesture robot control system** — a real-time computer-vision
application that reads your hand through a webcam, recognizes 12 gestures
with MediaPipe, and drives an animated mechanical humanoid robot inside a
JARVIS-style control HUD.

> The robot is **fully simulated**. Nothing in this project connects to or
> controls physical hardware.

Inspired by [tubakhxn/robocontrolbyhands](https://github.com/tubakhxn/robocontrolbyhands)
and rebuilt from the ground up as an independent, modular implementation with
temporal gesture smoothing, delta-time articulated animation, a configurable
architecture and an automated test suite.

![Demo screenshot](assets/screenshots/gesture_mech_20261217_075142.png)

---

## Features

- Real-time 21-landmark hand tracking (MediaPipe Hand Landmarker, CPU only)
- 12 gesture mappings: fist, index point, open palm, 2/3 fingers, thumb+pinky,
  pinch, pinch+middle, and 4 directional palm movements
- Temporal stability layer: consecutive-frame confirmation, per-gesture
  cooldown, debouncing, hand-lost handling, configurable sensitivity
- Procedural articulated robot (18 joints, forward kinematics) with metallic
  capsule rendering, glowing core, visor head and state-driven effects
- 8 animation behaviours (idle, running, push-ups, scanning, deploying,
  compiling, autonomous cycle, directional movement) with cross-fade blending
- Cinematic HUD: top status bar, hand tracking panel with live skeleton,
  gesture recognition panel, robot telemetry, finger activity channels,
  live system terminal, keyboard shortcut strip
- Webcam-free demo mode driven by synthetic landmarks through the *real*
  pipeline
- Threaded camera capture, downscaled processing, frame skipping and measured
  (not claimed) FPS counters

## Pipeline

```
WEBCAM -> OPENCV -> MEDIAPIPE -> 21 LANDMARKS -> FEATURE EXTRACTION ->
GESTURE CLASSIFIER -> TEMPORAL SMOOTHER -> ROBOT CONTROLLER ->
ANIMATION MIXER -> ROBOT RENDERER -> HUD FEEDBACK
```

## Screenshots

| Push-ups (fist) | Deploying (three fingers) |
| --- | --- |
| ![Push-ups](assets/screenshots/gesture_mech_20261217_075131.png) | ![Deploying](assets/screenshots/gesture_mech_20261217_075142.png) |

Screenshots were captured from the actual demo mode (`scripts/dev_screenshots.py`).

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10 - 3.12 (tested on 3.12) |
| Vision | MediaPipe 0.10.21 (Hand Landmarker, model bundled in the wheel) |
| Imaging | OpenCV (opencv-contrib-python) |
| Rendering | pygame 2.6 (procedural 2D, no image assets) |
| Math | NumPy 1.26 |
| Tests | pytest |

MediaPipe ships the hand-landmark model inside the wheel — **no model file
download is required**. `scripts/check_system.py` verifies the landmarker
loads and runs one inference.

## Gesture mapping

| Gesture | Robot action |
| --- | --- |
| Closed fist | Push-ups |
| Index finger | Running |
| Open palm | Idle / Standby |
| Two fingers | Scanning |
| Three fingers | Deploying |
| Thumb + pinky | Autonomous mode |
| Thumb-index pinch | Select / Confirm |
| Pinch + middle finger | Compiling |
| Palm movement left / right / up / down | Move robot in that direction |

Full definitions: [docs/GESTURES.md](docs/GESTURES.md).

## Installation

### Linux / macOS (one command)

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

## Usage

```bash
# webcam-free demo (synthetic hand, exercises the real pipeline)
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

## Keyboard shortcuts

| Key | Action |
| --- | --- |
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

Manual mode keys: `W/A/S/D` move the robot, `1-6` trigger running,
push-ups, scanning, deploying, compiling, autonomous.

## Performance notes

- Rendering and gesture processing are separate stages; camera capture runs
  on a reader thread and the render loop never blocks on `cap.read()`.
- Camera frames are downscaled to 640 px width before MediaPipe.
- `--frame-skip N` processes every (N+1)-th camera frame for slow machines.
- The HUD shows **measured** render and vision FPS - the numbers you see are
  the numbers your machine produces. On the reference test machine
  (headless CI container, CPU-only) the demo measured ~60 FPS render and
  ~60 FPS vision; real results depend on your hardware.

## Architecture

```
gesture-mech-2/
├── main.py                  application, CLI, event loop, keyboard control
├── config.py                every tunable threshold in one place
├── core/
│   ├── camera.py            threaded webcam source
│   ├── hand_tracker.py      MediaPipe wrapper (lazy import)
│   ├── landmark_features.py 21-landmark geometry -> features
│   ├── gesture_classifier.py rule-based gesture recognition
│   ├── gesture_smoother.py  confirmation window, cooldown, hand-lost logic
│   ├── robot_controller.py  gesture -> command mapping, movement, priorities
│   └── synthetic_landmarks.py procedural hands (demo + tests)
├── robot/
│   ├── robot_model.py       joint tree + forward kinematics
│   ├── robot_animation.py   pose generators, easing, cross-fade mixer
│   ├── robot_renderer.py    metallic capsules, glow, visor, effects
│   └── robot_states.py      state enum, pose dataclass
├── interface/
│   ├── hud.py               layout + all HUD components
│   ├── panels.py            translucent panels, bars
│   ├── effects.py           grid, scanlines, particles, rings
│   └── typography.py        font discovery and caching
├── tests/                   pytest suite (63 tests)
├── scripts/                 setup.sh, run.sh, check_system.py, dev tools
└── docs/                    ARCHITECTURE.md, GESTURES.md, TROUBLESHOOTING.md
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testing

```bash
python -m pytest -q
```

63 tests cover landmark feature extraction, every gesture mapping, motion
classification, the temporal smoother (confirmation, cooldown, hand-lost),
controller priorities, movement integration, emergency stop and a full
end-to-end run of the demo script through the real pipeline.

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Quick hits:

- **Camera fails to open** — close other apps using it, try `--camera 1`,
  or run `--list-cameras`. No webcam? Use `--demo`.
- **Gestures flicker** — lower `--sensitivity`; the smoother already
  requires 4+ consecutive frames before confirming.
- **MediaPipe will not install** — it ships wheels for Python 3.10-3.12
  only; check `python --version`.
- **No audio device warnings (ALSA)** — harmless; the app has no sound.

## Known limitations

- Single-hand tracking (the first detected hand drives control).
- Simulated robot only — no serial/OSC/robot hardware output.
- Rule-based classifier: extreme camera angles or very fast motion can
  confuse finger-count gestures; the smoothing layer suppresses most noise.
- Movement gestures are relative (palm velocity), not absolute position.

## Future improvements

- Two-hand operation (left hand selects, right hand steers)
- On-device gesture model (e.g. a small LSTM over landmark sequences)
- Export robot state over WebSocket for external 3D renderers
- Real hardware bridge (Arduino / Raspberry Pi / ESP32) behind the same
  `RobotController` interface

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

- [tubakhxn/robocontrolbyhands](https://github.com/tubakhxn/robocontrolbyhands) — original inspiration
- Google MediaPipe team — Hand Landmarker
- The pygame community
