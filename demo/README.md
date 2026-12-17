# Demo mode

`python main.py --demo` runs the complete application **without a webcam**.

A `SyntheticGestureSequencer` generates physically-plausible 21-landmark
hands (the same MediaPipe landmark layout) following a scripted gesture
sequence:

    open palm -> fist -> open palm -> index -> two fingers ->
    three fingers -> pinch -> pinch+middle -> thumb+pinky ->
    move left -> move right -> move up -> move down -> open palm

Important: the demo does **not** bypass the application architecture. The
synthetic landmarks flow through the real pipeline:

    synthetic landmarks -> feature extraction -> gesture classifier ->
    temporal smoother -> robot controller -> animation mixer ->
    robot renderer -> HUD

so every animation, every HUD panel, the terminal logs and the keyboard
controls behave exactly as in camera mode. The sequencer even simulates
brief "hand lost" gaps between steps, exercising the hand-lost handling.

The gesture table used by the demo is defined in
`core/synthetic_landmarks.py::SyntheticGestureSequencer.DEFAULT_SCRIPT` —
edit it to rehearse specific gestures.

Useful with demo mode:

```bash
python main.py --demo                       # standard run
python main.py --demo --headless            # CI / no display
python main.py --demo --duration 20         # auto-exit after 20 s
python scripts/dev_screenshots.py           # capture screenshots
python scripts/dev_smoke.py                 # drive every keyboard control
```
