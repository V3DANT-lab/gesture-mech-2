# Architecture

This document explains how Gesture Mech 2.0 is structured, why each stage
exists, and how data flows through the system.

## Data flow

```
+-----------+    +--------+    +-----------+    +------------+
|  Camera   | -> | OpenCV | -> | MediaPipe | -> | Landmark   |
| (thread)  |    | resize |    | Hands     |    | Features   |
+-----------+    +--------+    +-----------+    +------------+
                                                     |
             +---------------------------------------+
             v
+------------+    +----------+    +-----------+    +----------+
| Gesture    | -> | Gesture  | -> | Robot     | -> | Animation|
| Classifier |    | Smoother |    | Controller|    | Mixer    |
+------------+    +----------+    +-----------+    +----------+
                                                     |
             +---------------------------------------+
             v
+-------------+    +-----------+
| Robot       | -> | HUD       |
| Renderer    |    | (pygame)  |
+-------------+    +-----------+
```

In demo mode the `Camera -> OpenCV -> MediaPipe` stages are replaced by
`SyntheticGestureSequencer` producing the same landmark arrays, so
everything downstream is identical between the two modes.

## Stages

### 1. core/camera.py — `CameraSource`
A dedicated reader thread grabs frames continuously and keeps only the
latest one. `read()` consumes it non-blocking, so render-loop hitches never
cause a growing backlog. Frames are downscaled to `camera.process_width`
(640 px default) before MediaPipe runs.

### 2. core/hand_tracker.py — `HandTracker`
Wraps MediaPipe's Hand Landmarker (`mp.solutions.hands`). The import is
lazy: demo mode and the unit tests run on machines without MediaPipe. Any
internal failure is caught, recorded and surfaced through the HUD instead of
crashing the loop. The landmark model ships inside the mediapipe wheel, so
no external model download exists or is needed.

### 3. core/landmark_features.py — `LandmarkFeatureExtractor`
Converts a `(21, 3)` landmark array into geometric features:

- finger extension (thumb via tip-vs-IP distance to the pinky MCP; other
  fingers via tip-vs-PIP distance from the wrist, with margin)
- pinch distance normalized by hand scale (wrist -> middle MCP)
- palm centroid, palm roll angle, hand scale
- landmark EMA smoothing with a large-jump bypass (0.15-frame threshold) so
  genuine repositioning does not lag

### 4. core/gesture_classifier.py — `GestureClassifier`
Deterministic rules over the features. Priority inside a frame: pinch
composites first (most specific), then finger-count gestures, then motion
gestures. Motion gestures require a flat hand (open palm / two fingers) and
a dominant movement axis, so pointing cannot cause accidental moves.

### 5. core/gesture_smoother.py — `GestureSmoother`
The temporal stability layer:

- **Confirmation window** — a raw gesture must appear >= `confirm_min_hits`
  times in the last `confirm_window_frames` before it becomes the confirmed
  gesture.
- **Cooldown / debounce** — discrete gestures cannot retrigger within
  `gesture_cooldown_s` of their last trigger.
- **Hand-lost handling** — after `lost_hand_timeout_s` without a hand the
  confirmed gesture resets to NONE and continuous movement stops.
- The monotonic clock is injectable, which makes timeout behaviour fully
  deterministic under test.

### 6. core/robot_controller.py — `RobotController`
Maps confirmed gestures to `RobotCommand`s (table in
`core.robot_controller.DEFAULT_GESTURE_MAP`, documented in GESTURES.md) and
owns the robot's logical state: current command, arena-relative position,
emergency flag, autonomous flag, one-shot confirm flag.

Priority ladder: emergency stop > continuous movement > discrete gestures >
idle. Movement commands are level-triggered (held while the gesture lasts)
and integrated in `step(dt)`; discrete commands are edge-triggered and
gated by the smoother's cooldown.

### 7. robot/ — model, animation, renderer
- `robot_model.py` defines an 18-joint tree with per-joint angle keys and
  solves forward kinematics: each joint pivots at its own position and
  rotates its whole subtree.
- `robot_animation.py` holds one pose generator per `RobotState`. All poses
  are functions of delta-time-integrated state time, use smoothstep easing
  and never exceed joint limits. The `AnimationMixer` cross-fades between
  poses over `robot.blend_time_s` (0.35 s default), so state changes never
  pop.
- `robot_renderer.py` draws the solved skeleton: metallic capsules with
  specular stripes, gradient torso with a pulsing glowing core, visor head
  with antenna, ground shadow/glow, and per-state effects (scan rings,
  deploy pulses, compile motes, confirm shockwave, emergency red-out).
  Glow surfaces are cached; no per-frame allocation beyond pygame primitives.

### 8. interface/ — HUD
`main.py` fills an `AppStatus` snapshot each frame; `HUD.draw` renders all
panels from that snapshot. The terminal only shows events that actually
happened (each pipeline stage logs through `HUD.log`), never invented text.

### 9. main.py — `GestureMechApp`
Owns the event loop: `clock.tick(target_fps)`, vision step, controller
integration, robot state mapping (including the timed CONFIRM flourish),
rendering, HUD update, keyboard handling and resource cleanup in `finally`.

## Configuration

Everything tunable lives in `config.py` as dataclasses — camera, tracking,
gesture thresholds, robot speeds, HUD, performance. CLI flags overlay the
defaults in `Config.apply_cli`. No pipeline module hardcodes magic numbers.

## Extension points

- Add a gesture: extend `Gesture`, add a rule in `GestureClassifier`, add a
  synthetic pose in `synthetic_landmarks.gesture_pose`, map it to a command
  in `DEFAULT_GESTURE_MAP`, add a test.
- Add an animation: add a pose function in `robot_animation.py`, register it
  in `POSE_FUNCS`, add a state mapping in `main._update_robot_state`.
- Add real hardware: implement a transport that consumes
  `RobotController.command` + `position` (serial/WebSocket) — the simulated
  renderer can stay as the visual twin.
