# Gesture Reference

All gestures are classified per-frame from the 21 MediaPipe landmarks and
must survive the temporal confirmation window (>= 4 hits in the last 6
frames by default) before they drive the robot.

## Gesture -> command table

| Gesture | How to perform it | Robot action | Command |
| --- | --- | --- | --- |
| `FIST` | Close all fingers | Push-ups | `PUSHUPS` |
| `INDEX_POINT` | Index only extended | Running | `RUNNING` |
| `OPEN_PALM` | Open hand, fingers spread | Idle / Standby | `IDLE` |
| `TWO_FINGERS` | Index + middle (V sign) | Scanning | `SCANNING` |
| `THREE_FINGERS` | Index + middle + ring | Deploying | `DEPLOYING` |
| `THUMB_PINKY` | Thumb + pinky ("call me") | Autonomous mode | `AUTONOMOUS` |
| `PINCH` | Touch thumb tip to index tip | Select / Confirm | `CONFIRM` |
| `PINCH_MIDDLE` | Pinch while middle finger is up | Compiling | `COMPILING` |
| `MOVE_LEFT/RIGHT/UP/DOWN` | Open palm (or V sign), sweep at least ~1.6 hand-sizes within ~0.4 s | Move robot | `MOVE_*` |

## Recognition rules

- **Finger extension** — index..pinky count as extended when the fingertip
  is > 1.12x farther from the wrist than the PIP joint. The thumb uses
  tip-vs-IP distance to the pinky MCP with the same margin.
- **Pinch** — thumb-index tip distance < 0.55x hand scale (hand scale =
  wrist -> middle-MCP distance, so the rule is distance-invariant).
- **Movement** — palm velocity over the recent history; the dominant axis
  must win by 1.3x, so diagonal motion does not jitter between directions.
- **Priority inside a frame** — pinch composites > finger counts > motion.
  Motion only applies with a flat hand.
- **Priority across frames** — continuous movement beats discrete commands;
  emergency stop (X key) beats everything.

## Stability guarantees

- A new gesture needs `confirm_min_hits` consecutive-window hits
  (default 4 of 6 frames).
- Discrete commands cannot re-fire within `gesture_cooldown_s` (1.2 s) —
  holding a fist will not machine-gun push-ups restarts.
- When the hand disappears for > `lost_hand_timeout_s` (0.5 s), the confirmed
  gesture resets, movement stops, and the robot falls back to its current
  state until a fresh gesture is confirmed.
- `+` / `-` keys scale all thresholds (`sensitivity`): higher values make
  gestures easier to trigger, lower values demand cleaner poses.

## Tuning checklist

| Symptom | Adjustment |
| --- | --- |
| Pinch triggers accidentally | Lower `pinch_ratio_threshold` (needs a tighter pinch) |
| Fingers flicker between counts | Raise `extension_margin` (e.g. 1.2) so half-curled fingers count as folded |
| Movement too eager | Raise `move_activation_ratio` |
| Commands fire too slowly | Lower `confirm_min_hits` / `confirm_window_frames` |
| Re-trigger spam | Raise `gesture_cooldown_s` |

All values live in `config.py` under `GestureConfig`; nothing is hardcoded
in the pipeline modules.
