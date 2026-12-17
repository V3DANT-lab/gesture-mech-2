"""
Gesture Mech 2.0 - Central configuration.

Every tunable threshold lives here. Nothing in the pipeline hardcodes
magic numbers; modules receive a ``Config`` instance at construction time.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field


def _project_root() -> str:
    """Directory that contains this config.py (no hardcoded absolute paths)."""
    return os.path.dirname(os.path.abspath(__file__))


@dataclass
class CameraConfig:
    """Webcam settings. Applies only in live-camera mode."""

    device_index: int = 0
    width: int = 1280            # requested capture width (px)
    height: int = 720            # requested capture height (px)
    process_width: int = 960     # frames are downscaled to this width before MediaPipe
    mirror: bool = True          # mirror the preview (natural selfie view)
    reconnect_delay_s: float = 2.0


@dataclass
class TrackingConfig:
    """MediaPipe hand-tracking settings."""

    max_num_hands: int = 1
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5
    model_complexity: int = 1            # 1 = full model, more accurate on CPU
    # Exponential smoothing factor applied to raw landmarks (0..1).
    # Higher = snappier, lower = smoother with more latency.
    landmark_smooth_alpha: float = 0.35
    # Per-landmark deadzone (normalized units): motion smaller than this is
    # treated as sensor jitter and not applied to the smoothed landmarks.
    landmark_deadzone: float = 0.0015
    # Number of seconds a hand may disappear before the tracker reports LOST.
    lost_hand_timeout_s: float = 0.5


@dataclass
class GestureConfig:
    """Gesture classification + temporal confirmation thresholds."""

    # Pinch is active when thumb-index tip distance / hand scale < threshold.
    pinch_ratio_threshold: float = 0.55
    # A finger counts as extended when tip->wrist distance exceeds
    # pip->wrist distance by this relative margin.
    extension_margin: float = 1.12
    # Thumb uses a different test (tip vs IP distance to pinky MCP).
    thumb_extension_margin: float = 1.12
    # Movement detection: palm displacement as a fraction of hand scale.
    move_activation_ratio: float = 1.6
    move_axis_dominance: float = 1.3      # horizontal/vertical split ratio
    # Temporal confirmation: a raw gesture must be seen this many frames
    # inside the confirmation window before it becomes the confirmed gesture.
    confirm_window_frames: int = 6
    confirm_min_hits: int = 4
    # After a discrete command fires, the same gesture cannot retrigger
    # for this many seconds (debounce).
    gesture_cooldown_s: float = 1.2
    # Minimum confidence (0..1) required to accept a gesture.
    min_confidence: float = 0.55
    # Sensitivity multiplier wired to the +/- keys (scales thresholds).
    sensitivity: float = 1.0


@dataclass
class RobotConfig:
    """Robot simulation + animation settings."""

    move_speed: float = 220.0            # px/s while a MOVE command is held
    move_bounds_margin: int = 90         # keep the robot this far from panel edges
    animation_speed: float = 1.0         # global time multiplier ([ ] keys)
    blend_time_s: float = 0.35           # cross-fade between animation states
    rest_position: tuple = (0.0, 0.0)    # arena-relative (0..1), overridden at runtime
    robot_scale: float = 1.15


@dataclass
class HUDConfig:
    """HUD appearance and behaviour."""

    window_width: int = 1440
    window_height: int = 860
    fps_history_s: float = 2.0
    terminal_max_lines: int = 9
    show_landmarks: bool = True
    show_hud: bool = True
    font_candidates: tuple = (
        "orbitron", "rajdhani", "sharetechmono", "consolas",
        "dejavusansmono", "dejavusans", "couriernew", "arial",
    )


@dataclass
class PerformanceConfig:
    """Rendering / loop performance settings."""

    target_fps: int = 60                 # pygame clock cap (vision runs on its own cadence)
    frame_skip: int = 0                  # process every N+1-th vision frame
    measure_fps_window: float = 1.0      # seconds between FPS reports
    headless: bool = False               # set automatically by --demo --headless


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    hud: HUDConfig = field(default_factory=HUDConfig)
    perf: PerformanceConfig = field(default_factory=PerformanceConfig)

    project_root: str = field(default_factory=_project_root)

    # ------------------------------------------------------------------
    def apply_cli(self, args) -> None:
        """Overlay command-line arguments onto the configuration."""
        if getattr(args, "camera_index", None) is not None:
            self.camera.device_index = args.camera_index
        if getattr(args, "width", None):
            self.camera.width = args.width
        if getattr(args, "height", None):
            self.camera.height = args.height
        if getattr(args, "sensitivity", None):
            self.gesture.sensitivity = float(args.sensitivity)
        if getattr(args, "speed", None):
            self.robot.animation_speed = float(args.speed)
        if getattr(args, "fast_tracking", False):
            # weak-CPU escape hatch: lite model, smaller frames, snappier smoothing
            self.camera.process_width = 640
            self.tracking.model_complexity = 0
            self.tracking.landmark_smooth_alpha = 0.5
            self.tracking.landmark_deadzone = 0.0
        if getattr(args, "process_width", None):
            self.camera.process_width = int(args.process_width)
        if getattr(args, "window_w", None):
            self.hud.window_width = args.window_w
        if getattr(args, "window_h", None):
            self.hud.window_height = args.window_h
        if getattr(args, "no_hud", False):
            self.hud.show_hud = False
        if getattr(args, "fullscreen", False):
            self.perf.fullscreen_requested = True
        if getattr(args, "frame_skip", None) is not None:
            self.perf.frame_skip = max(0, int(args.frame_skip))

    # ------------------------------------------------------------------
    def scaled(self, value: float) -> float:
        """Scale a threshold by the user sensitivity (higher sensitivity =
        easier activation = smaller thresholds)."""
        return value / max(0.05, self.gesture.sensitivity)


def load_config() -> Config:
    """Build the default configuration, then apply optional GESTURE_MECH_*
    environment variable overrides (see .env.example)."""
    cfg = Config()
    env_map = {
        "GESTURE_MECH_CAMERA": ("camera", "device_index", int),
        "GESTURE_MECH_WIDTH": ("camera", "width", int),
        "GESTURE_MECH_HEIGHT": ("camera", "height", int),
        "GESTURE_MECH_SENSITIVITY": ("gesture", "sensitivity", float),
    }
    for var, (section, attr, cast) in env_map.items():
        raw = os.environ.get(var)
        if raw:
            try:
                setattr(getattr(cfg, section), attr, cast(raw))
            except ValueError:
                print(f"[WARN] ignoring invalid {var}={raw!r}", file=sys.stderr)
    return cfg
