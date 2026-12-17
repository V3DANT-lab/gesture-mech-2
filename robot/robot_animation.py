"""
Robot animation system.

* All animations are functions of local state time (delta-time integrated,
  scaled by the user's animation-speed setting).
* Poses are blended with a cross-fade (config.robot.blend_time_s) so state
  changes never pop.
* Each pose function returns a fresh RobotPose; helpers live at module level
  so they are unit-testable.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from robot.robot_model import ANGLE_KEYS
from robot.robot_states import (
    MOVE_LEAN, MOVE_STATES, RobotPose, RobotState,
)


# ----------------------------------------------------------------------
# Easing helpers
# ----------------------------------------------------------------------
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease_in_out(t: float) -> float:
    t = clamp01(t)
    return t * t * (3 - 2 * t)  # smoothstep


def pingpong(t: float, period: float) -> float:
    """0 -> 1 -> 0 triangle-swept through smoothstep."""
    phase = (t % period) / period
    return ease_in_out(phase * 2.0 if phase < 0.5 else (1.0 - phase) * 2.0)


def sin01(t: float, freq: float = 1.0) -> float:
    return 0.5 + 0.5 * math.sin(t * freq * math.tau)


def _pose(**angles) -> RobotPose:
    p = RobotPose(angles={k: 0.0 for k in ANGLE_KEYS})
    p.angles.update(angles)
    return p


def _base_stance() -> Dict[str, float]:
    """Neutral symmetric stance shared by all poses."""
    return {
        "spine": 0.0, "chest": 0.0, "neck": 0.0,
        "shoulder_L": 5.0, "shoulder_R": -5.0,
        "elbow_L": 8.0, "elbow_R": -8.0,
        "hand_L": 0.0, "hand_R": 0.0,
        "hip_L": 2.0, "hip_R": -2.0,
        "knee_L": 3.0, "knee_R": -3.0,
        "ankle_L": 0.0, "ankle_R": 0.0,
        "toe_L": 0.0, "toe_R": 0.0,
    }


# ----------------------------------------------------------------------
# Pose generators (one per RobotState)
# ----------------------------------------------------------------------
def pose_idle(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    breathe = math.sin(t * 1.5)
    sway = math.sin(t * 0.7)
    p.angles["spine"] = breathe * 1.2
    p.angles["chest"] = -breathe * 0.8
    p.angles["neck"] = sway * 2.0
    p.angles["shoulder_L"] = 5.0 + breathe * 1.6
    p.angles["shoulder_R"] = -5.0 - breathe * 1.6
    p.angles["elbow_L"] = 8.0 + breathe * 2.0
    p.angles["elbow_R"] = -8.0 - breathe * 2.0
    p.angles["hip_L"] = 2.0 + sway * 0.8
    p.angles["hip_R"] = -2.0 + sway * 0.8
    p.root_offset = (math.sin(t * 0.4) * 0.01, breathe * 0.02)
    p.fx = {"core_pulse": 0.35 + 0.25 * breathe}
    return p


def pose_running(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    ph = t * 5.2                     # stride frequency
    s = math.sin(ph)
    p.angles["hip_L"] = 26.0 * s
    p.angles["hip_R"] = -26.0 * s
    p.angles["knee_L"] = 12.0 + 34.0 * max(0.0, math.cos(ph))
    p.angles["knee_R"] = -12.0 - 34.0 * max(0.0, -math.cos(ph))
    p.angles["ankle_L"] = 8.0 * s
    p.angles["ankle_R"] = 8.0 * s
    p.angles["shoulder_L"] = 5.0 - 34.0 * s
    p.angles["shoulder_R"] = -5.0 - 34.0 * s
    p.angles["elbow_L"] = 40.0 + 22.0 * s
    p.angles["elbow_R"] = -40.0 + 22.0 * s
    p.angles["spine"] = 4.0
    p.angles["neck"] = -2.0
    p.root_offset = (0.0, 0.05 * abs(s))
    p.fx = {"run_dust": 1.0, "core_pulse": 0.8}
    return p


def pose_pushups(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    period = 2.4
    down = pingpong(t, period)       # 0 up, 1 down
    p.angles["shoulder_L"] = 5.0 + 46.0 * down
    p.angles["shoulder_R"] = -5.0 - 46.0 * down
    p.angles["elbow_L"] = 8.0 + 62.0 * down
    p.angles["elbow_R"] = -8.0 - 62.0 * down
    p.angles["spine"] = 3.0 + 4.0 * down
    p.angles["hip_L"] = 2.0 + 4.0 * down
    p.angles["hip_R"] = -2.0 + 4.0 * down
    p.angles["knee_L"] = 3.0 + 6.0 * down
    p.angles["knee_R"] = -3.0 - 6.0 * down
    p.angles["neck"] = 6.0 * down
    p.root_offset = (0.0, 0.52 * down)
    p.fx = {"effort": down, "core_pulse": 0.6 + 0.4 * down}
    return p


def pose_scanning(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    sweep = math.sin(t * 1.8)
    p.angles["shoulder_R"] = -74.0 - 6.0 * sweep       # right arm raised
    p.angles["elbow_R"] = -18.0 + 10.0 * sweep
    p.angles["hand_R"] = 12.0 * sweep
    p.angles["shoulder_L"] = 10.0
    p.angles["elbow_L"] = 18.0
    p.angles["neck"] = 16.0 * sweep                    # head sweeps
    p.angles["spine"] = 2.0 * sweep
    p.angles["chest"] = 4.0 * sweep
    p.root_offset = (0.0, 0.0)
    p.fx = {"scan_ring": 1.0, "scan_beam": abs(sweep), "core_pulse": 0.9}
    return p


def pose_deploying(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    pulse = sin01(t, 0.9)
    spread = ease_in_out(min(1.0, t / 0.9))            # arms unfold once
    p.angles["shoulder_L"] = 5.0 + 78.0 * spread + 4.0 * pulse
    p.angles["shoulder_R"] = -5.0 - 78.0 * spread - 4.0 * pulse
    p.angles["elbow_L"] = 30.0 * (1.0 - spread) + 6.0 * pulse
    p.angles["elbow_R"] = -30.0 * (1.0 - spread) - 6.0 * pulse
    p.angles["neck"] = -6.0 * spread
    p.angles["spine"] = -2.0 * spread
    p.root_offset = (0.0, -0.06 * spread + 0.02 * pulse)
    p.fx = {"deploy_pulse": pulse, "core_pulse": 1.0}
    return p


def pose_compiling(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    hum = math.sin(t * 6.0)
    p.angles["shoulder_L"] = 22.0
    p.angles["shoulder_R"] = -22.0
    p.angles["elbow_L"] = 58.0 + 3.0 * hum
    p.angles["elbow_R"] = -58.0 + 3.0 * hum
    p.angles["hand_L"] = 10.0 * hum
    p.angles["hand_R"] = 10.0 * hum
    p.angles["neck"] = 4.0 * math.sin(t * 1.2)
    p.root_offset = (0.0, 0.015 * hum)
    p.fx = {"compile_pulse": 0.5 + 0.5 * hum, "core_pulse": 0.7 + 0.3 * hum}
    return p


def pose_confirm(t: float) -> RobotPose:
    """Short one-shot flourish used right after a pinch confirm."""
    p = _pose(**_base_stance())
    k = ease_in_out(min(1.0, t / 0.5)) * math.exp(-t * 1.6)
    p.angles["shoulder_L"] = 5.0 + 60.0 * k
    p.angles["shoulder_R"] = -5.0 - 60.0 * k
    p.angles["elbow_L"] = 8.0 + 50.0 * k
    p.angles["elbow_R"] = -8.0 - 50.0 * k
    p.angles["neck"] = -8.0 * k
    p.root_offset = (0.0, -0.08 * k)
    p.fx = {"confirm_flash": k, "core_pulse": 1.0}
    return p


AUTONOMOUS_SCHEDULE = [
    (2.5, pose_idle),
    (3.0, pose_running),
    (3.0, pose_scanning),
    (3.0, pose_idle),
    (3.0, pose_deploying),
]


def pose_autonomous(t: float) -> RobotPose:
    """Cycles through predefined behaviours deterministically."""
    total = sum(d for d, _ in AUTONOMOUS_SCHEDULE)
    tt = t % total
    elapsed = 0.0
    for duration, fn in AUTONOMOUS_SCHEDULE:
        if tt < elapsed + duration:
            pose = fn(tt - elapsed)
            pose.fx["autonomous_active"] = 1.0
            return pose
        elapsed += duration
    pose = pose_idle(tt)
    pose.fx["autonomous_active"] = 1.0
    return pose


def pose_move(t: float, state: RobotState) -> RobotPose:
    p = _pose(**_base_stance())
    lean_x, lean_y = MOVE_LEAN.get(state, (0.0, 0.0))
    step = math.sin(t * 4.5)
    p.angles["hip_L"] = 2.0 + 12.0 * step
    p.angles["hip_R"] = -2.0 - 12.0 * step
    p.angles["knee_L"] = 3.0 + 14.0 * max(0.0, math.cos(t * 4.5))
    p.angles["knee_R"] = -3.0 - 14.0 * max(0.0, -math.cos(t * 4.5))
    p.angles["shoulder_L"] = 5.0 + 14.0 * step
    p.angles["shoulder_R"] = -5.0 + 14.0 * step
    p.angles["spine"] = 10.0 * lean_x
    p.angles["neck"] = -6.0 * lean_x
    p.root_offset = (0.12 * lean_x, 0.10 * lean_y + 0.03 * abs(step))
    p.root_rot = 4.0 * lean_x
    p.fx = {"run_dust": 0.6, "core_pulse": 0.7}
    return p


def pose_emergency(t: float) -> RobotPose:
    p = _pose(**_base_stance())
    shiver = math.sin(t * 30.0) * 0.6
    p.angles["spine"] = shiver
    p.angles["neck"] = shiver * 1.5
    p.fx = {"emergency": 1.0, "core_pulse": (math.sin(t * 12.0) + 1.0) / 2.0}
    return p


POSE_FUNCS = {
    RobotState.IDLE: pose_idle,
    RobotState.RUNNING: pose_running,
    RobotState.PUSHUPS: pose_pushups,
    RobotState.SCANNING: pose_scanning,
    RobotState.DEPLOYING: pose_deploying,
    RobotState.COMPILING: pose_compiling,
    RobotState.AUTONOMOUS: pose_autonomous,
    RobotState.CONFIRM: pose_confirm,
    RobotState.MOVE_LEFT: lambda t: pose_move(t, RobotState.MOVE_LEFT),
    RobotState.MOVE_RIGHT: lambda t: pose_move(t, RobotState.MOVE_RIGHT),
    RobotState.MOVE_UP: lambda t: pose_move(t, RobotState.MOVE_UP),
    RobotState.MOVE_DOWN: lambda t: pose_move(t, RobotState.MOVE_DOWN),
    RobotState.EMERGENCY_STOP: pose_emergency,
}


# ----------------------------------------------------------------------
# Mixer
# ----------------------------------------------------------------------
class AnimationMixer:
    """Delta-time animation state machine with cross-fade blending."""

    def __init__(self, config) -> None:
        self.config = config
        self.state: RobotState = RobotState.IDLE
        self._prev_state: Optional[RobotState] = None
        self._blend_t = 1.0                     # 1 = fully in current state
        self._state_time = 0.0
        self._prev_pose: Optional[RobotPose] = None
        self.speed = config.robot.animation_speed
        self.last_pose: RobotPose = POSE_FUNCS[RobotState.IDLE](0.0)

    # ------------------------------------------------------------------
    def set_state(self, new_state: RobotState) -> None:
        """Queue a state change; blending starts on the next update()."""
        if new_state == self.state:
            return
        self._prev_state = self.state
        self.state = new_state
        self._state_time = 0.0
        self._blend_t = 0.0
        self._prev_pose = self.last_pose

    # ------------------------------------------------------------------
    def update(self, dt: float) -> RobotPose:
        dt = max(0.0, min(0.1, dt))             # guard against hitches
        self._state_time += dt * self.speed
        if self._blend_t < 1.0:
            self._blend_t = min(1.0, self._blend_t + dt / max(1e-3, self.config.robot.blend_time_s))

        current = POSE_FUNCS[self.state](self._state_time)
        if self._prev_state is not None and self._blend_t < 1.0 and self._prev_pose is not None:
            blended = self._prev_pose.blend(current, ease_in_out(self._blend_t))
        else:
            blended = current
        self._prev_state = self._prev_state if self._blend_t < 1.0 else None
        blended = RobotSkeleton_clamp(blended)
        self.last_pose = blended
        return blended

    # ------------------------------------------------------------------
    @property
    def time_in_state(self) -> float:
        return self._state_time

    @property
    def blending(self) -> bool:
        return self._blend_t < 1.0

    def reset(self) -> None:
        self.state = RobotState.IDLE
        self._prev_state = None
        self._blend_t = 1.0
        self._state_time = 0.0
        self.last_pose = pose_idle(0.0)


def RobotSkeleton_clamp(pose: RobotPose) -> RobotPose:
    from robot.robot_model import RobotSkeleton

    return RobotSkeleton.clamp_angles(pose)
