"""Robot state definitions shared by the animation and rendering layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple


class RobotState(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PUSHUPS = "PUSHUPS"
    SCANNING = "SCANNING"
    DEPLOYING = "DEPLOYING"
    COMPILING = "COMPILING"
    AUTONOMOUS = "AUTONOMOUS"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"
    CONFIRM = "CONFIRM"
    EMERGENCY_STOP = "EMERGENCY_STOP"


# Movement states share one animation cycle with a lean direction.
MOVE_STATES = {
    RobotState.MOVE_LEFT, RobotState.MOVE_RIGHT,
    RobotState.MOVE_UP, RobotState.MOVE_DOWN,
}

# Lean direction (units) applied to the root while a move state is active.
MOVE_LEAN = {
    RobotState.MOVE_LEFT: (-1.0, 0.0),
    RobotState.MOVE_RIGHT: (1.0, 0.0),
    RobotState.MOVE_UP: (0.0, -1.0),
    RobotState.MOVE_DOWN: (0.0, 1.0),
}


@dataclass
class RobotPose:
    """Complete instantaneous pose.

    angles       : joint name -> degrees (see robot_model.JOINTS)
    root_offset  : (dx, dy) in skeleton units applied to the pelvis
    root_rot     : whole-body rotation in degrees
    fx           : animation-driven effect levels (scan_ring, deploy_pulse,
                   compile_pulse, confirm_flash, autonomous_active ...)
    """

    angles: Dict[str, float] = field(default_factory=dict)
    root_offset: Tuple[float, float] = (0.0, 0.0)
    root_rot: float = 0.0
    fx: Dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def blend(self, other: "RobotPose", t: float) -> "RobotPose":
        """Linear blend towards ``other`` (t=0 self, t=1 other)."""
        keys = set(self.angles) | set(other.angles)
        angles = {
            k: self.angles.get(k, 0.0) * (1 - t) + other.angles.get(k, 0.0) * t
            for k in keys
        }
        root = (
            self.root_offset[0] * (1 - t) + other.root_offset[0] * t,
            self.root_offset[1] * (1 - t) + other.root_offset[1] * t,
        )
        rot = self.root_rot * (1 - t) + other.root_rot * t
        fx = dict(self.fx)
        for k, v in other.fx.items():
            fx[k] = max(fx.get(k, 0.0), v)
        return RobotPose(angles=angles, root_offset=root, root_rot=rot, fx=fx)


STATE_LABELS = {
    RobotState.IDLE: "Idle / Standby",
    RobotState.RUNNING: "Running",
    RobotState.PUSHUPS: "Push-ups",
    RobotState.SCANNING: "Scanning",
    RobotState.DEPLOYING: "Deploying",
    RobotState.COMPILING: "Compiling",
    RobotState.AUTONOMOUS: "Autonomous",
    RobotState.MOVE_LEFT: "Moving left",
    RobotState.MOVE_RIGHT: "Moving right",
    RobotState.MOVE_UP: "Moving up",
    RobotState.MOVE_DOWN: "Moving down",
    RobotState.CONFIRM: "Confirmed",
    RobotState.EMERGENCY_STOP: "Emergency stop",
}
