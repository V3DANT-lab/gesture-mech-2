"""
Gesture -> robot command mapping with priorities.

Priority ladder (highest first):
    1. EMERGENCY_STOP (keyboard)
    2. MOVE_* (continuous, positional)
    3. Discrete gestures (FIST, INDEX_POINT, ...) gated by cooldown
    4. OPEN_PALM -> IDLE
    5. NONE -> hold current state

The controller owns the robot's *logical* state (RobotState + arena
position). The animation layer owns *how* the state looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from core.gesture_classifier import Gesture


class RobotCommand(str, Enum):
    NONE = "NONE"
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PUSHUPS = "PUSHUPS"
    SCANNING = "SCANNING"
    DEPLOYING = "DEPLOYING"
    COMPILING = "COMPILING"
    AUTONOMOUS = "AUTONOMOUS"
    CONFIRM = "CONFIRM"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"
    EMERGENCY_STOP = "EMERGENCY_STOP"


# Gesture -> discrete command mapping (configurable, see GESTURES.md).
DEFAULT_GESTURE_MAP = {
    Gesture.FIST: RobotCommand.PUSHUPS,
    Gesture.INDEX_POINT: RobotCommand.RUNNING,
    Gesture.OPEN_PALM: RobotCommand.IDLE,
    Gesture.TWO_FINGERS: RobotCommand.SCANNING,
    Gesture.THREE_FINGERS: RobotCommand.DEPLOYING,
    Gesture.THUMB_PINKY: RobotCommand.AUTONOMOUS,
    Gesture.PINCH: RobotCommand.CONFIRM,
    Gesture.PINCH_MIDDLE: RobotCommand.COMPILING,
    Gesture.MOVE_LEFT: RobotCommand.MOVE_LEFT,
    Gesture.MOVE_RIGHT: RobotCommand.MOVE_RIGHT,
    Gesture.MOVE_UP: RobotCommand.MOVE_UP,
    Gesture.MOVE_DOWN: RobotCommand.MOVE_DOWN,
}


@dataclass
class CommandEvent:
    """One accepted command, for the HUD terminal."""

    command: RobotCommand
    source: str                 # gesture name or "keyboard"
    priority: int
    timestamp: float


class RobotController:
    """Applies confirmed gestures to robot logical state."""

    PRIORITY_CONTINUOUS = 3
    PRIORITY_DISCRETE = 2
    PRIORITY_IDLE = 1
    PRIORITY_EMERGENCY = 9

    def __init__(self, config, gesture_map: Optional[dict] = None) -> None:
        self.config = config
        self.gesture_map = dict(DEFAULT_GESTURE_MAP if gesture_map is None else gesture_map)
        self.command: RobotCommand = RobotCommand.IDLE
        self.position = np.array([0.5, 0.55], dtype=np.float64)  # arena-relative
        self.last_event: Optional[CommandEvent] = None
        self.emergency = False
        self.autonomous_requested = False
        self.manual_mode = False
        self._pending_confirm = False
        self.arena_size = (config.hud.window_width, config.hud.window_height)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.command = RobotCommand.IDLE
        self.position = np.array([0.5, 0.55], dtype=np.float64)
        self.emergency = False
        self._pending_confirm = False

    # ------------------------------------------------------------------
    def apply_gesture(
        self,
        gesture: Gesture,
        smoother,
        confidence: float,
    ) -> Optional[CommandEvent]:
        """Feed a *confirmed* gesture. Returns the accepted event, if any."""
        if self.emergency or gesture == Gesture.NONE:
            return None

        cmd = self.gesture_map.get(gesture)
        if cmd is None:
            return None

        # Continuous movement wins over everything except emergency stop.
        if cmd in (RobotCommand.MOVE_LEFT, RobotCommand.MOVE_RIGHT,
                   RobotCommand.MOVE_UP, RobotCommand.MOVE_DOWN):
            if self.command != cmd:
                self.command = cmd
                return self._event(cmd, gesture.name, self.PRIORITY_CONTINUOUS)
            return None  # already active, no retrigger spam

        # Discrete gestures need the smoother's cooldown gate.
        if not smoother.ready_to_trigger(gesture):
            return None

        return self._dispatch(cmd, gesture.name)

    # ------------------------------------------------------------------
    def _dispatch(self, cmd: RobotCommand, source: str) -> CommandEvent:
        self.command = cmd
        if cmd == RobotCommand.AUTONOMOUS:
            self.autonomous_requested = True
        elif cmd == RobotCommand.CONFIRM:
            self._pending_confirm = True
        return self._event(cmd, source, self.PRIORITY_DISCRETE)

    # ------------------------------------------------------------------
    def _event(self, cmd: RobotCommand, source: str, priority: int) -> CommandEvent:
        import time as _time

        self.last_event = CommandEvent(cmd, source, priority, _time.monotonic())
        return self.last_event

    # ------------------------------------------------------------------
    def step(self, dt: float) -> None:
        """Integrate continuous movement and clear one-shot flags."""
        if self.emergency:
            return
        speed = self.config.robot.move_speed
        arena_w, arena_h = self.arena_size
        if self.command == RobotCommand.MOVE_LEFT:
            self.position[0] -= speed * dt / max(1, arena_w)
        elif self.command == RobotCommand.MOVE_RIGHT:
            self.position[0] += speed * dt / max(1, arena_w)
        elif self.command == RobotCommand.MOVE_UP:
            self.position[1] -= speed * dt / max(1, arena_h)
        elif self.command == RobotCommand.MOVE_DOWN:
            self.position[1] += speed * dt / max(1, arena_h)
        self.position[0] = float(np.clip(self.position[0], 0.02, 0.98))
        self.position[1] = float(np.clip(self.position[1], 0.02, 0.98))

    def set_arena_size(self, width: int, height: int) -> None:
        """Tell the controller how big the robot arena is (pixel units)."""
        self.arena_size = (int(width), int(height))

    # ------------------------------------------------------------------
    def clear_movement(self) -> None:
        """Called when the hand disappears: stop continuous movement."""
        if self.command in (RobotCommand.MOVE_LEFT, RobotCommand.MOVE_RIGHT,
                            RobotCommand.MOVE_UP, RobotCommand.MOVE_DOWN):
            self.command = RobotCommand.IDLE

    # ------------------------------------------------------------------
    def keyboard(self, cmd: RobotCommand) -> Optional[CommandEvent]:
        """Direct keyboard command path (manual mode / autonomous toggle / ESTOP)."""
        if cmd == RobotCommand.EMERGENCY_STOP:
            self.emergency = True
            self.command = RobotCommand.IDLE
            return self._event(cmd, "keyboard", self.PRIORITY_EMERGENCY)
        if self.emergency and cmd != RobotCommand.IDLE:
            return None
        if cmd == RobotCommand.AUTONOMOUS:
            self.autonomous_requested = True
        return self._dispatch(cmd, "keyboard")

    @property
    def confirm_pending(self) -> bool:
        """One-shot confirmation flag (consumed by the HUD/robot FX)."""
        flag = self._pending_confirm
        self._pending_confirm = False
        return flag
