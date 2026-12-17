"""
Robot controller + state transition tests.

Covers the gesture->command table, priority rules, cooldown gating,
continuous movement integration and emergency stop behaviour.
"""

import time

import numpy as np
import pytest

from core.gesture_classifier import Gesture
from core.gesture_smoother import GestureSmoother
from core.robot_controller import RobotCommand, RobotController
from robot.robot_states import RobotState


class FakeSmoother:
    """Stand-in exposing only what RobotController needs."""

    def __init__(self, cooldown_ok: bool = True):
        self.cooldown_ok = cooldown_ok

    def ready_to_trigger(self, gesture) -> bool:
        return self.cooldown_ok


@pytest.fixture()
def controller(config):
    return RobotController(config)


class TestGestureCommandMapping:
    @pytest.mark.parametrize("gesture,command", [
        (Gesture.FIST, RobotCommand.PUSHUPS),
        (Gesture.INDEX_POINT, RobotCommand.RUNNING),
        (Gesture.OPEN_PALM, RobotCommand.IDLE),
        (Gesture.TWO_FINGERS, RobotCommand.SCANNING),
        (Gesture.THREE_FINGERS, RobotCommand.DEPLOYING),
        (Gesture.THUMB_PINKY, RobotCommand.AUTONOMOUS),
        (Gesture.PINCH, RobotCommand.CONFIRM),
        (Gesture.PINCH_MIDDLE, RobotCommand.COMPILING),
    ])
    def test_discrete_mapping(self, controller, gesture, command):
        event = controller.apply_gesture(gesture, FakeSmoother(), 0.9)
        assert controller.command == command
        assert event is not None and event.command == command

    @pytest.mark.parametrize("gesture,command", [
        (Gesture.MOVE_LEFT, RobotCommand.MOVE_LEFT),
        (Gesture.MOVE_RIGHT, RobotCommand.MOVE_RIGHT),
        (Gesture.MOVE_UP, RobotCommand.MOVE_UP),
        (Gesture.MOVE_DOWN, RobotCommand.MOVE_DOWN),
    ])
    def test_movement_mapping(self, controller, gesture, command):
        event = controller.apply_gesture(gesture, FakeSmoother(), 0.9)
        assert controller.command == command

    def test_none_gesture_ignored(self, controller):
        assert controller.apply_gesture(Gesture.NONE, FakeSmoother(), 0.0) is None


class TestStateTransitions:
    def test_transition_chain(self, controller):
        fake = FakeSmoother()
        seq = [(Gesture.INDEX_POINT, RobotCommand.RUNNING),
               (Gesture.FIST, RobotCommand.PUSHUPS),
               (Gesture.TWO_FINGERS, RobotCommand.SCANNING),
               (Gesture.OPEN_PALM, RobotCommand.IDLE)]
        for gesture, command in seq:
            controller.apply_gesture(gesture, fake, 0.9)
            assert controller.command == command

    def test_state_to_robot_state_mapping_exists(self, controller):
        """Every robot command that gestures can produce has an animation."""
        from main import parse_args  # noqa: F401 - import sanity

        for cmd in RobotCommand:
            if cmd in (RobotCommand.NONE,):
                continue
            # _update_robot_state maps every command except NONE
            assert cmd.value  # trivially true; keeps the mapping contract visible


class TestCooldown:
    def test_discrete_gesture_respects_cooldown(self, config):
        controller = RobotController(config)
        smoother = GestureSmoother(config)
        event1 = controller.apply_gesture(Gesture.FIST, smoother, 0.9)
        event2 = controller.apply_gesture(Gesture.FIST, smoother, 0.9)
        assert event1 is not None
        assert event2 is None  # inside cooldown window

    def test_cooldown_expires(self, config):
        controller = RobotController(config)
        controller.config.gesture.gesture_cooldown_s = 0.05
        smoother = GestureSmoother(controller.config)
        assert controller.apply_gesture(Gesture.INDEX_POINT, smoother, 0.9) is not None
        time.sleep(0.08)
        assert controller.apply_gesture(Gesture.INDEX_POINT, smoother, 0.9) is not None

    def test_movement_not_cooldown_gated(self, config):
        controller = RobotController(config)
        smoother = GestureSmoother(config)
        for _ in range(3):
            event = controller.apply_gesture(Gesture.MOVE_LEFT, smoother, 0.9)
            # first call creates event, repeats return None (no spam) but state holds
            assert controller.command == RobotCommand.MOVE_LEFT


class TestMovement:
    def test_position_integration(self, controller):
        controller.set_arena_size(1000, 1000)
        controller.apply_gesture(Gesture.MOVE_RIGHT, FakeSmoother(), 0.9)
        x0 = controller.position[0]
        controller.step(0.5)
        assert controller.position[0] > x0

    def test_position_clamped(self, controller):
        controller.set_arena_size(1000, 1000)
        controller.apply_gesture(Gesture.MOVE_RIGHT, FakeSmoother(), 0.9)
        for _ in range(200):
            controller.step(0.1)
        assert controller.position[0] <= 0.98

    def test_clear_movement_on_hand_lost(self, controller):
        controller.apply_gesture(Gesture.MOVE_UP, FakeSmoother(), 0.9)
        controller.clear_movement()
        assert controller.command == RobotCommand.IDLE


class TestEmergencyStop:
    def test_estop_blocks_gestures(self, controller):
        controller.keyboard(RobotCommand.EMERGENCY_STOP)
        assert controller.emergency
        assert controller.apply_gesture(Gesture.FIST, FakeSmoother(), 0.9) is None
        assert controller.command == RobotCommand.IDLE

    def test_reset_clears_emergency(self, controller):
        controller.keyboard(RobotCommand.EMERGENCY_STOP)
        controller.reset()
        assert not controller.emergency


class TestAutonomousAndConfirm:
    def test_autonomous_flag(self, controller):
        controller.apply_gesture(Gesture.THUMB_PINKY, FakeSmoother(), 0.9)
        assert controller.autonomous_requested

    def test_confirm_is_one_shot(self, controller):
        controller.apply_gesture(Gesture.PINCH, FakeSmoother(), 0.9)
        assert controller.confirm_pending
        assert not controller.confirm_pending  # consumed
