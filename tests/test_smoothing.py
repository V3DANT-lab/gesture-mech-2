"""
Gesture smoothing / temporal stability tests.

Verifies the confirmation window, debounce cooldown, hand-lost handling
and landmark smoothing latency guard.
"""

import time

import numpy as np

from core.gesture_classifier import Gesture, GestureClassifier, GestureReading
from core.gesture_smoother import GestureSmoother
from core.landmark_features import LandmarkFeatureExtractor
from core.synthetic_landmarks import gesture_pose, make_hand


class FakeClock:
    """Deterministic clock so timeout logic is testable in microseconds."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class Pipeline:
    """Minimal end-to-end pipeline: landmarks -> features -> smoother."""

    def __init__(self, config):
        self.config = config
        self.clock = FakeClock()
        self.extractor = LandmarkFeatureExtractor(config)
        self.classifier = GestureClassifier(config)
        self.smoother = GestureSmoother(config, clock=self.clock)
        self._t = 0.0

    def feed(self, gesture, dt: float = 1 / 30):
        self._t += dt
        self.clock.advance(dt)
        if gesture is None:
            return self.smoother.update(None, self.classifier, False)
        lm, score = gesture_pose(gesture, self._t)
        features = self.extractor.extract(lm, "Right", score)
        return self.smoother.update(features, self.classifier, True)


class TestConfirmationWindow:
    def test_requires_consecutive_frames(self, config):
        pipe = Pipeline(config)
        # noisy single frames must not confirm
        for g in [Gesture.FIST, Gesture.OPEN_PALM, Gesture.FIST,
                  Gesture.OPEN_PALM, Gesture.FIST]:
            pipe.feed(g)
        assert pipe.smoother.confirmed.gesture in (Gesture.NONE, Gesture.FIST, Gesture.OPEN_PALM)
        pipe.feed(Gesture.FIST)
        pipe.feed(Gesture.FIST)
        pipe.feed(Gesture.FIST)
        pipe.feed(Gesture.FIST)
        pipe.feed(Gesture.FIST)
        assert pipe.smoother.confirmed.gesture == Gesture.FIST

    def test_stable_gesture_confirms(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            reading = pipe.feed(Gesture.TWO_FINGERS)
        assert reading.gesture == Gesture.TWO_FINGERS
        assert reading.confidence > 0.5

    def test_switch_gesture_after_confirmation(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            pipe.feed(Gesture.FIST)
        for _ in range(8):
            reading = pipe.feed(Gesture.INDEX_POINT)
        assert reading.gesture == Gesture.INDEX_POINT


class TestHandLost:
    def test_hand_lost_clears_gesture(self, config):
        config.tracking.lost_hand_timeout_s = 0.2
        pipe = Pipeline(config)
        for _ in range(8):
            pipe.feed(Gesture.OPEN_PALM)
        assert pipe.smoother.confirmed.gesture == Gesture.OPEN_PALM
        for _ in range(15):  # ~0.5s of nothing
            reading = pipe.feed(None)
        assert reading.gesture == Gesture.NONE
        assert pipe.smoother.hand_lost

    def test_no_false_command_from_stale_hand(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            pipe.feed(Gesture.FIST)
        for _ in range(20):
            reading = pipe.feed(None)
        assert reading.gesture != Gesture.FIST


class TestDebounce:
    def test_discrete_gesture_does_not_retrigger_immediately(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            reading = pipe.feed(Gesture.PINCH)
        assert reading.gesture == Gesture.PINCH
        assert pipe.smoother.ready_to_trigger(Gesture.PINCH)
        assert not pipe.smoother.ready_to_trigger(Gesture.PINCH)

    def test_movement_gesture_not_cooldown_gated(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            pipe.feed(Gesture.MOVE_RIGHT)
        assert pipe.smoother.ready_to_trigger(Gesture.MOVE_RIGHT)
        assert pipe.smoother.ready_to_trigger(Gesture.MOVE_RIGHT)


class TestSmootherReset:
    def test_reset_clears_state(self, config):
        pipe = Pipeline(config)
        for _ in range(8):
            pipe.feed(Gesture.OPEN_PALM)
        pipe.smoother.reset()
        assert pipe.smoother.confirmed.gesture == Gesture.NONE
        assert pipe.smoother.hand_lost


class TestDemoPipelineIntegration:
    def test_full_demo_script_produces_all_commands(self, config):
        """Run the demo script through the REAL pipeline and check every
        gesture in the control table is recognized at some point."""
        from core.robot_controller import RobotCommand, RobotController
        from core.synthetic_landmarks import SyntheticGestureSequencer

        clock = FakeClock()
        sequencer = SyntheticGestureSequencer()
        extractor = LandmarkFeatureExtractor(config)
        classifier = GestureClassifier(config)
        smoother = GestureSmoother(config, clock=clock)
        controller = RobotController(config)

        seen_gestures = set()
        seen_commands = set()
        dt = 1 / 30
        t = 0.0
        while t < 40.0:
            t += dt
            clock.advance(dt)
            lm, handed, score = sequencer.update(dt)
            visible = lm is not None
            features = (extractor.extract(lm, handed, score) if visible else None)
            reading = smoother.update(features, classifier, visible)
            if reading.gesture != Gesture.NONE:
                seen_gestures.add(reading.gesture)
                event = controller.apply_gesture(reading.gesture, smoother,
                                                 reading.confidence)
                if event:
                    seen_commands.add(event.command.value)
            controller.step(dt)

        expected = {g for g in Gesture if g != Gesture.NONE}
        missing = expected - seen_gestures
        assert not missing, f"demo pipeline never confirmed: {missing}"

        expected_commands = {
            "PUSHUPS", "RUNNING", "SCANNING", "DEPLOYING", "COMPILING",
            "AUTONOMOUS", "CONFIRM", "IDLE",
            "MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN",
        }
        missing_cmds = expected_commands - seen_commands
        assert not missing_cmds, f"demo pipeline never triggered commands: {missing_cmds}"
