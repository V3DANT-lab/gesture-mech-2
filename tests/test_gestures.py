"""
Gesture classification tests.

Every gesture in the control table is generated with the synthetic hand
builder and must be recognized by the classifier - this is the contract
between GESTURES.md and the code.
"""

import numpy as np
import pytest

from core.gesture_classifier import Gesture, GestureClassifier
from core.synthetic_landmarks import gesture_pose, make_hand


def classify(classifier, gesture: Gesture):
    lm, score = gesture_pose(gesture)
    features = classifier.config and None  # placeholder to keep flake quiet
    from core.landmark_features import LandmarkFeatureExtractor

    extractor = LandmarkFeatureExtractor(classifier.config)
    f = extractor.extract(lm, score=score)
    return classifier.classify(f, motion=None, hand_visible=True)


class TestStaticGestures:
    @pytest.mark.parametrize("gesture", [
        Gesture.FIST,
        Gesture.INDEX_POINT,
        Gesture.OPEN_PALM,
        Gesture.TWO_FINGERS,
        Gesture.THREE_FINGERS,
        Gesture.THUMB_PINKY,
        Gesture.PINCH,
        Gesture.PINCH_MIDDLE,
    ])
    def test_gesture_recognized(self, classifier, gesture):
        reading = classify(classifier, gesture)
        assert reading.gesture == gesture, (
            f"expected {gesture}, got {reading.gesture} "
            f"(confidence {reading.confidence:.2f})"
        )
        assert reading.confidence >= 0.5

    def test_no_hand_returns_none(self, classifier):
        reading = classifier.classify(None, None, hand_visible=False)
        assert reading.gesture == Gesture.NONE
        assert reading.confidence == 0.0


class TestMotionGestures:
    def _open_palm_features(self, classifier):
        from core.landmark_features import LandmarkFeatureExtractor

        lm, score = gesture_pose(Gesture.OPEN_PALM)
        return LandmarkFeatureExtractor(classifier.config).extract(lm, score=score)

    def test_move_right(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([1.0, 0.0]) * f.hand_scale * 3.0
        reading = classifier.classify(f, motion, hand_visible=True)
        assert reading.gesture == Gesture.MOVE_RIGHT

    def test_move_left(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([-1.0, 0.0]) * f.hand_scale * 3.0
        assert classifier.classify(f, motion, True).gesture == Gesture.MOVE_LEFT

    def test_move_up(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([0.0, -1.0]) * f.hand_scale * 3.0
        assert classifier.classify(f, motion, True).gesture == Gesture.MOVE_UP

    def test_move_down(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([0.0, 1.0]) * f.hand_scale * 3.0
        assert classifier.classify(f, motion, True).gesture == Gesture.MOVE_DOWN

    def test_small_motion_is_not_movement(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([1.0, 0.0]) * f.hand_scale * 0.1
        reading = classifier.classify(f, motion, True)
        assert reading.gesture == Gesture.OPEN_PALM

    def test_pointing_does_not_trigger_movement(self, classifier):
        lm, score = gesture_pose(Gesture.INDEX_POINT)
        from core.landmark_features import LandmarkFeatureExtractor

        f = LandmarkFeatureExtractor(classifier.config).extract(lm, score=score)
        motion = np.array([1.0, 0.0]) * f.hand_scale * 5.0
        reading = classifier.classify(f, motion, True)
        assert reading.gesture == Gesture.INDEX_POINT

    def test_movement_requires_axis_dominance(self, classifier):
        f = self._open_palm_features(classifier)
        motion = np.array([1.0, 1.0]) * f.hand_scale * 3.0  # diagonal
        reading = classifier.classify(f, motion, True)
        assert not reading.gesture.name.startswith("MOVE_")
