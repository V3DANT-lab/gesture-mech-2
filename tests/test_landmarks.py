"""
Landmark feature extraction tests.

Validates geometric feature extraction on procedurally generated hands
(the same generator demo mode uses), plus landmark smoothing behaviour.
"""

import numpy as np
import pytest

from core.gesture_classifier import Gesture
from core.landmark_features import (
    FINGER_TIPS, HandFeatures, LandmarkFeatureExtractor, smooth_landmarks,
)
from core.synthetic_landmarks import make_hand


class TestFingerExtension:
    def test_open_palm_all_extended(self, extractor):
        lm = make_hand({k: True for k in ("thumb", "index", "middle", "ring", "pinky")})
        f = extractor.extract(lm)
        assert f.extended_count == 5
        assert all(f.finger_extended)

    def test_fist_nothing_extended(self, extractor):
        lm = make_hand({k: False for k in ("thumb", "index", "middle", "ring", "pinky")})
        f = extractor.extract(lm)
        assert f.extended_count == 0

    def test_index_point(self, extractor):
        lm = make_hand({"index": True})
        f = extractor.extract(lm)
        assert f.finger_extended == [False, True, False, False, False]

    def test_three_fingers(self, extractor):
        lm = make_hand({"index": True, "middle": True, "ring": True})
        f = extractor.extract(lm)
        assert f.finger_extended == [False, True, True, True, False]


class TestPinch:
    def test_pinch_distance_small_when_pinching(self, extractor):
        lm = make_hand({"middle": True}, pinch=True)
        f = extractor.extract(lm)
        assert f.pinch_distance < 0.1
        assert f.pinch_active

    def test_no_pinch_on_open_palm(self, extractor):
        lm = make_hand({k: True for k in ("thumb", "index", "middle", "ring", "pinky")})
        f = extractor.extract(lm)
        assert not f.pinch_active
        assert f.pinch_distance > 0.5


class TestGeometry:
    def test_landmark_shape(self, extractor):
        lm = make_hand({"index": True})
        f = extractor.extract(lm)
        assert f.landmarks.shape == (21, 3)
        assert isinstance(f, HandFeatures)

    def test_hand_center_inside_palm(self, extractor):
        lm = make_hand({k: True for k in ("thumb", "index", "middle", "ring", "pinky")},
                       center=(0.5, 0.5), scale=0.2)
        f = extractor.extract(lm)
        assert 0.4 < f.hand_center[0] < 0.6
        assert 0.25 < f.hand_center[1] < 0.75

    def test_hand_scale_positive(self, extractor):
        f = extractor.extract(make_hand({"index": True}, scale=0.3))
        assert 0.2 < f.hand_scale < 0.4

    def test_confidence_passthrough(self, extractor):
        f = extractor.extract(make_hand({"index": True}), score=0.87)
        assert f.tracking_confidence == pytest.approx(0.87)


class TestSmoothing:
    def test_smoothing_reduces_jitter(self):
        base = make_hand({"index": True}).astype(np.float64)
        noisy = base + np.random.default_rng(42).normal(0, 0.01, base.shape)
        smoothed = smooth_landmarks(base, noisy.astype(np.float32), alpha=0.4)
        diff_smooth = np.abs(smoothed - base).max()
        diff_raw = np.abs(noisy - base).max()
        assert diff_smooth < diff_raw

    def test_big_jump_not_lagged(self):
        base = make_hand({"index": True}).astype(np.float64)
        moved = base + np.array([0.3, 0, 0])  # large repositioning
        out = smooth_landmarks(base, moved.astype(np.float32), alpha=0.4)
        assert np.abs(out - moved).max() < 1e-3

    def test_first_frame_passthrough(self):
        lm = make_hand({"index": True})
        assert np.array_equal(smooth_landmarks(None, lm, 0.4), lm)
