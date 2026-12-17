"""Shared fixtures for Gesture Mech 2.0 tests."""

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import load_config  # noqa: E402


@pytest.fixture()
def config():
    return load_config()


@pytest.fixture()
def extractor(config):
    from core.landmark_features import LandmarkFeatureExtractor

    return LandmarkFeatureExtractor(config)


@pytest.fixture()
def classifier(config):
    from core.gesture_classifier import GestureClassifier

    return GestureClassifier(config)
