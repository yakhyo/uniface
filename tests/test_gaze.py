# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface import GazeResult, MobileGaze
from uniface.constants import GazeWeights


@pytest.fixture(scope='module')
def gaze_estimator():
    return MobileGaze(model_name=GazeWeights.RESNET18)


def test_mobile_gaze_inference(gaze_estimator):
    """Test that MobileGaze returns finite radian pitch and yaw angles."""
    face_crop = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    result = gaze_estimator.estimate(face_crop)

    assert isinstance(result, GazeResult)
    assert isinstance(result.pitch, float)
    assert isinstance(result.yaw, float)
    assert -np.pi <= result.pitch <= np.pi
    assert -np.pi <= result.yaw <= np.pi


def test_mobile_gaze_callable(gaze_estimator):
    """Test that MobileGaze is callable via __call__."""
    face_crop = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    result = gaze_estimator(face_crop)

    assert isinstance(result, GazeResult)


def test_mobile_gaze_with_providers():
    """Test that MobileGaze accepts explicit execution providers."""
    estimator = MobileGaze(model_name=GazeWeights.RESNET18, providers=['CPUExecutionProvider'])
    assert isinstance(estimator, MobileGaze)


@pytest.mark.parametrize(
    ('label', 'bad_image'),
    [
        ('float [0, 1]', np.random.rand(224, 224, 3).astype(np.float32)),
        ('grayscale', np.zeros((224, 224), dtype=np.uint8)),
        ('bgra', np.zeros((224, 224, 4), dtype=np.uint8)),
        ('empty', np.zeros((0, 0, 3), dtype=np.uint8)),
    ],
)
def test_mobile_gaze_rejects_invalid_images(gaze_estimator, label, bad_image):
    """Float, grayscale, BGRA, and empty crops would otherwise return bogus gaze angles."""
    with pytest.raises(ValueError):
        gaze_estimator.estimate(bad_image)
