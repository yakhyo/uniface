# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface.attribute import DemographyResult, FairFace
from uniface.types import Face


def _make_face(bbox: list[float]) -> Face:
    return Face(bbox=np.asarray(bbox, dtype=np.float32), confidence=0.99, landmarks=np.zeros((5, 2), dtype=np.float32))


@pytest.fixture(scope='module')
def fairface():
    return FairFace()


@pytest.fixture
def mock_image():
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


def test_predict_face_cut_by_image_edge(fairface, mock_image):
    """Detector boxes can extend past the image; the crop is clamped to it."""
    result = fairface.predict(mock_image, _make_face([-20, 300, 120, 520]))

    assert isinstance(result, DemographyResult)
    assert result.race is not None


@pytest.mark.parametrize('bbox', [[100, 100, 100, 100], [300, 300, 100, 100]], ids=['zero', 'inverted'])
def test_rejects_empty_or_inverted_bbox(fairface, mock_image, bbox):
    with pytest.raises(ValueError, match='Invalid bounding box'):
        fairface.predict(mock_image, _make_face(bbox))


@pytest.mark.parametrize('bbox', [[-100, -100, -50, -50], [700, 500, 800, 600]], ids=['left-top', 'right-bottom'])
def test_rejects_bbox_outside_image(fairface, mock_image, bbox):
    """Negative slicing would otherwise classify an unrelated part of the image."""
    with pytest.raises(ValueError, match='does not overlap'):
        fairface.predict(mock_image, _make_face(bbox))


def test_rejects_invalid_images(fairface):
    face = _make_face([100, 100, 300, 300])
    with pytest.raises(ValueError, match='uint8'):
        fairface.predict(np.random.rand(480, 640, 3).astype(np.float32), face)

    with pytest.raises(ValueError, match='shape'):
        fairface.predict(np.zeros((480, 640, 4), dtype=np.uint8), face)
