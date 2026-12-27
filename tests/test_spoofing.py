# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface.constants import MiniFASNetWeights
from uniface.spoofing import MiniFASNet


@pytest.fixture(scope='module', params=[MiniFASNetWeights.V1SE, MiniFASNetWeights.V2], ids=lambda w: w.name)
def spoofer(request):
    return MiniFASNet(model_name=request.param)


@pytest.fixture
def mock_image():
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


def test_predict_face_cut_by_image_edge(spoofer, mock_image):
    """Detector boxes can extend past the image; the crop stays inside it."""
    result = spoofer.predict(mock_image, [-20, 300, 120, 470])

    assert 0.0 <= result.confidence <= 1.0


@pytest.mark.parametrize('edge', ['left', 'right', 'top', 'bottom'])
def test_crop_keeps_its_size_at_image_edge(spoofer, mock_image, edge):
    """A window that crosses an edge moves back inside, as in Silent-Face-Anti-Spoofing."""
    offset = int(100 * (spoofer.scale - 1) / 2)  # margin around a 100 px face
    at_edge, inside = {
        'left': ([0, 190], [offset, 190]),
        'right': ([540, 190], [539 - offset, 190]),
        'top': ([270, 0], [270, offset]),
        'bottom': ([270, 380], [270, 379 - offset]),
    }[edge]

    crop = spoofer._crop_face(mock_image, [*at_edge, 100, 100])

    np.testing.assert_array_equal(crop, spoofer._crop_face(mock_image, [*inside, 100, 100]))


@pytest.mark.parametrize(
    'bbox',
    [[100, 100, 100, 100], [100, 100, 100.7, 100.7], [300, 300, 100, 100]],
    ids=['zero', 'sub-pixel', 'inverted'],
)
def test_rejects_empty_or_inverted_bbox(spoofer, mock_image, bbox):
    """Zero-size boxes divide by zero and inverted ones crop the wrong region."""
    with pytest.raises(ValueError, match='must be positive'):
        spoofer.predict(mock_image, bbox)


def test_rejects_bbox_outside_image(spoofer, mock_image):
    """Negative slicing would otherwise score an unrelated part of the image."""
    with pytest.raises(ValueError, match='does not overlap'):
        spoofer.predict(mock_image, [-500, -500, -450, -450])


def test_rejects_non_uint8_image(spoofer):
    with pytest.raises(ValueError, match='uint8'):
        spoofer.predict(np.random.rand(480, 640, 3).astype(np.float32), [100, 100, 300, 300])


def test_fake_probability_split_over_both_fake_classes_is_not_real(spoofer):
    """Real must outweigh the two fake classes together, not just each one alone."""
    result = spoofer.postprocess(np.array([[0.0, 0.25, 0.0]], dtype=np.float32))  # P(real) = 0.39

    assert result.is_real is False
    assert result.confidence == pytest.approx(0.609, abs=1e-3)
