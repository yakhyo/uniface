# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from uniface.constants import HF_MIRROR_URL, MODEL_REGISTRY, SCRFDWeights
from uniface.detection import SCRFD
from uniface.model_store import _mirror_url

AGE_ADULT = Path(__file__).resolve().parent.parent / 'assets' / 'source' / 'age_adult.jpg'


def _assert_landmarks_inside_box(face):
    x1, y1, x2, y2 = face.bbox
    assert np.all((face.landmarks[:, 0] > x1) & (face.landmarks[:, 0] < x2))
    assert np.all((face.landmarks[:, 1] > y1) & (face.landmarks[:, 1] < y2))


@pytest.fixture
def scrfd_model():
    return SCRFD(
        model_name=SCRFDWeights.SCRFD_500M_KPS,
        confidence_threshold=0.5,
        nms_threshold=0.4,
    )


def test_model_initialization(scrfd_model):
    assert scrfd_model is not None, 'Model initialization failed.'


def test_inference_on_640x640_image(scrfd_model):
    mock_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    faces = scrfd_model.detect(mock_image)

    assert isinstance(faces, list), 'Detections should be a list.'

    for face in faces:
        # Face is a dataclass, check attributes exist
        assert hasattr(face, 'bbox'), "Each detection should have a 'bbox' attribute."
        assert hasattr(face, 'confidence'), "Each detection should have a 'confidence' attribute."
        assert hasattr(face, 'landmarks'), "Each detection should have a 'landmarks' attribute."

        bbox = face.bbox
        assert len(bbox) == 4, 'BBox should have 4 values (x1, y1, x2, y2).'

        landmarks = face.landmarks
        assert len(landmarks) == 5, 'Should have 5 landmark points.'
        assert all(len(pt) == 2 for pt in landmarks), 'Each landmark should be (x, y).'


def test_confidence_threshold(scrfd_model):
    mock_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    faces = scrfd_model.detect(mock_image)

    for face in faces:
        confidence = face.confidence
        assert confidence >= 0.5, f'Detection has confidence {confidence} below threshold 0.5'


def test_no_faces_detected(scrfd_model):
    empty_image = np.zeros((640, 640, 3), dtype=np.uint8)
    faces = scrfd_model.detect(empty_image)
    assert len(faces) == 0, 'Should detect no faces in a blank image.'


def test_different_input_sizes(scrfd_model):
    test_sizes = [(480, 640, 3), (720, 1280, 3), (1080, 1920, 3)]

    for size in test_sizes:
        mock_image = np.random.randint(0, 255, size, dtype=np.uint8)
        faces = scrfd_model.detect(mock_image)
        assert isinstance(faces, list), f'Should return list for size {size}'


@pytest.mark.parametrize('weights', [SCRFDWeights.SCRFD_2_5G_KPS, SCRFDWeights.SCRFD_10G_KPS])
def test_scrfd_larger_models_find_the_face(weights):
    faces = SCRFD(model_name=weights).detect(cv2.imread(str(AGE_ADULT)))
    assert len(faces) > 0
    _assert_landmarks_inside_box(faces[0])


def test_scrfd_decode_follows_level_row_column_anchor_order(scrfd_model):
    height, width = 64, 96
    centers, strides = [], []
    for stride in (8, 16, 32):
        for row in range(math.ceil(height / stride)):
            for col in range(math.ceil(width / stride)):
                for _ in range(2):
                    centers.append((col * stride, row * stride))
                    strides.append(stride)
    centers = np.array(centers, dtype=np.float32)
    strides = np.array(strides, dtype=np.float32)[:, None]
    n = len(centers)

    rng = np.random.default_rng(0)
    loc = rng.uniform(0, 4, (1, n, 4)).astype(np.float32)
    conf = np.ones((1, n, 1), dtype=np.float32)
    kps = rng.uniform(-2, 2, (1, n, 10)).astype(np.float32)

    scores, bboxes, landmarks = scrfd_model.postprocess([loc, conf, kps], image_size=(height, width))

    expected_boxes = np.hstack((centers - loc[0, :, :2] * strides, centers + loc[0, :, 2:] * strides))
    expected_kps = centers[:, None, :] + kps[0].reshape(n, 5, 2) * strides[:, None, :]
    assert scores.shape == (n,)
    np.testing.assert_allclose(bboxes, np.maximum(expected_boxes, 0), atol=1e-4)
    np.testing.assert_allclose(landmarks, expected_kps, atol=1e-4)


@pytest.mark.parametrize('weights', list(SCRFDWeights))
def test_scrfd_weights_come_from_scrfd_pytorch(weights):
    url = MODEL_REGISTRY[weights].url
    assert url == f'https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/{weights.value}.onnx'
    assert _mirror_url(weights, url) == f'{HF_MIRROR_URL}/{weights.value}.onnx'


def test_scrfd_preprocess_swaps_bgr_to_rgb_and_scales_by_128(scrfd_model):
    """SCRFD takes RGB input (swapRB=True) scaled by 1/128.0."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # pure red in BGR

    blob = scrfd_model.preprocess(img)

    assert blob.shape == (1, 3, 64, 64)
    assert blob.dtype == np.float32
    assert np.allclose(blob[0, 0], (255.0 - 127.5) / 128.0), 'Channel 0 should be red'
    assert np.allclose(blob[0, 1], -127.5 / 128.0)
    assert np.allclose(blob[0, 2], -127.5 / 128.0), 'Channel 2 should be blue'


@pytest.mark.parametrize('input_size', [(640, 360), (1280, 720), (360, 640)])
def test_scrfd_non_multiple_of_32_input_size(input_size):
    """16:9 sizes like 640x360 and 1280x720 (multiples of 8, not 32) run without shape mismatch."""
    image = cv2.imread(str(AGE_ADULT))
    assert image is not None

    detector = SCRFD(model_name=SCRFDWeights.SCRFD_500M_KPS, input_size=input_size, providers=['CPUExecutionProvider'])
    faces = detector.detect(image)
    square = SCRFD(model_name=SCRFDWeights.SCRFD_500M_KPS, providers=['CPUExecutionProvider']).detect(image)

    assert len(faces) > 0
    # A swapped anchor grid still returns a box, in the wrong place.
    np.testing.assert_allclose(faces[0].bbox, square[0].bbox, atol=20)
    for face in faces:
        assert face.bbox.dtype == np.float32
        assert face.landmarks.dtype == np.float32
        _assert_landmarks_inside_box(face)


@pytest.mark.parametrize('bad_size', [(0, 640), (-64, 640), (641, 361)])
def test_scrfd_rejects_invalid_input_size(bad_size):
    with pytest.raises(ValueError, match='multiples of 8'):
        SCRFD(input_size=bad_size)
