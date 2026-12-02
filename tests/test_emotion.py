# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from uniface.attribute import emotion as emotion_mod  # noqa: E402
from uniface.attribute.emotion import Emotion  # noqa: E402
from uniface.constants import EmotionWeights  # noqa: E402
from uniface.detection import RetinaFace  # noqa: E402
from uniface.types import EmotionResult, Face  # noqa: E402

SOURCE = Path(__file__).resolve().parent.parent / 'assets' / 'source'


@pytest.fixture(scope='module')
def emotion_7():
    return Emotion(model_name=EmotionWeights.AFFECNET7)


@pytest.fixture(scope='module')
def emotion_8():
    return Emotion(model_name=EmotionWeights.AFFECNET8)


@pytest.fixture
def sample_face():
    landmarks = np.array(
        [
            [180.0, 200.0],
            [260.0, 200.0],
            [220.0, 245.0],
            [190.0, 290.0],
            [250.0, 290.0],
        ],
        dtype=np.float32,
    )
    return Face(
        bbox=np.array([140.0, 150.0, 300.0, 340.0], dtype=np.float32),
        confidence=0.99,
        landmarks=landmarks,
    )


def test_emotion_label_sets(emotion_7, emotion_8):
    assert len(emotion_7.emotion_labels) == 7
    assert 'Contempt' not in emotion_7.emotion_labels
    assert len(emotion_8.emotion_labels) == 8
    assert emotion_8.emotion_labels[-1] == 'Contempt'


def test_emotion_preprocess_shape_and_dtype(emotion_7, sample_face):
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    tensor = emotion_7.preprocess(image, sample_face.landmarks)

    assert isinstance(tensor, torch.Tensor)
    assert tuple(tensor.shape) == (1, 3, 112, 112)
    assert tensor.dtype == torch.float32


def test_emotion_postprocess_probabilities(emotion_7):
    logits = torch.tensor([[0.1, 4.5, -1.0, 0.2, -0.5, -1.2, 0.0]], dtype=torch.float32)
    result = emotion_7.postprocess(logits)

    assert isinstance(result, EmotionResult)
    assert result.emotion == 'Happy'
    assert 0.8 < result.confidence <= 1.0


def test_emotion_predict_updates_face(emotion_7, sample_face):
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = emotion_7(image, sample_face)

    assert isinstance(result, EmotionResult)
    assert result.emotion in emotion_7.emotion_labels
    assert 0.0 <= result.confidence <= 1.0
    assert sample_face.emotion == result.emotion
    assert sample_face.emotion_confidence == result.confidence


def test_emotion_real_happy_photo(emotion_7):
    image = cv2.imread(str(SOURCE / 'emotion_happy.jpg'))
    detector = RetinaFace()
    face = max(detector.detect(image), key=lambda f: f.confidence)

    result = emotion_7.predict(image, face)
    assert result.emotion == 'Happy'
    assert result.confidence > 0.5


@pytest.mark.parametrize(
    'bad_image',
    [
        np.random.rand(480, 640, 3).astype(np.float32),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
    ],
    ids=['float32', 'grayscale', 'bgra'],
)
def test_emotion_rejects_invalid_images(emotion_7, sample_face, bad_image):
    with pytest.raises(ValueError):
        emotion_7.predict(bad_image, sample_face)


@pytest.fixture
def no_download(monkeypatch):
    monkeypatch.setattr(emotion_mod, 'verify_model_weights', lambda *a, **k: pytest.fail('weights were downloaded'))


def test_missing_torch_raises_before_download(monkeypatch, no_download):
    monkeypatch.setitem(sys.modules, 'torch', None)
    with pytest.raises(ImportError, match=r'torch<2\.16'):
        emotion_mod.Emotion()


def test_torch_without_jit_load_raises_before_download(monkeypatch, no_download):
    fake_torch = types.ModuleType('torch')
    fake_torch.__version__ = '2.16.0'
    fake_torch.jit = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    with pytest.raises(ImportError, match=r'torch 2\.16\.0 does not provide'):
        emotion_mod.Emotion()
