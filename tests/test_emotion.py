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

from uniface.attribute import emotion as emotion_mod
from uniface.attribute.emotion import Emotion
from uniface.constants import EmotionWeights
from uniface.detection import RetinaFace
from uniface.types import EmotionResult, Face

try:
    import torch
except ImportError:
    torch = None

# Emotion checks for torch.jit.load before it downloads weights
HAS_TORCHSCRIPT = callable(getattr(getattr(torch, 'jit', None), 'load', None))
SOURCE = Path(__file__).resolve().parent.parent / 'assets' / 'source'


@pytest.fixture
def emotion_7(monkeypatch: pytest.MonkeyPatch) -> Emotion:
    """Test labels and tensor transforms without downloading or loading either model."""
    if not HAS_TORCHSCRIPT:
        pytest.skip('Emotion needs torch.jit.load, removed in PyTorch 2.16')
    monkeypatch.setattr('uniface.attribute.emotion.verify_model_weights', lambda _: '')
    monkeypatch.setattr(Emotion, '_initialize_model', lambda self: None)
    return Emotion(model_name=EmotionWeights.AFFECNET7)


@pytest.fixture(scope='module')
def trained_emotion() -> Emotion:
    if not HAS_TORCHSCRIPT:
        pytest.skip('Emotion needs torch.jit.load, removed in PyTorch 2.16')
    return Emotion(model_name=EmotionWeights.AFFECNET7)


@pytest.fixture
def sample_face() -> Face:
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


def test_emotion_label_sets(emotion_7: Emotion) -> None:
    emotion_8 = Emotion(model_name=EmotionWeights.AFFECNET8)
    assert len(emotion_7.emotion_labels) == 7
    assert 'Contempt' not in emotion_7.emotion_labels
    assert len(emotion_8.emotion_labels) == 8
    assert emotion_8.emotion_labels[-1] == 'Contempt'


def test_emotion_preprocess_shape_and_dtype(emotion_7: Emotion, sample_face: Face) -> None:
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    tensor = emotion_7.preprocess(image, sample_face.landmarks)

    assert isinstance(tensor, torch.Tensor)
    assert tuple(tensor.shape) == (1, 3, 112, 112)
    assert tensor.dtype == torch.float32


def test_emotion_postprocess_probabilities(emotion_7: Emotion) -> None:
    logits = torch.tensor([[0.1, 4.5, -1.0, 0.2, -0.5, -1.2, 0.0]], dtype=torch.float32)
    result = emotion_7.postprocess(logits)

    assert isinstance(result, EmotionResult)
    assert result.emotion == 'Happy'
    assert 0.8 < result.confidence <= 1.0


def test_emotion_predict_updates_face(trained_emotion: Emotion, sample_face: Face) -> None:
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = trained_emotion(image, sample_face)

    assert isinstance(result, EmotionResult)
    assert result.emotion in trained_emotion.emotion_labels
    assert 0.0 <= result.confidence <= 1.0
    assert sample_face.emotion == result.emotion
    assert sample_face.emotion_confidence == result.confidence


def test_emotion_real_happy_photo(trained_emotion: Emotion) -> None:
    image = cv2.imread(str(SOURCE / 'emotion_happy.jpg'))
    detector = RetinaFace()
    face = max(detector.detect(image), key=lambda f: f.confidence)

    result = trained_emotion.predict(image, face)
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
def test_emotion_rejects_invalid_images(emotion_7: Emotion, sample_face: Face, bad_image: np.ndarray) -> None:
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
