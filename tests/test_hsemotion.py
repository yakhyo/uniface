# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from uniface.attribute import HSEmotion
from uniface.constants import HSEmotionWeights
from uniface.detection import RetinaFace

SOURCE = Path(__file__).resolve().parent.parent / 'assets' / 'source'


@pytest.fixture(scope='module', params=list(HSEmotionWeights))
def emotion(request) -> HSEmotion:
    return HSEmotion(model_name=request.param)


@pytest.fixture(scope='module')
def detector() -> RetinaFace:
    return RetinaFace()


def test_labels_match_model_output(emotion):
    assert len(emotion.emotion_labels) == emotion.session.get_outputs()[0].shape[1]


# Contempt shifts every label after Angry, so a wrong label order fails here
@pytest.mark.parametrize('expected', ['Angry', 'Happy', 'Surprise'])
def test_predicts_photo_and_updates_face(emotion, detector, expected):
    image = cv2.imread(str(SOURCE / f'emotion_{expected.lower()}.jpg'))
    face = max(detector.detect(image), key=lambda f: f.confidence)

    result = emotion.predict(image, face)

    assert result.emotion == expected
    assert 0.0 <= result.confidence <= 1.0
    assert (face.emotion, face.emotion_confidence) == (result.emotion, result.confidence)


def test_rejects_non_uint8_image(emotion):
    with pytest.raises(ValueError):
        emotion.preprocess(np.zeros((112, 112, 3), dtype=np.float32), np.zeros((5, 2)))
