# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import onnxruntime as ort
import pytest

from uniface import onnx_utils
from uniface.constants import SCRFDWeights
from uniface.detection import SCRFD, RetinaFace, YOLOv8Face

SOURCE = Path(__file__).resolve().parent.parent / 'assets' / 'source'
COREML, CUDA, CPU = 'CoreMLExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'
MLPROGRAM = (COREML, {'ModelFormat': 'MLProgram'})


@pytest.fixture
def requested(monkeypatch):
    """Return the providers create_onnx_session asks ONNX Runtime for, without loading a model."""
    session = MagicMock()
    monkeypatch.setattr(onnx_utils.ort, 'InferenceSession', session)
    monkeypatch.setattr(onnx_utils.ort, '__version__', '1.21.0')

    def run(available=(COREML, CPU), **kwargs):
        monkeypatch.setattr(onnx_utils, 'get_available_providers', lambda: list(available))
        onnx_utils.create_onnx_session('model.onnx', **kwargs)
        return session.call_args.kwargs['providers']

    return run


def test_coreml_false_only_changes_automatic_selection(requested):
    assert requested() == [COREML, CPU]
    assert requested(coreml=False) == [CPU]
    assert requested(coreml=False, available=(CUDA, CPU)) == [CUDA, CPU]
    assert requested(coreml=False, providers=[COREML]) == [COREML]


def test_input_size_selects_mlprogram(requested):
    assert requested(input_size=(640, 480)) == [MLPROGRAM, CPU]
    assert requested(input_size=(640, 480), providers=[COREML]) == [MLPROGRAM]
    assert requested(input_size=(640, 480), available=(CUDA, CPU)) == [CUDA, CPU]


@pytest.mark.parametrize('input_size', [(500, 640), (640, 360)])
def test_input_size_not_a_multiple_of_32_uses_cpu(requested, input_size):
    assert requested(input_size=input_size) == [CPU]
    assert requested(input_size=input_size, providers=[COREML]) == [CPU]


def test_input_size_uses_cpu_before_onnxruntime_1_21(requested, monkeypatch):
    monkeypatch.setattr(onnx_utils.ort, '__version__', '1.20.1')
    assert requested(input_size=(640, 640)) == [CPU]


@pytest.mark.skipif(COREML not in ort.get_available_providers(), reason='needs CoreML')
@pytest.mark.parametrize(
    ('detector', 'kwargs'),
    [
        (RetinaFace, {}),
        (RetinaFace, {'input_size': (800, 608)}),
        (SCRFD, {'model_name': SCRFDWeights.SCRFD_500M_KPS}),
        (YOLOv8Face, {}),
    ],
)
def test_coreml_detections_match_cpu(detector, kwargs):
    image = cv2.imread(str(SOURCE / 'detect_group.jpg'))
    expected = detector(providers=[CPU], **kwargs).detect(image)
    faces = detector(**kwargs).detect(image)

    assert len(faces) == len(expected) > 0
    for face, reference in zip(faces, expected, strict=True):
        np.testing.assert_allclose(face.bbox, reference.bbox, atol=0.1)
        np.testing.assert_allclose(face.landmarks, reference.landmarks, atol=0.1)
        assert face.confidence == pytest.approx(reference.confidence, abs=1e-3)
