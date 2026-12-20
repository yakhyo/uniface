from __future__ import annotations

import sys
import types

import pytest

from uniface.attribute import emotion as emotion_mod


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
