# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest
import requests

from uniface import model_store
import uniface.constants as const
from uniface.model_store import _mirror_url, download_file, download_models, verify_file_hash, verify_model_weights


@pytest.fixture
def model():
    """A registry entry to exercise source resolution against."""
    return const.BlazeFaceWeights.DEFAULT


class TestMirrorUrl:
    """Mirror URL construction."""

    def test_mirror_url_shape(self, model):
        """Assert the literal URL, so a wrong repo id or revision fails the test."""
        assert _mirror_url(model, const.MODEL_REGISTRY[model].url) == (
            'https://huggingface.co/yakhyo/uniface-weights/resolve/main/blazeface.onnx'
        )

    def test_extension_follows_primary_url(self, model):
        """Not every weight is ONNX; the mirror must not hardcode the extension."""
        assert _mirror_url(model, 'https://example.com/x/affecnet7.script').endswith(f'/{model.value}.script')

    def test_mirror_names_unique_across_registry(self):
        """A basename-keyed mirror would collide; enum values are the only unique key."""
        mirrors = [_mirror_url(k, v.url) for k, v in const.MODEL_REGISTRY.items()]
        assert len(set(mirrors)) == len(const.MODEL_REGISTRY)


class TestFallback:
    """Failover behaviour across sources, with no network access."""

    def test_falls_back_to_second_source(self, model, tmp_path, monkeypatch):
        attempted = []

        def fake_download(url, dest_path, **kwargs):
            attempted.append(url)
            if len(attempted) == 1:
                raise ConnectionError('primary unreachable')
            with open(dest_path, 'wb') as f:
                f.write(b'weights')

        monkeypatch.setattr(model_store, 'download_file', fake_download)
        monkeypatch.setitem(const.MODEL_REGISTRY, model, const.ModelInfo(url='https://gh.invalid/a.onnx', sha256=''))

        path = verify_model_weights(model, root=str(tmp_path))
        assert len(attempted) == 2
        assert attempted[1].startswith(const.HF_MIRROR_URL)
        assert os.path.exists(path)

    def test_no_fallback_when_primary_succeeds(self, model, tmp_path, monkeypatch):
        attempted = []

        def fake_download(url, dest_path, **kwargs):
            attempted.append(url)
            with open(dest_path, 'wb') as f:
                f.write(b'weights')

        monkeypatch.setattr(model_store, 'download_file', fake_download)
        monkeypatch.setitem(const.MODEL_REGISTRY, model, const.ModelInfo(url='https://gh.invalid/a.onnx', sha256=''))

        verify_model_weights(model, root=str(tmp_path))
        assert attempted == ['https://gh.invalid/a.onnx']

    def test_all_sources_failing_raises(self, model, tmp_path, monkeypatch):
        def fake_download(url, dest_path, **kwargs):
            raise ConnectionError('unreachable')

        monkeypatch.setattr(model_store, 'download_file', fake_download)
        monkeypatch.setitem(const.MODEL_REGISTRY, model, const.ModelInfo(url='https://gh.invalid/a.onnx', sha256=''))

        with pytest.raises(ConnectionError, match='GH Releases and HF Mirror'):
            verify_model_weights(model, root=str(tmp_path))

    def test_unknown_model_still_raises_value_error(self, tmp_path):
        class Bogus(str, Enum):
            X = 'bogus'

        with pytest.raises(ValueError, match='Unknown model identifier'):
            verify_model_weights(Bogus.X, root=str(tmp_path))


def test_concurrent_verify_and_duplicate_download_models_do_not_race(model, tmp_path, monkeypatch):
    """Concurrent verification of a corrupted cache file must download once without racing."""
    good_bytes = b'verified-weights'
    good_hash = hashlib.sha256(good_bytes).hexdigest()
    monkeypatch.setenv('UNIFACE_CACHE_DIR', str(tmp_path))
    monkeypatch.setitem(const.MODEL_REGISTRY, model, const.ModelInfo(url='https://gh.invalid/a.onnx', sha256=good_hash))

    cached = tmp_path / f'{model.value}.onnx'
    cached.write_bytes(b'corrupted-bytes')

    downloads = 0
    started = threading.Event()

    def fake_download(url, dest_path, **kwargs):
        nonlocal downloads
        downloads += 1
        started.set()
        with open(dest_path, 'wb') as fh:
            fh.write(good_bytes)

    monkeypatch.setattr(model_store, 'download_file', fake_download)

    paths = download_models([model, model], max_workers=2)
    assert paths == {model: str(cached)}
    assert downloads == 1

    # Also exercise independent callers racing on verify_model_weights directly.
    cached.write_bytes(b'corrupted-again')
    downloads = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(verify_model_weights, model, root=str(tmp_path)) for _ in range(4)]
        results = [f.result() for f in futures]

    assert results == [str(cached)] * 4
    assert downloads == 1


def test_download_file_closes_response_on_http_error(tmp_path, monkeypatch):
    """Streaming responses must be closed even when raise_for_status fails."""
    closed = False

    class FakeResponse:
        def __init__(self):
            self.headers = {'content-length': '4'}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def raise_for_status(self):
            raise requests.HTTPError('503 Service Unavailable')

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: FakeResponse())

    with pytest.raises(ConnectionError):
        download_file('https://gh.invalid/a.onnx', str(tmp_path / 'a.onnx'), max_retries=1)

    assert closed


def test_invalid_max_retries_raises_value_error(model, tmp_path):
    with pytest.raises(ValueError, match='max_retries'):
        download_file('https://gh.invalid/a.onnx', str(tmp_path / 'a.onnx'), max_retries=0)

    with pytest.raises(ValueError, match='max_retries'):
        verify_model_weights(model, root=str(tmp_path), max_retries=0)

    with pytest.raises(ValueError, match='max_retries'):
        download_models([model], max_retries=0)


def test_verify_file_hash_is_case_insensitive(tmp_path):
    sample = tmp_path / 'sample.bin'
    sample.write_bytes(b'uniface')
    upper_digest = hashlib.sha256(b'uniface').hexdigest().upper()

    assert verify_file_hash(str(sample), upper_digest)


def test_non_onnx_modules_import_without_onnxruntime():
    """Optional onnxruntime must not block draw, privacy, tracking, or cache imports."""
    script = (
        'import sys\n'
        'sys.modules["onnxruntime"] = None\n'
        'import numpy as np\n'
        'import uniface\n'
        'from uniface.draw import draw_mesh\n'
        'from uniface.privacy import BlurFace\n'
        'from uniface.tracking import BYTETracker\n'
        'from uniface.onnx_utils import get_available_providers\n'
        'draw_mesh(np.zeros((64, 64, 3), dtype=np.uint8), np.zeros((468, 2), dtype=np.float32))\n'
        'BlurFace().blur_regions(np.zeros((64, 64, 3), dtype=np.uint8), [[10, 10, 30, 30]])\n'
        'BYTETracker().update(np.empty((0, 5)))\n'
        'try:\n'
        '    get_available_providers()\n'
        'except ImportError as exc:\n'
        '    assert "uniface[cpu]" in str(exc)\n'
        'else:\n'
        '    raise AssertionError("Expected ImportError when onnxruntime is missing")\n'
    )
    repo_root = Path(__file__).resolve().parent.parent

    subprocess.run([sys.executable, '-c', script], cwd=repo_root, check=True, capture_output=True, text=True)
