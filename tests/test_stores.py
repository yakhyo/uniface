# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import uniface.stores.faiss as faiss_mod


class _DummyIndex:
    def __init__(self, d: int, ntotal: int = 0):
        self.d = d
        self.ntotal = ntotal

    def add(self, vec: np.ndarray) -> None:
        assert vec.shape == (1, self.d)
        self.ntotal += 1

    def search(self, vec: np.ndarray, k: int):
        assert vec.shape == (1, self.d)
        return np.array([[0.95]], dtype=np.float32), np.array([[0]], dtype=np.int64)


def test_faiss_load_rejects_mismatched_dimension_and_metadata_count(tmp_path, monkeypatch):
    """A mismatched index would otherwise load and fail later inside FAISS search."""
    fake_faiss = SimpleNamespace(IndexFlatIP=lambda d: _DummyIndex(d), read_index=lambda _: _DummyIndex(128, 2))
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: fake_faiss)

    store = faiss_mod.FAISS(embedding_size=512, db_path=str(tmp_path))
    (tmp_path / 'faiss_index.bin').write_bytes(b'dummy')
    (tmp_path / 'metadata.json').write_text(json.dumps([{'id': 1}, {'id': 2}]), encoding='utf-8')

    with pytest.raises(RuntimeError, match='dimension'):
        store.load()

    fake_faiss.read_index = lambda _: _DummyIndex(512, 3)
    with pytest.raises(RuntimeError, match='metadata length'):
        store.load()


def test_faiss_validates_dimensions_and_metadata(tmp_path, monkeypatch):
    fake_faiss = SimpleNamespace(IndexFlatIP=lambda d: _DummyIndex(d))
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: fake_faiss)

    with pytest.raises(ValueError, match='embedding_size'):
        faiss_mod.FAISS(embedding_size=0, db_path=str(tmp_path))

    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))

    with pytest.raises(TypeError, match='metadata must be a dict'):
        store.add(np.ones(4, dtype=np.float32), 'not-a-dict')  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='Expected embedding of size 4'):
        store.add(np.ones(8, dtype=np.float32), {'id': 1})

    with pytest.raises(ValueError, match='Expected embedding of size 4'):
        store.search(np.ones(8, dtype=np.float32))


def test_faiss_save_is_atomic_on_unserializable_metadata(tmp_path, monkeypatch):
    """A failed save must not overwrite the existing index or truncate metadata.json."""

    def write_index(idx, path):
        with open(path, 'wb') as fh:
            fh.write(f'ntotal={idx.ntotal}'.encode())

    def read_index(path):
        with open(path, 'rb') as fh:
            text = fh.read().decode()
        return _DummyIndex(4, int(text.split('=')[1]))

    fake_faiss = SimpleNamespace(IndexFlatIP=lambda d: _DummyIndex(d), write_index=write_index, read_index=read_index)
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: fake_faiss)

    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    store.add(np.ones(4, dtype=np.float32), {'person_id': 'alice'})
    store.save()

    store.add(np.ones(4, dtype=np.float32), {'person_id': 'bob', 'bad': {1, 2}})
    with pytest.raises(TypeError):
        store.save()

    # The previous snapshot on disk must still load cleanly with no leftover temp files.
    reloaded = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    assert reloaded.load() is True
    assert reloaded.size == 1
    assert reloaded.metadata == [{'person_id': 'alice'}]
    assert not list(tmp_path.glob('*.tmp'))
