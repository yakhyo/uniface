# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import pickle
import time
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


def _write_index(idx, path):
    with open(path, 'wb') as fh:
        fh.write(f'ntotal={idx.ntotal}'.encode())


def _read_index(path):
    with open(path, 'rb') as fh:
        text = fh.read().decode()
    return _DummyIndex(4, int(text.split('=')[1]))


_FILE_BACKED_FAISS = SimpleNamespace(IndexFlatIP=_DummyIndex, write_index=_write_index, read_index=_read_index)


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


def test_faiss_rejects_wrong_embedding_size(tmp_path, monkeypatch):
    fake_faiss = SimpleNamespace(IndexFlatIP=lambda d: _DummyIndex(d))
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: fake_faiss)

    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    store.add(np.ones(4, dtype=np.float32), {'id': 1})

    with pytest.raises(ValueError, match='size 4'):
        store.add(np.ones(8, dtype=np.float32), {'id': 2})

    with pytest.raises(ValueError, match='size 4'):
        store.search(np.ones(8, dtype=np.float32))


def test_faiss_save_keeps_saved_files_when_metadata_is_unserializable(tmp_path, monkeypatch):
    """A failed save must not overwrite the existing index or truncate metadata.json."""

    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: _FILE_BACKED_FAISS)

    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    store.add(np.ones(4, dtype=np.float32), {'person_id': 'alice'})
    store.save()

    store.add(np.ones(4, dtype=np.float32), {'person_id': 'bob', 'bad': {1, 2}})
    with pytest.raises(TypeError):
        store.save()

    reloaded = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    assert reloaded.load() is True
    assert reloaded.size == 1
    assert reloaded.metadata == [{'person_id': 'alice'}]


def test_faiss_save_keeps_saved_files_when_the_metadata_write_fails(tmp_path, monkeypatch):
    """The saved index must not be replaced before the metadata is written, or the pair no longer loads."""
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: _FILE_BACKED_FAISS)

    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    store.add(np.ones(4, dtype=np.float32), {'person_id': 'alice'})
    store.save()

    def disk_full(*args, **kwargs):
        raise OSError('No space left on device')

    store.add(np.ones(4, dtype=np.float32), {'person_id': 'bob'})
    with monkeypatch.context() as patch:
        patch.setattr(faiss_mod, 'open', disk_full, raising=False)
        with pytest.raises(OSError, match='No space left'):
            store.save()

    reloaded = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    assert reloaded.load() is True
    assert reloaded.metadata == [{'person_id': 'alice'}]


def test_faiss_add_runs_one_thread_at_a_time(tmp_path, monkeypatch):
    """faiss indexes are not safe for concurrent writes: overlapping add() calls corrupt the heap."""

    class ExclusiveIndex(_DummyIndex):
        busy = overlapped = False

        def add(self, vec):
            self.overlapped |= self.busy
            self.busy = True
            time.sleep(0.001)
            super().add(vec)
            self.busy = False

    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: SimpleNamespace(IndexFlatIP=ExclusiveIndex))
    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.add(np.ones(4, dtype=np.float32), {'id': i}), range(40)))

    assert not store.index.overlapped
    assert store.size == len(store.metadata) == 40


@pytest.mark.parametrize('clone', [lambda store: pickle.loads(pickle.dumps(store)), copy.deepcopy])
def test_faiss_store_can_be_pickled_and_deep_copied(tmp_path, monkeypatch, clone):
    """The store's lock cannot be copied, so a copy has to get a lock of its own."""
    monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: _FILE_BACKED_FAISS)
    store = faiss_mod.FAISS(embedding_size=4, db_path=str(tmp_path))
    store.add(np.ones(4, dtype=np.float32), {'person_id': 'alice'})

    copied = clone(store)
    copied.add(np.ones(4, dtype=np.float32), {'person_id': 'bob'})

    assert copied.metadata == [{'person_id': 'alice'}, {'person_id': 'bob'}]
    assert store.metadata == [{'person_id': 'alice'}]


class _NumpyIndex:
    """A stand-in for `faiss.IndexFlatIP` that really stores, searches and removes vectors."""

    def __init__(self, d: int):
        self.d = d
        self.vectors = np.empty((0, d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add(self, vec: np.ndarray) -> None:
        self.vectors = np.vstack([self.vectors, vec])

    def search(self, vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.vectors @ vec[0]
        order = np.argsort(-scores)[:k]
        return scores[order][None], order[None]

    def remove_ids(self, ids: np.ndarray) -> None:
        self.vectors = np.delete(self.vectors, ids, axis=0)


@pytest.fixture(params=['numpy stand-in', 'real faiss'])
def store(request, tmp_path, monkeypatch):
    """A store on the stand-in index, and on real faiss where it is installed."""
    if request.param == 'real faiss':
        pytest.importorskip('faiss')
    else:
        fake_faiss = SimpleNamespace(IndexFlatIP=_NumpyIndex, IDSelectorBatch=lambda ids: ids)
        monkeypatch.setattr(faiss_mod, '_import_faiss', lambda: fake_faiss)
    return faiss_mod.FAISS(embedding_size=8, db_path=str(tmp_path))


def test_faiss_search_returns_the_closest_entry_above_the_threshold(store):
    assert store.search(np.eye(8, dtype=np.float32)[0]) == (None, 0.0)

    store.add(np.eye(8, dtype=np.float32)[0], {'person_id': 'alice'})
    store.add(np.eye(8, dtype=np.float32)[1], {'person_id': 'bob'})

    query = np.array([0.1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    result, similarity = store.search(query / np.linalg.norm(query))
    assert result == {'person_id': 'bob'}
    assert similarity == pytest.approx(0.995, abs=1e-3)

    # Nothing in the store is close to this direction
    result, similarity = store.search(np.eye(8, dtype=np.float32)[5])
    assert result is None
    assert similarity == pytest.approx(0.0, abs=1e-6)


def test_faiss_remove_keeps_vectors_and_metadata_aligned(store):
    """After a removal, every remaining vector must still return its own metadata."""
    people = ['alice', 'bob', 'alice', 'carol', 'dave']
    for i, person in enumerate(people):
        store.add(np.eye(8, dtype=np.float32)[i], {'person_id': person})

    assert store.remove('person_id', 'nobody') == 0
    assert store.remove('person_id', 'alice') == 2

    assert store.size == len(store.metadata) == 3
    for i, person in enumerate(people):
        result, similarity = store.search(np.eye(8, dtype=np.float32)[i])
        if person == 'alice':
            assert result is None
        else:
            assert result == {'person_id': person}
            assert similarity == pytest.approx(1.0)
