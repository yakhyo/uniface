# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import uniface.stores.faiss as faiss_mod


class _DummyIndex:
    def __init__(self, d: int, ntotal: int = 0):
        self.d = d
        self.ntotal = ntotal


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
