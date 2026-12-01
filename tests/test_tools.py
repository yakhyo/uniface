# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

from uniface.tracking import BYTETracker
from uniface.types import Face

TOOLS_DIR = str(Path(__file__).resolve().parent.parent / 'tools')


def _import_tool(name: str):
    added = TOOLS_DIR not in sys.path
    if added:
        sys.path.insert(0, TOOLS_DIR)
    try:
        return importlib.import_module(name)
    finally:
        if added and TOOLS_DIR in sys.path:
            sys.path.remove(TOOLS_DIR)


def test_batch_process_get_image_files_does_not_duplicate_case_variants(tmp_path):
    """Case-insensitive filesystems return each file once while keeping mixed case."""
    batch_process = _import_tool('batch_process')

    (tmp_path / 'a.jpg').write_bytes(b'x')
    (tmp_path / 'b.PNG').write_bytes(b'x')
    (tmp_path / 'c.Jpg').write_bytes(b'x')
    (tmp_path / 'notes.txt').write_bytes(b'x')

    found = batch_process.get_image_files(tmp_path, ('jpg', 'png'))

    assert [p.name for p in found] == ['a.jpg', 'b.PNG', 'c.Jpg']


def test_facemesh_cli_rejects_unknown_source_type(monkeypatch, capsys):
    """Unsupported extensions must print an error instead of calling process_image."""
    facemesh_tool = _import_tool('facemesh')

    monkeypatch.setitem(facemesh_tool.DETECTORS, 'scrfd', lambda: object())
    monkeypatch.setattr(facemesh_tool, 'FaceMesh', lambda **kwargs: object())
    monkeypatch.setattr(
        facemesh_tool,
        'process_image',
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('process_image must not run')),
    )
    monkeypatch.setattr(sys, 'argv', ['facemesh.py', '--source', 'unsupported.txt'])

    facemesh_tool.main()
    captured = capsys.readouterr().out

    assert 'Unknown source type' in captured


def test_track_assign_track_ids_is_one_to_one_and_keeps_second_stage():
    """Two tracks near one face must not overwrite a single Face.track_id."""
    track_tool = _import_tool('track')

    faces = [
        Face(bbox=np.array([10.0, 10.0, 50.0, 50.0]), confidence=0.9, landmarks=np.zeros((5, 2))),
        Face(bbox=np.array([25.0, 10.0, 65.0, 50.0]), confidence=0.8, landmarks=np.zeros((5, 2))),
    ]
    # Both predicted track centers are slightly closer to faces[0] than faces[1].
    tracks = np.array(
        [
            [8.0, 10.0, 48.0, 50.0, 1],
            [12.0, 10.0, 52.0, 50.0, 2],
        ],
        dtype=np.float32,
    )

    assigned = track_tool._assign_track_ids(faces, tracks)

    assert len(assigned) == 2
    assert {f.track_id for f in assigned} == {1, 2}

    # Verify BYTETracker keeps a track alive via a low-confidence detection below track_thresh.
    tracker = BYTETracker(track_thresh=0.6, low_thresh=0.1)
    tracker.update(np.array([[100.0, 100.0, 200.0, 200.0, 0.9]]))
    second_frame = tracker.update(np.array([[102.0, 100.0, 202.0, 200.0, 0.35]]))
    assert len(second_frame) == 1
