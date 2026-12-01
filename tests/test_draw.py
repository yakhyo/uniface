# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import cv2
import numpy as np
import pytest

from uniface.draw import (
    FACE_PARSING_COLORS,
    draw_detections,
    draw_head_pose,
    draw_mesh,
    vis_parsing_maps,
)
from uniface.landmark._tessellation import (
    FACEMESH_TESSELATION_FULL,
    FACEMESH_TESSELATION_PARTIAL,
    IRIS_LEFT,
    IRIS_RIGHT,
    NUM_MESH_LANDMARKS,
)


def _reference_draw_mesh(
    image: np.ndarray,
    landmarks: np.ndarray,
    *,
    mode: str = 'partial',
    color: tuple[int, int, int] = (0, 255, 0),
    point_color: tuple[int, int, int] = (0, 220, 255),
    point_radius: int | None = None,
) -> np.ndarray:
    """Per-edge cv2.line reference implementation kept to verify pixel parity."""
    points = np.rint(np.asarray(landmarks)[:, :2]).astype(np.int32)
    mesh = points[:NUM_MESH_LANDMARKS]
    face_height = mesh[:, 1].max() - mesh[:, 1].min()
    radius = point_radius if point_radius is not None else max(1, round(face_height / 120))

    if mode in ('full', 'partial'):
        edges = FACEMESH_TESSELATION_FULL if mode == 'full' else FACEMESH_TESSELATION_PARTIAL
        for start_idx, end_idx in edges:
            cv2.line(image, points[start_idx], points[end_idx], color, 1, cv2.LINE_AA)

    if mode in ('partial', 'points'):
        for x, y in mesh:
            cv2.circle(image, (x, y), radius, point_color, -1, cv2.LINE_AA)

    for iris in (points[IRIS_LEFT], points[IRIS_RIGHT]):
        if len(iris) == 0:
            continue
        center = iris[0]
        iris_radius = round(float(np.linalg.norm(iris[1:] - center, axis=1).mean()))
        cv2.circle(image, center, max(iris_radius, 1), (60, 60, 255), 1, cv2.LINE_AA)
        for x, y in iris:
            cv2.circle(image, (x, y), max(radius, 2), (60, 60, 255), -1, cv2.LINE_AA)

    return image


def _reference_vis_parsing_maps(image: np.ndarray, segmentation_mask: np.ndarray) -> np.ndarray:
    """Original fancy-indexed palette blend kept to verify pixel parity."""
    img = np.array(image).copy().astype(np.uint8)
    mask = segmentation_mask.copy().astype(np.uint8)
    max_class = int(mask.max())
    palette = np.zeros((max(max_class + 1, len(FACE_PARSING_COLORS)), 3), dtype=np.uint8)
    palette[: len(FACE_PARSING_COLORS)] = FACE_PARSING_COLORS
    return cv2.addWeighted(img, 0.6, palette[mask], 0.4, 0)


@pytest.mark.parametrize('num_points', [468, 478])
@pytest.mark.parametrize('mode', ['full', 'partial', 'points'])
def test_draw_mesh_matches_reference_pixels(num_points, mode):
    """Batched polyline rendering must produce identical pixels to per-edge cv2.line."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(360, 480, 3), dtype=np.uint8)
    landmarks = rng.uniform(40.0, 320.0, size=(num_points, 3)).astype(np.float32)

    actual = draw_mesh(image.copy(), landmarks, mode=mode)
    expected = _reference_draw_mesh(image.copy(), landmarks, mode=mode)

    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    'bad_landmarks',
    [
        np.zeros((0, 2), dtype=np.float32),
        np.zeros((5, 2), dtype=np.float32),
        np.zeros((470, 3), dtype=np.float32),
        np.zeros((468,), dtype=np.float32),
    ],
    ids=['empty', 'five-point-detector', 'wrong-count', '1d'],
)
def test_draw_mesh_rejects_invalid_landmark_shapes(bad_landmarks):
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='landmarks must have shape'):
        draw_mesh(image, bad_landmarks)


def test_vis_parsing_maps_matches_reference_and_saves_png_and_jpg(tmp_path):
    """LUT colorization must match fancy indexing, including class IDs past 18."""
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    mask = rng.integers(0, 25, size=(120, 160), dtype=np.uint8)

    png_path = tmp_path / 'overlay.png'
    jpg_path = tmp_path / 'overlay.jpg'

    actual = vis_parsing_maps(image, mask, save_image=True, save_path=str(png_path))
    vis_parsing_maps(image, mask, save_image=True, save_path=str(jpg_path))
    expected = _reference_vis_parsing_maps(image, mask)

    assert actual is not image
    assert np.array_equal(actual, expected)
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert jpg_path.is_file() and jpg_path.stat().st_size > 0


def test_vis_parsing_maps_rejects_invalid_inputs():
    valid_img = np.zeros((64, 64, 3), dtype=np.uint8)
    valid_mask = np.zeros((64, 64), dtype=np.uint8)

    with pytest.raises(ValueError, match='uint8'):
        vis_parsing_maps(np.zeros((64, 64, 3), dtype=np.float32), valid_mask)

    with pytest.raises(ValueError, match='segmentation_mask'):
        vis_parsing_maps(valid_img, np.zeros((32, 32), dtype=np.uint8))

    with pytest.raises(ValueError, match='segmentation_mask'):
        vis_parsing_maps(valid_img, np.zeros((64, 64, 1), dtype=np.uint8))


def test_draw_detections_rejects_mismatched_sequence_lengths():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='same length'):
        draw_detections(
            image=image,
            bboxes=[[10, 10, 50, 50]],
            scores=[0.9, 0.8],
            landmarks=[[[20, 20]] * 5],
        )


def test_draw_head_pose_rejects_unknown_draw_type():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='draw_type'):
        draw_head_pose(image, [10, 10, 80, 80], 0.0, 0.0, 0.0, draw_type='axes')
