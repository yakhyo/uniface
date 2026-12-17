# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface.draw import draw_detections, draw_gaze, draw_head_pose, draw_quality_score, vis_parsing_maps


def test_vis_parsing_maps_rejects_non_uint8_image():
    mask = np.zeros((64, 64), dtype=np.uint8)

    with pytest.raises(ValueError, match='uint8'):
        vis_parsing_maps(np.zeros((64, 64, 3), dtype=np.float32), mask)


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


@pytest.mark.parametrize(
    'draw',
    [
        lambda image, bbox: draw_gaze(image, bbox, 0.1, 0.2, draw_bbox=True),
        lambda image, bbox: draw_head_pose(image, bbox, 10.0, 20.0, 5.0, draw_bbox=True),
        lambda image, bbox: draw_quality_score(image, bbox, 0.8, draw_bbox=True),
    ],
    ids=['gaze', 'head_pose', 'quality'],
)
def test_draw_accepts_a_detection_row_with_a_score(draw):
    """A `[x1, y1, x2, y2, score]` row must draw the same as the 4-value box."""
    row = np.array([20, 20, 80, 80, 0.9], dtype=np.float32)
    from_box = np.zeros((100, 100, 3), dtype=np.uint8)
    from_row = np.zeros((100, 100, 3), dtype=np.uint8)

    draw(from_box, row[:4])
    draw(from_row, row)

    assert from_box.any()
    np.testing.assert_array_equal(from_row, from_box)
