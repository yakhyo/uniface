# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface.draw import (
    draw_corner_bbox,
    draw_detections,
    draw_gaze,
    draw_head_pose,
    draw_landmarks,
    draw_quality_score,
    draw_text_label,
    vis_parsing_maps,
)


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


def test_draw_corner_bbox_rounds_corners_unless_roundness_is_zero():
    rounded = np.zeros((200, 200, 3), dtype=np.uint8)
    square = np.zeros((200, 200, 3), dtype=np.uint8)

    draw_corner_bbox(rounded, [10, 10, 190, 190])
    draw_corner_bbox(square, [10, 10, 190, 190], roundness=0)

    assert not rounded[10, 10].any()  # the arc cuts across the box corner
    assert square[10, 10].any()
    assert tuple(rounded[10, 40]) == (61, 197, 255)  # middle of the top-left arm, default amber


def test_draw_detections_draws_amber_keypoints_over_a_dark_ring():
    image = np.full((200, 200, 3), 255, dtype=np.uint8)

    draw_detections(image=image, bboxes=[[20, 20, 180, 180]], scores=[0.9], landmarks=[[[100, 100]] * 5])

    assert tuple(image[100, 100]) == (61, 197, 255)  # the box amber, not one of five point colors
    ring = image[100, 105]  # the dot radius is 3 here, its ring about 4.4
    assert ring.min() == ring.max() < 255  # a grey shade: the ring darkens the white just outside the dot


def test_draw_landmarks_draws_each_point_and_ignores_depth():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    points = np.array([[50, 50, 9.0], [150, 150, -4.0]])  # (N, 3): the third column is depth

    out = draw_landmarks(image, points, color=(0, 255, 0))

    assert out is image
    assert tuple(image[50, 50]) == tuple(image[150, 150]) == (0, 255, 0)
    assert not image[100, 100].any()


def test_draw_text_label_stays_inside_the_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    draw_text_label(image, 'ID:1', 90, 0, bg_color=(0, 255, 0))  # the box top-right corner, at the image edge

    assert image[0].any()  # moved down into the image, not drawn above it
    assert image[:, 99].any()  # and left, so it is not cut at the right edge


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


def test_face_weights_scale_line_and_dots_with_face_size():
    from uniface.draw import _face_weights

    image = np.zeros((2160, 3840, 3), dtype=np.uint8)  # image-size thickness is 9

    assert _face_weights(image, [0, 0, 720, 720]) == (9, 10)  # a face a third of the image tall keeps it
    assert _face_weights(image, [0, 0, 40, 40]) == (2, 2)  # a small face is not buried under 9 px lines
    assert _face_weights(image, [5, 5, 5, 5]) == (2, 1)  # never thinner than 2 px, so brackets keep their shape


def test_draw_gaze_starts_an_arrow_at_each_eye_when_given_landmarks():
    from uniface.draw import _POSE_COLOR

    eyes = np.array([[80, 90], [120, 90], [100, 110], [85, 130], [115, 130]], dtype=np.float32)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    draw_gaze(image, [50, 50, 150, 150], 0.0, -0.5, landmarks=eyes, draw_bbox=False, draw_angles=False)

    # yaw -0.5 rad points right: one arrow runs from each eye towards +x, nothing to the left of them
    assert np.abs(image[90, 140].astype(int) - _POSE_COLOR).max() < 40
    assert np.abs(image[90, 100].astype(int) - _POSE_COLOR).max() < 40
    assert not image[90, 50:70].any()

    centered = np.zeros_like(image)
    draw_gaze(centered, [50, 50, 150, 150], 0.0, -0.5, draw_bbox=False, draw_angles=False)
    assert np.abs(centered[100, 120].astype(int) - _POSE_COLOR).max() < 40  # no landmarks: from the box centre


def test_draw_head_pose_cube_draws_the_looking_face_in_cyan_over_a_light_fill():
    from uniface.draw import _POSE_COLOR, draw_head_pose_cube

    image = np.zeros((200, 200, 3), dtype=np.uint8)
    draw_head_pose_cube(image, [50, 50, 150, 150], 0.0, 0.0, 0.0)

    assert np.abs(image[50, 100].astype(int) - _POSE_COLOR).max() < 40  # the front edge
    inside = image[100, 100].astype(int)
    assert 0 < inside[1] < 120 and inside[0] > inside[2]  # a light cyan fill, not an opaque square
