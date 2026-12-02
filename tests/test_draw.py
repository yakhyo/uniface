# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import numpy as np
import pytest

from uniface.draw import draw_detections, draw_head_pose, vis_parsing_maps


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
