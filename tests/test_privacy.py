# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from uniface.privacy import BlurFace, EllipticalBlur

METHODS = ['gaussian', 'median', 'pixelate', 'blackout', 'elliptical']
BBOX = [40, 40, 120, 140]
SOURCE = Path(__file__).resolve().parent.parent / 'assets' / 'source'


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)


@pytest.mark.parametrize('method', METHODS)
def test_inplace_modifies_the_input_image(image, method):
    """With inplace=True the caller's array is blurred and returned."""
    original = image.copy()

    result = BlurFace(method=method).blur_regions(image, [BBOX], inplace=True)

    assert result is image
    assert not np.array_equal(image, original)


@pytest.mark.parametrize('method', METHODS)
def test_default_leaves_the_input_image_untouched(image, method):
    """Without inplace the caller's array is kept and a blurred copy is returned."""
    original = image.copy()

    result = BlurFace(method=method).blur_regions(image, [BBOX])

    assert result is not image
    assert np.array_equal(image, original)
    assert not np.array_equal(result, original)


def _full_frame_elliptical_blur(image, bboxes, blur_strength=5.0, margin=20):
    """The original whole-image EllipticalBlur, kept as the reference for the faster version."""
    image = image.copy()
    h, w = image.shape[:2]
    for bbox in bboxes:
        x1, y1, x2, y2 = map(int, bbox)
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        axes_x = (x2 - x1) // 2 + margin
        axes_y = (y2 - y1) // 2 + margin
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (51, 51), 0) / 255.0
        mask = mask[:, :, np.newaxis]
        kernel_size = max(3, int((min(axes_y, axes_x) * 2 / 7) * blur_strength)) | 1
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        image[:] = (blurred * mask + image * (1 - mask)).astype(np.uint8)
    return image


@pytest.mark.parametrize(
    ('bboxes', 'margin'),
    [
        ([[60, 40, 150, 160]], 20),  # face inside the image
        ([[-30, 10, 60, 120]], 20),  # cut by the left edge
        ([[250, 180, 360, 300]], 20),  # cut by the bottom-right corner
        ([[400, 400, 500, 500]], 20),  # fully outside the image
        ([[60, 40, 150, 160], [120, 60, 220, 190]], 20),  # two overlapping faces
        ([[100, 80, 200, 80]], 20),  # zero-height box
        ([[150, 20, 151, 180]], 0),  # 1 px wide box
    ],
)
def test_elliptical_blur_matches_full_frame_reference(bboxes, margin):
    """Blurring a shrunken copy of the region around each face stays close to blurring the whole image."""
    image = np.random.default_rng(1).integers(0, 256, size=(240, 320, 3), dtype=np.uint8)

    result = EllipticalBlur(margin=margin)(image, bboxes)

    reference = _full_frame_elliptical_blur(image, bboxes, margin=margin)
    assert np.abs(result.astype(int) - reference).max() <= 16


def test_pixelate_blocks_grow_with_the_face():
    """Fixed 15-pixel blocks leave a large face recognizable, so at most 8 blocks span it."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)

    result = BlurFace(method='pixelate').blur_regions(image, [[0, 0, 640, 640]])

    assert len(np.unique(result[0], axis=0)) <= 8


def test_median_blurs_a_large_flat_region():
    """OpenCV's median blur crashes on flat content once its kernel reaches 363 pixels."""
    image = np.full((900, 900, 3), 128, dtype=np.uint8)

    result = BlurFace(method='median').blur_regions(image, [[0, 0, 900, 900]])

    assert np.array_equal(result, image)


def _best_time(blurrer, image, bbox):
    times = []
    for _ in range(5):
        start = time.perf_counter()
        blurrer.blur_regions(image, [bbox])
        times.append(time.perf_counter() - start)
    return min(times)


@pytest.mark.parametrize('method', ['gaussian', 'elliptical', 'median'])
def test_blur_time_does_not_grow_with_the_face(method):
    """A face 8 times wider used to take 50 to 300 times longer to blur."""
    image = np.random.default_rng(0).integers(0, 256, size=(900, 900, 3), dtype=np.uint8)
    blurrer = BlurFace(method=method)

    small = _best_time(blurrer, image, [400, 400, 480, 504])
    large = _best_time(blurrer, image, [100, 30, 740, 862])

    assert large < 30 * small


@pytest.mark.parametrize('method', ['gaussian', 'elliptical'])
def test_default_blur_is_not_matched_by_face_recognition(method):
    """A face blurred with the default strength must not match another photo of the same person."""
    from uniface import RetinaFace, compute_similarity
    from uniface.recognition import EdgeFace

    detector, recognizer = RetinaFace(), EdgeFace()
    photo, other = (cv2.imread(str(SOURCE / name)) for name in ('verify_now_2014.jpg', 'verify_now_2024.jpg'))
    face, other_face = (max(detector.detect(image), key=lambda f: f.bbox[2] - f.bbox[0]) for image in (photo, other))

    blurred = BlurFace(method=method).anonymize(photo, [face])

    similarity = compute_similarity(
        recognizer.get_normalized_embedding(blurred, face.landmarks),
        recognizer.get_normalized_embedding(other, other_face.landmarks),
        normalized=True,
    )
    assert similarity < 0.3


def test_elliptical_blur_fades_out_without_a_step_on_a_very_large_face():
    """The soft edge must reach zero before the blurred region ends, or its border shows as a line."""
    checkerboard = (np.indices((1600, 1600)).sum(axis=0) % 2 * 255).astype(np.uint8)
    image = np.repeat(checkerboard[:, :, np.newaxis], 3, axis=2)

    result = EllipticalBlur()(image, [[100, 100, 1500, 1500]])

    # A 1-pixel checkerboard blurs to flat grey, so each pixel moves by 127.5 times its blend weight
    weight = np.abs(result[:, :, 0].astype(np.float32) - checkerboard) / 127.5
    assert max(np.abs(np.diff(weight, axis=axis)).max() for axis in (0, 1)) < 0.1
