# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from uniface import compute_similarity, face_alignment
from uniface.common import letterbox_resize, resize_image
from uniface.face_utils import bbox_center_alignment, estimate_norm


@pytest.fixture
def mock_image():
    """Create a mock 640x640 BGR image."""
    return np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)


@pytest.fixture
def mock_landmarks():
    """Create mock 5-point facial landmarks.

    Standard positions for a face roughly centered at (112/2, 112/2).
    """
    return np.array(
        [
            [38.2946, 51.6963],  # Left eye
            [73.5318, 51.5014],  # Right eye
            [56.0252, 71.7366],  # Nose
            [41.5493, 92.3655],  # Left mouth corner
            [70.7299, 92.2041],  # Right mouth corner
        ],
        dtype=np.float32,
    )


# compute_similarity tests
def test_compute_similarity_same_embedding():
    """Test that similarity of an embedding with itself is 1.0."""
    embedding = np.random.randn(1, 512).astype(np.float32)
    embedding = embedding / np.linalg.norm(embedding)  # Normalize

    similarity = compute_similarity(embedding, embedding)
    assert np.isclose(similarity, 1.0, atol=1e-5), f'Self-similarity should be 1.0, got {similarity}'


def test_compute_similarity_range():
    """Test that similarity is always in the range [-1, 1]."""
    # Test with multiple random embeddings
    for _ in range(10):
        emb1 = np.random.randn(1, 512).astype(np.float32)
        emb2 = np.random.randn(1, 512).astype(np.float32)

        # Normalize
        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)

        similarity = compute_similarity(emb1, emb2)
        assert -1.0 <= similarity <= 1.0, f'Similarity should be in [-1, 1], got {similarity}'


def test_compute_similarity_orthogonal():
    """Test that orthogonal embeddings have similarity close to 0."""
    # Create orthogonal embeddings
    emb1 = np.zeros((1, 512), dtype=np.float32)
    emb1[0, 0] = 1.0  # [1, 0, 0, ..., 0]

    emb2 = np.zeros((1, 512), dtype=np.float32)
    emb2[0, 1] = 1.0  # [0, 1, 0, ..., 0]

    similarity = compute_similarity(emb1, emb2)
    assert np.isclose(similarity, 0.0, atol=1e-5), f'Orthogonal embeddings should have similarity 0.0, got {similarity}'


def test_compute_similarity_opposite():
    """Test that opposite embeddings have similarity close to -1."""
    emb1 = np.ones((1, 512), dtype=np.float32)
    emb1 = emb1 / np.linalg.norm(emb1)

    emb2 = -emb1  # Opposite direction

    similarity = compute_similarity(emb1, emb2)
    assert np.isclose(similarity, -1.0, atol=1e-5), f'Opposite embeddings should have similarity -1.0, got {similarity}'


def test_compute_similarity_symmetry():
    """Test that similarity(A, B) == similarity(B, A)."""
    emb1 = np.random.randn(1, 512).astype(np.float32)
    emb2 = np.random.randn(1, 512).astype(np.float32)

    # Normalize
    emb1 = emb1 / np.linalg.norm(emb1)
    emb2 = emb2 / np.linalg.norm(emb2)

    sim_12 = compute_similarity(emb1, emb2)
    sim_21 = compute_similarity(emb2, emb1)

    assert np.isclose(sim_12, sim_21), 'Similarity should be symmetric'


def test_compute_similarity_dtype():
    """Test that compute_similarity returns a float."""
    emb1 = np.random.randn(1, 512).astype(np.float32)
    emb2 = np.random.randn(1, 512).astype(np.float32)

    # Normalize
    emb1 = emb1 / np.linalg.norm(emb1)
    emb2 = emb2 / np.linalg.norm(emb2)

    similarity = compute_similarity(emb1, emb2)
    assert isinstance(similarity, float | np.floating), f'Similarity should be float, got {type(similarity)}'


# face_alignment tests
def test_face_alignment_output_shape(mock_image, mock_landmarks):
    """Test that face_alignment produces output with the correct shape."""
    aligned, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))

    assert aligned.shape == (112, 112, 3), f'Expected shape (112, 112, 3), got {aligned.shape}'


def test_face_alignment_dtype(mock_image, mock_landmarks):
    """Test that aligned face has the correct data type."""
    aligned, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))

    assert aligned.dtype == np.uint8, f'Expected uint8, got {aligned.dtype}'


def test_face_alignment_different_sizes(mock_image, mock_landmarks):
    """Test face alignment with different output sizes."""
    # Only test sizes that are multiples of 112 or 128 as required by the function
    test_sizes = [(112, 112), (128, 128), (224, 224)]

    for size in test_sizes:
        aligned, _ = face_alignment(mock_image, mock_landmarks, image_size=size)
        assert aligned.shape == (*size, 3), f'Failed for size {size}'


def test_face_alignment_consistency(mock_image, mock_landmarks):
    """Test that the same input produces the same aligned face."""
    aligned1, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))
    aligned2, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))

    assert np.allclose(aligned1, aligned2), 'Same input should produce same aligned face'


def test_face_alignment_landmarks_as_list(mock_image):
    """Test that landmarks can be passed as a list of lists (converted to array)."""
    landmarks_list = [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]

    # Convert list to numpy array before passing to face_alignment
    landmarks_array = np.array(landmarks_list, dtype=np.float32)
    aligned, _ = face_alignment(mock_image, landmarks_array, image_size=(112, 112))
    assert aligned.shape == (112, 112, 3), 'Should work with landmarks as array'


def test_face_alignment_value_range(mock_image, mock_landmarks):
    """Test that aligned face pixel values are in valid range [0, 255]."""
    aligned, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))

    assert np.all(aligned >= 0), 'Pixel values should be >= 0'
    assert np.all(aligned <= 255), 'Pixel values should be <= 255'


def test_face_alignment_not_all_zeros(mock_image, mock_landmarks):
    """Test that aligned face is not all zeros (actual transformation occurred)."""
    aligned, _ = face_alignment(mock_image, mock_landmarks, image_size=(112, 112))

    # At least some pixels should be non-zero
    assert np.any(aligned > 0), 'Aligned face should have some non-zero pixels'


def test_face_alignment_from_different_positions(mock_image):
    """Test alignment with landmarks at different positions in the image."""
    # Landmarks at different positions
    positions = [
        np.array(
            [[100, 100], [150, 100], [125, 130], [110, 150], [140, 150]],
            dtype=np.float32,
        ),
        np.array(
            [[300, 200], [350, 200], [325, 230], [310, 250], [340, 250]],
            dtype=np.float32,
        ),
        np.array(
            [[500, 400], [550, 400], [525, 430], [510, 450], [540, 450]],
            dtype=np.float32,
        ),
    ]

    for landmarks in positions:
        aligned, _ = face_alignment(mock_image, landmarks, image_size=(112, 112))
        assert aligned.shape == (112, 112, 3), f'Failed for landmarks at {landmarks[0]}'


def test_face_alignment_landmark_count(mock_image):
    """Test that face_alignment works specifically with 5-point landmarks."""
    # Standard 5-point landmarks
    landmarks_5pt = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )

    aligned, _ = face_alignment(mock_image, landmarks_5pt, image_size=(112, 112))
    assert aligned.shape == (112, 112, 3), 'Should work with 5-point landmarks'


def test_compute_similarity_with_recognition_embeddings():
    """Test compute_similarity with realistic embedding dimensions."""
    # Simulate ArcFace/MobileFace/SphereFace embeddings (512-dim)
    emb1 = np.random.randn(1, 512).astype(np.float32)
    emb2 = np.random.randn(1, 512).astype(np.float32)

    # Normalize (as done in get_normalized_embedding)
    emb1 = emb1 / np.linalg.norm(emb1)
    emb2 = emb2 / np.linalg.norm(emb2)

    similarity = compute_similarity(emb1, emb2)

    # Should be a valid similarity score
    assert -1.0 <= similarity <= 1.0
    assert isinstance(similarity, float | np.floating)


# estimate_norm landmark-count validation
def test_estimate_norm_accepts_five_points(mock_landmarks):
    """estimate_norm should accept the 5-point alignment template."""
    matrix, inverse_matrix = estimate_norm(mock_landmarks)

    assert matrix.shape == (2, 3)
    assert inverse_matrix.shape == (2, 3)


def test_estimate_norm_rejects_six_points():
    """A 6-keypoint layout (e.g. BlazeFace) cannot be fitted to the alignment template.

    Must raise ValueError, not AssertionError: asserts are stripped under `python -O`,
    which would let the mismatch fall through to an opaque NumPy matmul error.
    """
    six_points = np.zeros((6, 2), dtype=np.float32)

    with pytest.raises(ValueError, match='requires 5 alignment landmarks'):
        estimate_norm(six_points)


def test_estimate_norm_error_names_the_constraint():
    """The error should tell the caller which detectors are unusable and why."""
    with pytest.raises(ValueError, match='supports_alignment'):
        estimate_norm(np.zeros((3, 2), dtype=np.float32))


def test_face_alignment_rejects_six_points(mock_image):
    """The rejection should propagate through face_alignment, the public entry point."""
    with pytest.raises(ValueError, match='requires 5 alignment landmarks'):
        face_alignment(mock_image, np.zeros((6, 2), dtype=np.float32))


@pytest.mark.parametrize('shape', [(1, 1000, 3), (1000, 1, 3)])
def test_resize_helpers_handle_extreme_aspect_ratios(shape):
    """A side that would round down to 0 pixels is kept at 1 pixel instead of crashing cv2.resize."""
    thin = np.zeros(shape, dtype=np.uint8)

    canvas, factors = resize_image(thin, target_shape=(640, 640))
    assert canvas.shape == (640, 640, 3)
    assert min(factors) > 0

    blob, scale, _ = letterbox_resize(thin, target_size=640)
    assert blob.shape == (1, 3, 640, 640)
    assert scale > 0


def test_resize_image_reports_the_scale_of_each_axis():
    """Width and height are rounded separately, so a wide image is not scaled equally on both axes."""
    _, (scale_x, scale_y) = resize_image(np.zeros((1000, 6000, 3), dtype=np.uint8), target_shape=(640, 640))

    assert scale_x == 640 / 6000
    assert scale_y == 106 / 1000


@pytest.mark.filterwarnings('error')
def test_estimate_norm_rejects_degenerate_landmarks():
    """Five points at one spot have no similarity transform."""
    with pytest.raises(ValueError, match='degenerate'):
        estimate_norm(np.zeros((5, 2), dtype=np.float32))
    # The float32 mean of this spot is not exact, so the points do not cancel out to zero
    with pytest.raises(ValueError, match='degenerate'):
        estimate_norm(np.full((5, 2), [0.7, 0.48999998], dtype=np.float32))


def test_estimate_norm_matches_reference_values():
    """The alignment matrix of a fixed face must not drift. The expected values come from scikit-image."""
    landmarks = np.array(
        [[320.5, 240.25], [392.0, 251.5], [351.75, 289.0], [318.0, 322.5], [379.25, 331.0]], dtype=np.float32
    )

    matrix, inverse_matrix = estimate_norm(landmarks)

    expected = [[0.488481453, 0.0594953216, -133.132082], [-0.0594953216, 0.488481453, -47.2599270]]
    expected_inverse = [[2.01723618, -0.245692266, 256.947454], [0.245692266, 2.01723618, 128.043957]]
    np.testing.assert_allclose(matrix, expected, rtol=1e-7)
    np.testing.assert_allclose(inverse_matrix, expected_inverse, rtol=1e-7)


def test_bbox_center_alignment_matrix():
    """The center lands in the middle of the crop, and the matrix carries the scale and rotation."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    cropped, matrix = bbox_center_alignment(image, (200.0, 150.0), 192, scale=1.5, rotation=30.0)

    cos, sin = np.cos(np.pi / 6), np.sin(np.pi / 6)
    assert cropped.shape == (192, 192, 3)
    np.testing.assert_allclose(matrix @ [200.0, 150.0, 1.0], [96.0, 96.0], atol=1e-9)
    np.testing.assert_allclose(matrix[:, :2], [[1.5 * cos, -1.5 * sin], [1.5 * sin, 1.5 * cos]])


def test_import_uniface_does_not_load_torch(tmp_path):
    # An empty stand-in named torch, so the check also means something where torch is not installed
    (tmp_path / 'torch.py').write_text('')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(tmp_path), *sys.path])}
    code = "import sys, uniface; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
