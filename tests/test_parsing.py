# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

import numpy as np
import pytest

from uniface.constants import ParsingWeights
from uniface.parsing import BiSeNet, XSeg


def test_bisenet_initialization():
    """Test BiSeNet initialization."""
    parser = BiSeNet()
    assert parser is not None
    assert parser.input_size == (512, 512)


def test_bisenet_with_different_models():
    """Test BiSeNet with different model weights."""
    parser_resnet18 = BiSeNet(model_name=ParsingWeights.RESNET18)
    parser_resnet34 = BiSeNet(model_name=ParsingWeights.RESNET34)

    assert parser_resnet18 is not None
    assert parser_resnet34 is not None


def test_bisenet_preprocess():
    """Test preprocessing."""
    parser = BiSeNet()

    # Create a dummy face image
    face_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Preprocess
    preprocessed = parser.preprocess(face_image)

    assert preprocessed.shape == (1, 3, 512, 512)
    assert preprocessed.dtype == np.float32


def test_bisenet_postprocess():
    """Test postprocessing."""
    parser = BiSeNet()

    # Create dummy model output (batch_size=1, num_classes=19, H=512, W=512)
    dummy_output = np.random.randn(1, 19, 512, 512).astype(np.float32)

    # Postprocess
    mask = parser.postprocess(dummy_output, original_size=(256, 256))

    assert mask.shape == (256, 256)
    assert mask.dtype == np.uint8
    assert mask.min() >= 0
    assert mask.max() < 19  # 19 classes (0-18)


def test_bisenet_parse():
    """Test end-to-end parsing."""
    parser = BiSeNet()

    # Create a dummy face image
    face_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Parse
    mask = parser.parse(face_image)

    assert mask.shape == (256, 256)
    assert mask.dtype == np.uint8
    assert mask.min() >= 0
    assert mask.max() < 19


def test_bisenet_callable():
    """Test that BiSeNet is callable."""
    parser = BiSeNet()
    face_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Should work as callable
    mask = parser(face_image)

    assert mask.shape == (256, 256)
    assert mask.dtype == np.uint8


def test_bisenet_different_input_sizes():
    """Test parsing with different input image sizes."""
    parser = BiSeNet()

    # Test with different sizes
    sizes = [(128, 128), (256, 256), (512, 512), (640, 480)]

    for h, w in sizes:
        face_image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        mask = parser.parse(face_image)

        assert mask.shape == (h, w), f'Failed for size {h}x{w}'
        assert mask.dtype == np.uint8


# XSeg Tests


def test_xseg_initialization():
    """Test XSeg initialization."""
    parser = XSeg()
    assert parser is not None
    assert parser.input_size == (256, 256)
    assert parser.align_size == 256
    assert parser.blur_sigma == 0


def test_xseg_with_custom_params():
    """Test XSeg with custom parameters."""
    parser = XSeg(align_size=512, blur_sigma=5)
    assert parser.align_size == 512
    assert parser.blur_sigma == 5


def test_xseg_preprocess():
    """Test XSeg preprocessing."""
    parser = XSeg()

    # Create a dummy aligned face crop
    face_crop = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Preprocess
    preprocessed = parser.preprocess(face_crop)

    assert preprocessed.shape == (1, 256, 256, 3)  # NHWC format
    assert preprocessed.dtype == np.float32
    assert preprocessed.min() >= 0
    assert preprocessed.max() <= 1


def test_xseg_postprocess():
    """Test XSeg postprocessing."""
    parser = XSeg()

    # Create dummy model output (NHWC format)
    dummy_output = np.random.rand(1, 256, 256, 1).astype(np.float32)

    # Postprocess
    mask = parser.postprocess(dummy_output, crop_size=(256, 256))

    assert mask.shape == (256, 256)
    assert mask.dtype == np.float32
    assert mask.min() >= 0
    assert mask.max() <= 1


def test_xseg_parse_aligned():
    """Test XSeg parse_aligned method."""
    parser = XSeg()

    # Create a dummy aligned face crop
    face_crop = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Parse
    mask = parser.parse_aligned(face_crop)

    assert mask.shape == (256, 256)
    assert mask.dtype == np.float32
    assert mask.min() >= 0
    assert mask.max() <= 1


def test_xseg_parse_with_landmarks():
    """Test XSeg parse method with landmarks."""
    parser = XSeg()

    # Create a dummy image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Create dummy 5-point landmarks
    landmarks = np.array(
        [
            [250, 200],  # left eye
            [390, 200],  # right eye
            [320, 280],  # nose
            [260, 350],  # left mouth
            [380, 350],  # right mouth
        ],
        dtype=np.float32,
    )

    # Parse
    mask = parser.parse(image, landmarks=landmarks)

    assert mask.shape == (480, 640)
    assert mask.dtype == np.float32
    assert mask.min() >= 0
    assert mask.max() <= 1


def test_xseg_parse_invalid_landmarks():
    """Test XSeg parse with invalid landmarks shape."""
    parser = XSeg()
    image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    # Wrong shape
    invalid_landmarks = np.array([[0, 0], [1, 1], [2, 2]])

    with pytest.raises(ValueError, match='Landmarks must have shape'):
        parser.parse(image, landmarks=invalid_landmarks)


def test_xseg_parse_with_inverse():
    """Test XSeg parse_with_inverse method."""
    parser = XSeg()

    # Create a dummy image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Create dummy 5-point landmarks
    landmarks = np.array(
        [
            [250, 200],
            [390, 200],
            [320, 280],
            [260, 350],
            [380, 350],
        ],
        dtype=np.float32,
    )

    # Parse with inverse
    mask, face_crop, inverse_matrix = parser.parse_with_inverse(image, landmarks)

    assert mask.shape == (256, 256)
    assert face_crop.shape == (256, 256, 3)
    assert inverse_matrix.shape == (2, 3)


def test_xseg_rejects_invalid_align_size_at_init():
    """align_size must be a positive multiple of 112 or 128."""
    with pytest.raises(ValueError, match='align_size'):
        XSeg(align_size=200)

    with pytest.raises(ValueError, match='align_size'):
        XSeg(align_size=0)


def test_xseg_parse_with_inverse_rejects_missing_landmarks():
    """Passing None for landmarks must raise ValueError rather than AttributeError."""
    parser = XSeg()
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='5-point facial landmarks'):
        parser.parse_with_inverse(image, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    'bad_image',
    [
        np.random.rand(256, 256, 3).astype(np.float32),
        np.zeros((256, 256), dtype=np.uint8),
        np.zeros((256, 256, 4), dtype=np.uint8),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
    ids=['float32', 'grayscale', 'bgra', 'empty'],
)
def test_parsers_reject_invalid_images(bad_image):
    """Non-uint8 or non-BGR images would otherwise be divided by 255 twice or drop alpha."""
    landmarks = np.array([[38, 51], [73, 51], [56, 71], [41, 92], [70, 92]], dtype=np.float32)

    with pytest.raises(ValueError):
        BiSeNet().parse(bad_image)

    xseg = XSeg()
    with pytest.raises(ValueError):
        xseg.parse(bad_image, landmarks=landmarks)
    with pytest.raises(ValueError):
        xseg.parse_aligned(bad_image)
