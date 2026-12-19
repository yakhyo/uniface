# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from uniface.constants import MODNetWeights, PPMattingWeights, RobustVideoMattingWeights
from uniface.matting import MODNet, PPMatting, RobustVideoMatting
from uniface.model_store import verify_model_weights

PPMATTING_REPO = Path(os.environ.get('PPMATTING_REPO', '~/Workspace/ppmatting')).expanduser()
ASSETS_DIR = Path(__file__).resolve().parent.parent / 'assets' / 'source'


def test_modnet_initialization():
    """Test MODNet initialization with default weights."""
    matting = MODNet()
    assert matting is not None
    assert matting.input_size == 512


def test_modnet_with_webcam_weights():
    """Test MODNet initialization with webcam variant."""
    matting = MODNet(model_name=MODNetWeights.WEBCAM)
    assert matting is not None
    assert matting.input_size == 512


def test_modnet_custom_input_size():
    """Test MODNet with custom input size."""
    matting = MODNet(input_size=256)
    assert matting.input_size == 256


def test_modnet_preprocess():
    """Test preprocessing produces correct tensor shape and dtype."""
    matting = MODNet()

    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = matting.preprocess(image)

    assert tensor.dtype == np.float32
    assert tensor.ndim == 4
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 3
    assert tensor.shape[2] % 32 == 0
    assert tensor.shape[3] % 32 == 0
    assert orig_h == 480
    assert orig_w == 640


def test_modnet_preprocess_small_image():
    """Test preprocessing with image smaller than input_size."""
    matting = MODNet(input_size=512)

    image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = matting.preprocess(image)

    assert tensor.shape[2] % 32 == 0
    assert tensor.shape[3] % 32 == 0
    assert orig_h == 128
    assert orig_w == 128


def test_modnet_preprocess_large_image():
    """Test preprocessing with image larger than input_size."""
    matting = MODNet(input_size=512)

    image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = matting.preprocess(image)

    assert tensor.shape[2] % 32 == 0
    assert tensor.shape[3] % 32 == 0
    assert orig_h == 1080
    assert orig_w == 1920


def test_modnet_postprocess():
    """Test postprocessing resizes matte to original dimensions."""
    matting = MODNet()

    dummy_output = np.random.rand(1, 1, 512, 672).astype(np.float32)
    matte = matting.postprocess(dummy_output, original_size=(640, 480))

    assert matte.shape == (480, 640)
    assert matte.dtype == np.float32


def test_modnet_predict():
    """Test end-to-end prediction."""
    matting = MODNet()

    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    matte = matting.predict(image)

    assert matte.shape == (480, 640)
    assert matte.dtype == np.float32
    assert matte.min() >= 0.0
    assert matte.max() <= 1.0


def test_modnet_callable():
    """Test that MODNet is callable via __call__."""
    matting = MODNet()
    image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    matte = matting(image)

    assert matte.shape == (256, 256)
    assert matte.dtype == np.float32


def test_modnet_different_input_sizes():
    """Test prediction with various image dimensions."""
    matting = MODNet()

    sizes = [(256, 256), (480, 640), (720, 1280), (300, 500)]

    for h, w in sizes:
        image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        matte = matting.predict(image)

        assert matte.shape == (h, w), f'Failed for size {h}x{w}'
        assert matte.dtype == np.float32


@pytest.fixture(scope='module')
def ppmatting():
    """Share one PP-MattingV2 session across the tests that only run inference."""
    return PPMatting()


@pytest.fixture
def standalone_repo():
    """Make the standalone ppmatting repo importable, then undo it so it cannot shadow other modules."""
    repo = str(PPMATTING_REPO)
    modules_before = set(sys.modules)
    sys.path.insert(0, repo)
    try:
        yield PPMATTING_REPO
    finally:
        sys.path.remove(repo)
        for name in set(sys.modules) - modules_before:
            module_file = getattr(sys.modules[name], '__file__', None) or ''
            if module_file.startswith(repo + os.sep):
                del sys.modules[name]


def test_ppmatting_initialization():
    """Test PPMatting initialization with default weights."""
    matting = PPMatting()
    assert matting.max_short == 512
    assert Path(matting.model_path).name == f'{PPMattingWeights.V2.value}.onnx'


def test_ppmatting_v1_weights():
    """Test PPMatting loads and runs the PP-Matting HRNet-W18 variant."""
    matting = PPMatting(model_name=PPMattingWeights.V1)
    assert Path(matting.model_path).name == f'{PPMattingWeights.V1.value}.onnx'

    image = np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8)
    matte = matting.predict(image)

    assert matte.shape == (96, 128)
    assert matte.dtype == np.float32


def test_ppmatting_preprocess_never_upscales(ppmatting):
    """Test an image under max_short is only floored to multiples of 32, never upscaled."""
    image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = ppmatting.preprocess(image)

    assert tensor.shape == (1, 3, 192, 288)
    assert tensor.dtype == np.float32
    assert tensor.min() >= -1.0
    assert tensor.max() <= 1.0
    assert (orig_h, orig_w) == (200, 300)


def test_ppmatting_preprocess_500x700(ppmatting):
    """Test a short side of 500 is kept and both sides floored to multiples of 32."""
    image = np.random.randint(0, 255, (500, 700, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = ppmatting.preprocess(image)

    assert tensor.shape == (1, 3, 480, 672)
    assert (orig_h, orig_w) == (500, 700)


def test_ppmatting_preprocess_rounds_long_side(ppmatting):
    """Test the long side is rounded, not truncated, when the short side is shrunk to max_short."""
    # 1535 * 512 / 1024 = 767.5 rounds to 768; truncating would give 767 and then floor to 736.
    image = np.random.randint(0, 255, (1024, 1535, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = ppmatting.preprocess(image)

    assert tensor.shape == (1, 3, 512, 768)
    assert (orig_h, orig_w) == (1024, 1535)


def test_ppmatting_too_small_raises(ppmatting):
    """Test an image with a side under 32 px is rejected."""
    image = np.random.randint(0, 255, (20, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='32'):
        ppmatting.preprocess(image)


def test_ppmatting_predict_shape_and_range(ppmatting):
    """Test end-to-end prediction returns a matte at the input size in [0, 1]."""
    image = np.random.randint(0, 255, (500, 700, 3), dtype=np.uint8)
    matte = ppmatting.predict(image)

    assert matte.shape == (500, 700)
    assert matte.dtype == np.float32
    assert matte.min() >= 0.0
    assert matte.max() <= 1.0


def test_ppmatting_predict_on_crop_view(ppmatting):
    """Test prediction on a non-contiguous crop view of a larger image."""
    image = np.random.randint(0, 255, (500, 700, 3), dtype=np.uint8)
    view = image[10:490, 20:680]
    assert not view.flags['C_CONTIGUOUS']

    matte = ppmatting.predict(view)

    assert matte.shape == view.shape[:2]
    assert matte.dtype == np.float32


@pytest.mark.skipif(not PPMATTING_REPO.is_dir(), reason=f'standalone ppmatting repo not found at {PPMATTING_REPO}')
def test_ppmatting_matches_standalone_repo(standalone_repo):
    """Test PPMatting reproduces the standalone repo's ONNX inference on a real photo."""
    from model.ppmatting_onnx import PPMattingONNX, preprocess

    image = cv2.imread(str(ASSETS_DIR / 'age_adult.jpg'))
    assert image is not None

    # Both on CPU, so the comparison checks the wrapper rather than execution provider numerics.
    matting = PPMatting(providers=['CPUExecutionProvider'])
    reference = PPMattingONNX(verify_model_weights(PPMattingWeights.V2))

    for sample in (image, np.random.randint(0, 255, (1024, 1535, 3), dtype=np.uint8)):
        expected_tensor, _ = preprocess(sample)
        tensor, _, _ = matting.preprocess(sample)
        np.testing.assert_array_equal(tensor, expected_tensor)

    expected = reference.predict(image)
    matte = matting.predict(image)
    max_abs = float(np.abs(matte - expected).max())
    print(f'PPMatting vs standalone repo on age_adult.jpg: max abs diff {max_abs:.3e}')

    assert matte.shape == expected.shape == image.shape[:2]
    assert max_abs <= 1e-5


def test_modnet_rejects_input_size_below_32():
    """Below the network stride the resized image floors to zero pixels."""
    with pytest.raises(ValueError, match='at least 32'):
        MODNet(input_size=16)


def test_ppmatting_rejects_max_short_below_32():
    """Below the network stride the resized image floors to zero pixels."""
    with pytest.raises(ValueError, match='at least 32'):
        PPMatting(max_short=16)


@pytest.mark.parametrize('shape', [(20, 600, 3), (600, 20, 3)])
def test_modnet_handles_thin_side_below_stride(shape):
    """When one side is < 32 and the other >= input_size, flooring must not produce 0 px."""
    matting = MODNet()
    image = np.zeros(shape, dtype=np.uint8)

    matte = matting.predict(image)

    assert matte.shape == shape[:2]
    assert matte.dtype == np.float32


@pytest.mark.parametrize('shape', [(2, 500, 3), (500, 2, 3)])
def test_modnet_does_not_blow_up_small_thin_images(shape):
    """Upscaling a 2x500 image by its short side would build a 512x128000 tensor."""
    tensor, _, _ = MODNet().preprocess(np.zeros(shape, dtype=np.uint8))

    assert max(tensor.shape[2:]) <= 4 * 512


@pytest.mark.parametrize(
    'bad_image',
    [
        np.random.rand(128, 128, 3).astype(np.float32),
        np.zeros((128, 128), dtype=np.uint8),
        np.zeros((128, 128, 4), dtype=np.uint8),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
    ids=['float32', 'grayscale', 'bgra', 'empty'],
)
def test_matting_models_reject_invalid_images(ppmatting, bad_image):
    with pytest.raises(ValueError):
        MODNet().predict(bad_image)

    with pytest.raises(ValueError):
        ppmatting.predict(bad_image)

    with pytest.raises(ValueError):
        RobustVideoMatting().predict(bad_image)


@pytest.fixture(scope='module')
def rvm():
    """Shared MobileNetV3 RVM session across tests in this module."""
    return RobustVideoMatting()


def test_rvm_initialization(rvm):
    """Test RobustVideoMatting initialization with default MobileNetV3 weights."""
    assert rvm is not None
    assert rvm.downsample_ratio is None


def test_rvm_resnet50_variant():
    """Test RobustVideoMatting initialization and inference with ResNet50 weights."""
    matting = RobustVideoMatting(model_name=RobustVideoMattingWeights.RESNET50, downsample_ratio=0.5)
    assert matting.downsample_ratio == 0.5
    image = np.random.randint(0, 255, (128, 160, 3), dtype=np.uint8)
    matte = matting.predict(image)
    assert matte.shape == (128, 160)
    assert matte.dtype == np.float32
    assert float(matte.min()) >= 0.0 and float(matte.max()) <= 1.0


@pytest.mark.parametrize('bad_ratio', [0.0, -0.25, 1.5, True, False])
def test_rvm_rejects_invalid_downsample_ratio(bad_ratio):
    """Ratios outside (0, 1] and booleans must raise ValueError at construction."""
    with pytest.raises(ValueError, match='downsample_ratio'):
        RobustVideoMatting(downsample_ratio=bad_ratio)


def test_rvm_preprocess_and_postprocess(rvm):
    """Test RVM preprocessing and postprocessing shapes and value ranges."""
    image = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    tensor, orig_h, orig_w = rvm.preprocess(image)

    assert tensor.shape == (1, 3, 240, 320)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert (orig_h, orig_w) == (240, 320)

    dummy_pha = np.random.rand(1, 1, 240, 320).astype(np.float32)
    matte = rvm.postprocess(dummy_pha, (320, 240))
    assert matte.shape == (240, 320)
    assert matte.dtype == np.float32


def test_rvm_predict_is_stateless(rvm):
    """Stateless predict() must neither depend on nor mutate recurrent video state."""
    portrait = cv2.resize(cv2.imread(str(ASSETS_DIR / 'matte_face.jpg')), (256, 256))
    dimmed = (portrait * 0.25).astype(np.uint8)

    matte_before = rvm.predict(dimmed)
    rvm.reset()
    _ = rvm.predict_frame(portrait)
    matte_after = rvm.predict(dimmed)

    np.testing.assert_allclose(matte_before, matte_after, atol=1e-5)


def test_rvm_stateful_video_and_reset(rvm):
    """Recurrent state changes second-frame output and reset() restores initial behavior."""
    frame_1 = cv2.resize(cv2.imread(str(ASSETS_DIR / 'matte_face.jpg')), (256, 256))
    frame_2 = (frame_1 * 0.25).astype(np.uint8)

    rvm.reset()
    first_pass_1 = rvm.predict_frame(frame_1)
    with_history_2 = rvm.predict_frame(frame_2)
    stateless_2 = rvm.predict(frame_2)

    assert float(np.abs(with_history_2 - stateless_2).max()) > 0.05

    rvm.reset()
    second_pass_1 = rvm.predict_frame(frame_1)
    np.testing.assert_allclose(first_pass_1, second_pass_1, atol=1e-5)


def test_rvm_geometry_change_auto_resets_state(rvm):
    """Changing frame resolution mid-sequence resets recurrent states automatically."""
    rvm.reset()
    m1 = rvm.predict_frame(np.zeros((160, 200, 3), dtype=np.uint8))
    m2 = rvm.predict_frame(np.zeros((240, 320, 3), dtype=np.uint8))

    assert m1.shape == (160, 200)
    assert m2.shape == (240, 320)


def test_rvm_predict_frames_and_empty_rejection(rvm):
    """predict_frames stacks temporal mattes along axis 0 and rejects empty input."""
    frames = [np.random.randint(0, 255, (128, 160, 3), dtype=np.uint8) for _ in range(3)]
    rvm.reset()
    mattes = rvm.predict_frames(frames)

    assert mattes.shape == (3, 128, 160)
    assert mattes.dtype == np.float32

    with pytest.raises(ValueError, match='at least one'):
        rvm.predict_frames([])


def test_rvm_real_portrait_photo(rvm):
    """On a real portrait photo RVM separates foreground subject from background."""
    image = cv2.imread(str(ASSETS_DIR / 'matte_face.jpg'))
    assert image is not None

    matte = rvm(image)
    h, w = image.shape[:2]
    assert matte.shape == (h, w)
    assert float(matte[h // 2, w // 2]) > 0.9
    assert float(matte[5, 5]) < 0.1
