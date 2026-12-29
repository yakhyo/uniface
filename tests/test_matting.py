# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo


from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import MagicMock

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


@pytest.fixture
def rvm() -> RobustVideoMatting:
    return RobustVideoMatting(providers=['CPUExecutionProvider'])


@pytest.fixture(scope='module')
def portrait() -> np.ndarray:
    image = cv2.imread(str(ASSETS_DIR / 'matte_face.jpg'))
    assert image is not None
    return cv2.resize(image, (128, 192))


def test_rvm_exported_at_top_level():
    import uniface

    assert uniface.RobustVideoMatting is RobustVideoMatting


@pytest.mark.parametrize('providers', [None, ['CoreMLExecutionProvider']])
def test_modnet_uses_cpu_on_macos(monkeypatch, providers):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    modnet = MODNet(providers=providers)
    assert modnet.providers == modnet.session.get_providers() == ['CPUExecutionProvider']


@pytest.mark.parametrize('providers', [None, ['CoreMLExecutionProvider']])
def test_rvm_uses_cpu_on_macos(monkeypatch, providers):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    rvm = RobustVideoMatting(providers=providers)
    assert rvm.providers == rvm.session.get_providers() == ['CPUExecutionProvider']


@pytest.mark.parametrize('providers', [None, ['CoreMLExecutionProvider']])
def test_rvm_resnet50_keeps_providers_on_macos(monkeypatch, providers):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    create_session = MagicMock()
    monkeypatch.setattr('uniface.matting.rvm.verify_model_weights', lambda _: 'rvm_resnet50.onnx')
    monkeypatch.setattr('uniface.matting.rvm.create_onnx_session', create_session)

    rvm = RobustVideoMatting(
        model_name=RobustVideoMattingWeights.RESNET50,
        providers=providers.copy() if providers is not None else None,
    )
    assert rvm.providers == providers
    create_session.assert_called_once_with(rvm.model_path, providers=providers)


@pytest.mark.parametrize('ratio', [0, -0.1, 1.5, float('nan'), True, '0.5'])
def test_rvm_invalid_downsample_ratio(ratio):
    with pytest.raises(ValueError, match='downsample_ratio'):
        RobustVideoMatting(downsample_ratio=ratio)


def test_rvm_preprocess(rvm):
    image = np.full((64, 160, 3), (0, 128, 255), dtype=np.uint8)
    tensor, h, w = rvm.preprocess(image[:, ::2])
    assert (h, w) == (64, 80)
    assert tensor.shape == (1, 3, h, w)
    assert tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[0, :, 0, 0], [1, 128 / 255, 0])


def test_rvm_rejects_zero_sized_downsample(rvm):
    # ONNX Resize rounds 41 * (1 / 41) below one in float32.
    rvm.downsample_ratio = 1 / 41
    with pytest.raises(ValueError, match='zero pixels'):
        rvm.predict_frame(np.zeros((41, 82, 3), dtype=np.uint8))


@pytest.mark.parametrize('weights', list(RobustVideoMattingWeights))
def test_rvm_temporal_memory_and_reset(weights, portrait):
    """A still image must neither inherit nor disturb an ongoing video."""
    matting = RobustVideoMatting(model_name=weights, providers=['CPUExecutionProvider'])
    assert Path(matting.model_path).name == f'{weights.value}.onnx'

    first = matting.predict_frame(portrait)
    second = matting.predict_frame(portrait)
    assert first.shape == portrait.shape[:2]
    assert first.dtype == np.float32
    assert 0 <= first.min() < 0.1 and 0.9 < first.max() <= 1
    assert not np.allclose(first, second)

    matting.reset()
    np.testing.assert_allclose(matting.predict_frame(portrait), first, atol=1e-5)
    np.testing.assert_allclose(matting(portrait), first, atol=1e-5)
    np.testing.assert_allclose(matting.predict_frame(portrait), second, atol=1e-5)


def test_rvm_resets_on_size_or_scale_change(rvm, portrait):
    rvm.predict_frame(portrait)
    resized = cv2.resize(portrait, (369, 640))
    automatic = rvm.predict_frame(resized)
    rvm.downsample_ratio = 512 / 640
    np.testing.assert_allclose(automatic, rvm.predict(resized), atol=1e-5)
    rvm.downsample_ratio = 0.5
    np.testing.assert_allclose(rvm.predict_frame(resized), rvm.predict(resized), atol=1e-5)


def test_rvm_predict_frames(rvm, portrait):
    frames = [portrait, np.roll(portrait, 2, axis=1), portrait]
    expected = np.stack([rvm.predict_frame(frame) for frame in frames])

    rvm.reset()
    first = rvm.predict_frames(frames[:1])
    rest = rvm.predict_frames(iter(frames[1:]))
    np.testing.assert_allclose(np.concatenate([first, rest]), expected, atol=1e-5)


def test_rvm_invalid_batch_preserves_memory(rvm, portrait):
    expected = rvm.predict_frames([portrait, portrait])
    rvm.reset()
    rvm.predict_frame(portrait)
    with pytest.raises(ValueError, match='at least one'):
        rvm.predict_frames([])
    with pytest.raises(ValueError, match='same size'):
        rvm.predict_frames([portrait, portrait[::2]])
    with pytest.raises(ValueError, match='uint8'):
        rvm.predict_frames([portrait, portrait.astype(np.float32)])
    np.testing.assert_allclose(rvm.predict_frame(portrait), expected[1], atol=1e-5)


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
def test_matting_models_reject_invalid_images(ppmatting, rvm, bad_image):
    with pytest.raises(ValueError):
        MODNet().predict(bad_image)

    with pytest.raises(ValueError):
        ppmatting.predict(bad_image)

    with pytest.raises(ValueError):
        rvm.predict(bad_image)
