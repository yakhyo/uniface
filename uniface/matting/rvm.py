# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from uniface.common import validate_image
from uniface.constants import RobustVideoMattingWeights
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.onnx_utils import create_onnx_session

from .base import BaseMatting

__all__ = ['RobustVideoMatting']

_NUM_RECURRENT_STATES = 4
_AUTO_TARGET_SIDE = 512.0


class RobustVideoMatting(BaseMatting):
    """Robust Video Matting (RVM) with ONNX Runtime.

    RobustVideoMatting is a recurrent portrait-matting network that carries
    four multi-scale ConvGRU hidden states across video frames. Retaining
    temporal state stabilizes alpha predictions along fine hair and motion
    boundaries where frame-independent matting models can flicker.

    Two pretrained variants are available:

    - `MOBILENETV3`: lightweight backbone for real-time video and webcam streams.
    - `RESNET50`: higher-capacity backbone for offline video processing.

    Note:
        Upstream RVM weights are distributed under the GPL-3.0 license
        (https://github.com/PeterL1n/RobustVideoMatting). Check
        `docs/license-attribution.md` before commercial deployment.

    Raises:
        ValueError: If `downsample_ratio` is outside `(0, 1]` or `model_name` is invalid.
        RuntimeError: If the ONNX model fails to load or initialize.

    Reference:
        Lin et al., "Robust High-Resolution Video Matting with Temporal Guidance",
        WACV 2022. https://github.com/PeterL1n/RobustVideoMatting

    Args:
        model_name: Pretrained RVM variant to load.
            Defaults to `RobustVideoMattingWeights.MOBILENETV3`.
        downsample_ratio: Internal working resolution scale in `(0, 1]`.
            When `None` (default), automatically selects
            `min(512 / max(H, W), 1.0)` per frame following upstream guidance.
        providers: ONNX Runtime execution providers. If `None`, auto-detects
            the best available provider.

    Attributes:
        downsample_ratio (float | None): Configured downsample ratio, or `None` for auto.

    Example:
        >>> from uniface.matting import RobustVideoMatting
        >>>
        >>> matting = RobustVideoMatting()
        >>> matte = matting.predict(image)  # stateless single-image matte
        >>>
        >>> matting.reset()
        >>> for frame in video_frames:
        ...     matte = matting.predict_frame(frame)  # stateful temporal matte
    """

    def __init__(
        self,
        *,
        model_name: RobustVideoMattingWeights = RobustVideoMattingWeights.MOBILENETV3,
        downsample_ratio: float | None = None,
        providers: list[str] | None = None,
    ) -> None:
        if downsample_ratio is not None and (
            isinstance(downsample_ratio, bool) or not 0.0 < float(downsample_ratio) <= 1.0
        ):
            raise ValueError(f'downsample_ratio must be a float in (0, 1] or None, got {downsample_ratio!r}')

        Logger.info(f'Initializing RobustVideoMatting with model={model_name}, downsample_ratio={downsample_ratio}')

        self.downsample_ratio = float(downsample_ratio) if downsample_ratio is not None else None
        self.providers = providers
        self._states: list[np.ndarray] | None = None
        self._state_key: tuple[int, int, float] | None = None

        self.model_path = verify_model_weights(model_name)
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize the ONNX session and resolve image, ratio, and state tensors.

        Raises:
            RuntimeError: If the ONNX model fails to load or has unexpected graph I/O.
        """
        try:
            self.session = create_onnx_session(self.model_path, providers=self.providers)

            inputs = self.session.get_inputs()
            outputs = self.session.get_outputs()

            self.src_name = _find_tensor_name(inputs, preferred='src', channels=3)
            self.ratio_name = _find_ratio_name(inputs)
            self.state_in_names = _find_state_names(
                inputs,
                exclude={self.src_name, self.ratio_name},
                expected_names=('r1i', 'r2i', 'r3i', 'r4i'),
            )

            self.fgr_name = _find_tensor_name(outputs, preferred='fgr', channels=3)
            self.pha_name = _find_tensor_name(outputs, preferred='pha', channels=1)
            self.state_out_names = _find_state_names(
                outputs,
                exclude={self.fgr_name, self.pha_name},
                expected_names=('r1o', 'r2o', 'r3o', 'r4o'),
            )

            Logger.info('RobustVideoMatting initialized')

        except Exception as e:
            Logger.error(f"Failed to load RobustVideoMatting model from '{self.model_path}'", exc_info=True)
            raise RuntimeError(f'Failed to initialize RobustVideoMatting model: {e}') from e

    def reset(self) -> None:
        """Clear recurrent hidden states before a new video clip or scene cut."""
        self._states = None
        self._state_key = None
        Logger.debug('RobustVideoMatting recurrent state reset')

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Validate a BGR image and convert it to a `[0, 1]` NCHW RGB tensor.

        Args:
            image: Input image in BGR format with shape `(H, W, 3)` and dtype `uint8`.

        Returns:
            Tuple of `(tensor, orig_h, orig_w)` where `tensor` has shape `(1, 3, H, W)`.

        Raises:
            ValueError: If `image` is empty, not 3-channel BGR, or not `uint8`.
        """
        validate_image(image)
        orig_h, orig_w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))
        return np.ascontiguousarray(x[np.newaxis]), orig_h, orig_w

    def postprocess(self, outputs: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        """Convert raw `(1, 1, H, W)` alpha output to an `(H, W)` float32 matte.

        Args:
            outputs: Raw ONNX alpha tensor with shape `(1, 1, H', W')`.
            original_size: Target size as `(width, height)`.

        Returns:
            Alpha matte with shape `(H, W)`, float32 in `[0, 1]`.
        """
        matte = outputs[0, 0]
        target_w, target_h = original_size
        if matte.shape != (target_h, target_w):
            matte = cv2.resize(matte, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return np.asarray(matte, dtype=np.float32)

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Run stateless portrait matting on a single image.

        This method neither reads nor mutates recurrent video state so calls on
        independent photographs remain isolated. For video sequences, use
        `reset()` followed by `predict_frame()` or `predict_frames()`.

        Args:
            image: Input image in BGR format with shape `(H, W, 3)`.

        Returns:
            Alpha matte with shape `(H, W)`, float32 in `[0, 1]`.
        """
        tensor, orig_h, orig_w = self.preprocess(image)
        ratio = self._resolve_ratio(orig_h, orig_w)
        pha, _ = self._forward(tensor, ratio, states=None)
        return self.postprocess(pha, (orig_w, orig_h))

    def predict_frame(self, image: np.ndarray) -> np.ndarray:
        """Run stateful matting on the next video frame, recycling temporal state.

        Call `reset()` before starting a new video or after a hard cut. If frame
        dimensions or resolved downsample ratio change mid-stream, recurrent
        states are reset automatically before running inference.

        Args:
            image: Input video frame in BGR format with shape `(H, W, 3)`.

        Returns:
            Alpha matte with shape `(H, W)`, float32 in `[0, 1]`.
        """
        tensor, orig_h, orig_w = self.preprocess(image)
        ratio = self._resolve_ratio(orig_h, orig_w)
        key = (orig_h, orig_w, ratio)
        if self._states is not None and key != self._state_key:
            Logger.debug('RobustVideoMatting frame geometry changed; resetting recurrent state')
            self.reset()

        pha, new_states = self._forward(tensor, ratio, states=self._states)
        self._states = new_states
        self._state_key = key
        return self.postprocess(pha, (orig_w, orig_h))

    def predict_frames(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Run stateful matting across a non-empty sequence of video frames.

        Recurrent state is carried across frames and retained after the call so
        long videos can be processed in chunks. Call `reset()` before starting
        an unrelated clip.

        Args:
            frames: Non-empty sequence of BGR frames, each `(H, W, 3)`.

        Returns:
            Stacked alpha mattes with shape `(T, H, W)`, float32 in `[0, 1]`.

        Raises:
            ValueError: If `frames` is empty or any frame is invalid.
        """
        mattes = [self.predict_frame(frame) for frame in frames]
        if not mattes:
            raise ValueError('frames must contain at least one image')
        return np.stack(mattes, axis=0)

    def _resolve_ratio(self, h: int, w: int) -> float:
        """Compute the internal downsample ratio for a frame of size `(h, w)`."""
        if self.downsample_ratio is not None:
            return self.downsample_ratio
        return min(_AUTO_TARGET_SIDE / float(max(h, w)), 1.0)

    def _forward(
        self,
        src: np.ndarray,
        ratio: float,
        states: list[np.ndarray] | None,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Execute one ONNX pass and return `(pha, next_states)`."""
        if states is None:
            states = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(_NUM_RECURRENT_STATES)]

        feeds = dict(zip(self.state_in_names, states, strict=True))
        feeds[self.src_name] = src
        feeds[self.ratio_name] = np.asarray([ratio], dtype=np.float32)

        outputs = self.session.run([self.pha_name, *self.state_out_names], feeds)
        return outputs[0], list(outputs[1:])


def _find_tensor_name(nodes, *, preferred: str, channels: int) -> str:
    by_name = {node.name: node for node in nodes}
    if preferred in by_name:
        return preferred
    for node in nodes:
        if len(node.shape) == 4 and node.shape[1] == channels:
            return node.name
    raise RuntimeError(f'No 4D tensor named {preferred!r} or with {channels} channels found in ONNX graph')


def _find_ratio_name(inputs) -> str:
    for node in inputs:
        if node.name == 'downsample_ratio' or len(node.shape) == 1:
            return node.name
    raise RuntimeError('No 1D downsample_ratio input tensor found in ONNX graph')


def _find_state_names(nodes, *, exclude: set[str], expected_names: tuple[str, ...]) -> list[str]:
    available = {node.name: node for node in nodes if node.name not in exclude}
    if all(name in available for name in expected_names) and len(available) == len(expected_names):
        return list(expected_names)
    ordered = [node.name for node in nodes if node.name not in exclude]
    if len(ordered) != _NUM_RECURRENT_STATES:
        raise RuntimeError(f'Expected {_NUM_RECURRENT_STATES} recurrent state tensors, got {len(ordered)}')
    return ordered
