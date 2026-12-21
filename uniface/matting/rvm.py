# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
import sys

import cv2
import numpy as np

from uniface.common import validate_image
from uniface.constants import RobustVideoMattingWeights
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.onnx_utils import create_onnx_session

from .base import BaseMatting

__all__ = ['RobustVideoMatting']

MAX_AUTO_SIDE = 512


@dataclass(slots=True)
class _FrameState:
    size: tuple[int, int]
    ratio: float
    tensors: list[np.ndarray]


class RobustVideoMatting(BaseMatting):
    """Robust Video Matting (RVM) for consecutive video frames.

    Args:
        model_name: RVM backbone to load. Defaults to MobileNetV3.
        downsample_ratio: Internal scale in `(0, 1]`. By default the longer side is capped at 512 pixels.
        providers: ONNX Runtime execution providers. Defaults to automatic selection.
            On macOS, the MobileNetV3 model always runs on the CPU.

    Raises:
        ValueError: If the downsample ratio is invalid.

    Example:
        >>> matting = RobustVideoMatting()
        >>> for frame in frames:
        ...     matte = matting.predict_frame(frame)
    """

    def __init__(
        self,
        *,
        model_name: RobustVideoMattingWeights = RobustVideoMattingWeights.MOBILENETV3,
        downsample_ratio: float | None = None,
        providers: list[str] | None = None,
    ) -> None:
        # CoreML gives wrong mattes for the MobileNetV3 model
        if sys.platform == 'darwin' and model_name == RobustVideoMattingWeights.MOBILENETV3:
            providers = ['CPUExecutionProvider']

        Logger.info(f'Initializing RobustVideoMatting with model={model_name}')
        self.downsample_ratio = downsample_ratio
        self.providers = providers
        self.model_path = verify_model_weights(model_name)
        self._initialize_model()
        self._state: _FrameState | None = None

    @property
    def downsample_ratio(self) -> float | None:
        """Return the internal scale, or None for automatic scaling."""
        return self._downsample_ratio

    @downsample_ratio.setter
    def downsample_ratio(self, ratio: float | None) -> None:
        if ratio is not None and (isinstance(ratio, bool) or not isinstance(ratio, Real) or not 0 < ratio <= 1):
            raise ValueError('downsample_ratio must be in (0, 1] or None for automatic scaling.')
        self._downsample_ratio = ratio

    def _initialize_model(self) -> None:
        self.session = create_onnx_session(self.model_path, providers=self.providers)

        # Both exports take the image, four states and the scale. Skip the foreground RGB output.
        self.input_names = [node.name for node in self.session.get_inputs()]
        self.output_names = [node.name for node in self.session.get_outputs()[1:]]

    def reset(self) -> None:
        """Clear temporal memory before a new video or after a scene cut."""
        self._state = None

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, int, int]:
        validate_image(image)
        h, w = image.shape[:2]
        tensor = cv2.dnn.blobFromImage(image, scalefactor=1 / 255, swapRB=True)
        return tensor, h, w

    def postprocess(self, outputs: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        matte = outputs[0, 0]
        if matte.shape != original_size[::-1]:
            matte = cv2.resize(matte, original_size, interpolation=cv2.INTER_AREA)
        return matte

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Matte an independent image without reading or changing video memory."""
        matte, _ = self._predict(image, None)
        return matte

    def predict_frame(self, image: np.ndarray) -> np.ndarray:
        """Matte the next frame, starting fresh if the resolution or scale changed."""
        matte, self._state = self._predict(image, self._state)
        return matte

    def predict_frames(self, frames: Iterable[np.ndarray]) -> np.ndarray:
        """Return (T, H, W) mattes for equal-sized frames, updating memory only when the whole clip succeeds."""
        state = self._state
        mattes = []
        for frame in frames:
            if mattes and isinstance(frame, np.ndarray) and frame.shape[:2] != mattes[0].shape:
                raise ValueError('All frames must have the same size. Use predict_frame for variable resolutions.')
            matte, state = self._predict(frame, state)
            mattes.append(matte)

        if not mattes:
            raise ValueError('predict_frames requires at least one frame.')
        result = np.stack(mattes)
        self._state = state
        return result

    def _predict(self, image: np.ndarray, state: _FrameState | None) -> tuple[np.ndarray, _FrameState]:
        tensor, h, w = self.preprocess(image)
        ratio = self.downsample_ratio or min(MAX_AUTO_SIDE / max(h, w), 1.0)
        # ONNX Resize floors the float32 product.
        if np.float32(min(h, w)) * np.float32(ratio) < 1:
            raise ValueError(f'downsample_ratio={ratio} would reduce a side of the {h}x{w} image to zero pixels.')

        size = (w, h)
        if state is not None and state.size == size and state.ratio == ratio:
            states = state.tensors
        else:
            # RVM broadcasts a single zero to each level's initial state.
            states = [np.zeros((1, 1, 1, 1), dtype=np.float32)] * 4

        inputs = [tensor, *states, np.array([ratio], dtype=np.float32)]
        feeds = dict(zip(self.input_names, inputs, strict=True))
        alpha, *next_states = self.session.run(self.output_names, feeds)
        return self.postprocess(alpha, size), _FrameState(size, ratio, next_states)
