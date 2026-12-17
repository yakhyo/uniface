# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseMatting(ABC):
    """Abstract base class for portrait matting models.

    Unlike face parsers that operate on face crops and produce class labels or
    face-region masks, matting models operate on full images and produce a soft
    alpha matte (float32 in [0, 1]) separating foreground from background.

    Subclasses must implement the full pipeline: model initialization,
    preprocessing, postprocessing, and the `predict` entry point.
    """

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Convert a BGR image `(H, W, 3)` into `(tensor, orig_h, orig_w)` for inference."""

    @abstractmethod
    def postprocess(self, outputs: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        """Convert raw model outputs into an alpha matte at `original_size`, given as `(width, height)`."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Run end-to-end matting on an image.

        Args:
            image: An image in BGR format with shape `(H, W, 3)`.

        Returns:
            Alpha matte with shape `(H, W)`, float32 in `[0, 1]`.

        Example:
            >>> matting = MODNet()
            >>> matte = matting.predict(image)
            >>> print(f'Matte shape: {matte.shape}, dtype: {matte.dtype}')
        """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Callable shortcut for `predict`."""
        return self.predict(image)
