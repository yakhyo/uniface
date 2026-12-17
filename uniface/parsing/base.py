# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseFaceParser(ABC):
    """Abstract base class for all face parsing models.

    This class defines the common interface that all face parsing models must implement,
    ensuring consistency across different parsing methods. Face parsing segments a face
    image into semantic regions such as skin, eyes, nose, mouth, hair, etc.

    Subclasses must define a `mask_type` class attribute to indicate output format:

    - `"class_ids"`: uint8 mask with discrete class labels (e.g. BiSeNet: 0-18)
    - `"probability"`: float32 mask with continuous values in [0, 1] (e.g. XSeg)

    Attributes:
        mask_type (str): Output format identifier. Must be set by subclasses.
    """

    mask_type: str

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """Convert a BGR face image (H, W, C) into the model input, typically (1, C, H, W)."""

    @abstractmethod
    def postprocess(self, outputs: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        """Convert raw model outputs into a mask at `original_size`, given as (width, height)."""

    @abstractmethod
    def parse(self, image: np.ndarray, *, landmarks: np.ndarray | None = None) -> np.ndarray:
        """Perform end-to-end face parsing on a face image.

        Args:
            image: A face image in BGR format.
                The face should be roughly centered and well-framed within the image.
            landmarks: Optional 5-point facial landmarks with shape (5, 2).
                Required by some parsers (e.g., XSeg) for face alignment.
                Ignored by parsers that do not need landmarks (e.g., BiSeNet).

        Returns:
            Segmentation mask with the same size as input image.
            Format depends on `mask_type`:

            - `"class_ids"`: uint8 with discrete class labels
            - `"probability"`: float32 with values in [0, 1]

        Example:
            >>> parser = BiSeNet()
            >>> mask = parser.parse(face_crop)
            >>> print(f'Mask type: {parser.mask_type}')
            >>> print(f'Mask shape: {mask.shape}, dtype: {mask.dtype}')
        """

    def __call__(self, image: np.ndarray, *, landmarks: np.ndarray | None = None) -> np.ndarray:
        """Callable shortcut for `parse`."""
        return self.parse(image, landmarks=landmarks)
