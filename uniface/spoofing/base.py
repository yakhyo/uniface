# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from uniface.types import SpoofingResult

__all__ = ['BaseSpoofer', 'SpoofingResult']


class BaseSpoofer(ABC):
    """Abstract base class for all face anti-spoofing models.

    This class defines the common interface that all anti-spoofing models must implement,
    ensuring consistency across different spoofing detection methods. Anti-spoofing models
    detect whether a face is real (live person) or fake (photo, video, mask, etc.).
    """

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, image: np.ndarray, bbox: list | np.ndarray) -> np.ndarray:
        """Crop the face at `bbox` [x1, y1, x2, y2] from a BGR image and build the model input."""

    @abstractmethod
    def postprocess(self, outputs: np.ndarray) -> SpoofingResult:
        """Convert raw model outputs (logits) into a SpoofingResult."""

    @abstractmethod
    def predict(self, image: np.ndarray, bbox: list | np.ndarray) -> SpoofingResult:
        """Perform end-to-end anti-spoofing prediction on a face.

        Args:
            image: Input image in BGR format containing the face.
            bbox: Face bounding box in [x1, y1, x2, y2] format.
                This is typically obtained from a face detector.

        Returns:
            Result containing is_real flag and confidence score.

        Example:
            >>> spoofer = MiniFASNet()
            >>> detector = RetinaFace()
            >>> faces = detector.detect(image)
            >>> for face in faces:
            ...     result = spoofer.predict(image, face.bbox)
            ...     label = 'Real' if result.is_real else 'Fake'
            ...     print(f'{label}: {result.confidence:.2%}')
        """

    def __call__(self, image: np.ndarray, bbox: list | np.ndarray) -> SpoofingResult:
        """Callable shortcut for `predict`."""
        return self.predict(image, bbox)
