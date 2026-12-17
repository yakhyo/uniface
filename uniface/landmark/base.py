# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from abc import ABC, abstractmethod

import numpy as np


class BaseLandmarker(ABC):
    """Abstract Base Class for all facial landmark models."""

    @abstractmethod
    def get_landmarks(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Predicts facial landmarks for a given face bounding box.

        Args:
            image: The full source image in BGR format.
            bbox: A bounding box of a face [x1, y1, x2, y2].

        Returns:
            An array of predicted landmark points with shape (N, 2),
            where N is the number of landmarks.
        """

    def __call__(self, image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Callable shortcut for `get_landmarks`."""
        return self.get_landmarks(image, bbox)
