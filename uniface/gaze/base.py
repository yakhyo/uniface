# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from uniface.types import GazeResult

__all__ = ['BaseGazeEstimator', 'GazeResult']


class BaseGazeEstimator(ABC):
    """Abstract base class for all gaze estimation models.

    This class defines the common interface that all gaze estimators must implement,
    ensuring consistency across different gaze estimation methods. Gaze estimation
    predicts the direction a person is looking based on their face image.

    The gaze direction is represented as pitch and yaw angles in radians:
    - Pitch: Vertical angle (positive = looking up, negative = looking down)
    - Yaw: Horizontal angle (positive = looking to the subject's own right, image left)
    """

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """Convert a BGR face crop (H, W, C) into the model input, typically (1, C, H, W)."""

    @abstractmethod
    def postprocess(self, outputs: tuple[np.ndarray, np.ndarray]) -> GazeResult:
        """Convert raw model outputs into pitch and yaw angles in radians."""

    @abstractmethod
    def estimate(self, face_image: np.ndarray) -> GazeResult:
        """Perform end-to-end gaze estimation on a face image.

        Args:
            face_image: A cropped face image in BGR format. The face should be
                roughly centered and well-framed within the image.

        Returns:
            Result containing pitch and yaw angles in radians:
                - pitch: Vertical gaze angle (positive = up, negative = down)
                - yaw: Horizontal gaze angle (positive = subject's own right, image left)

        Example:
            >>> estimator = MobileGaze()
            >>> result = estimator.estimate(face_crop)
            >>> print(f'Looking: pitch={np.degrees(result.pitch):.1f}°, yaw={np.degrees(result.yaw):.1f}°')
        """

    def __call__(self, face_image: np.ndarray) -> GazeResult:
        """Callable shortcut for `estimate`."""
        return self.estimate(face_image)
