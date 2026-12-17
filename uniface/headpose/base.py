# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from uniface.types import HeadPoseResult

__all__ = ['BaseHeadPoseEstimator', 'HeadPoseResult']


class BaseHeadPoseEstimator(ABC):
    """Abstract base class for all head pose estimation models.

    This class defines the common interface that all head pose estimators must implement,
    ensuring consistency across different head pose estimation methods. Head pose estimation
    predicts the orientation of a person's head based on their face image.

    The head orientation is represented as Euler angles in degrees:
    - Pitch: Rotation around X-axis (positive = looking up, negative = looking down)
    - Yaw: Rotation around Y-axis (positive = turned to the subject's own right, image left)
    - Roll: Rotation around Z-axis (positive = tilting clockwise, negative = tilting counter-clockwise)
    """

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """Convert a BGR face crop (H, W, C) into the model input, typically (1, C, H, W)."""

    @abstractmethod
    def postprocess(self, rotation_matrix: np.ndarray) -> HeadPoseResult:
        """Convert a (B, 3, 3) rotation matrix into pitch, yaw, and roll in degrees."""

    @abstractmethod
    def estimate(self, face_image: np.ndarray) -> HeadPoseResult:
        """Perform end-to-end head pose estimation on a face image.

        Args:
            face_image: A cropped face image in BGR format. The face should be
                roughly centered and well-framed within the image.

        Returns:
            Result containing Euler angles in degrees:
                - pitch: Rotation around X-axis (positive = up)
                - yaw: Rotation around Y-axis (positive = subject's own right, image left)
                - roll: Rotation around Z-axis (positive = clockwise)

        Example:
            >>> estimator = HeadPose()
            >>> result = estimator.estimate(face_crop)
            >>> print(f'Pose: pitch={result.pitch:.1f}°, yaw={result.yaw:.1f}°, roll={result.roll:.1f}°')
        """

    def __call__(self, face_image: np.ndarray) -> HeadPoseResult:
        """Callable shortcut for `estimate`."""
        return self.estimate(face_image)
