# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from uniface.types import QualityResult

__all__ = ['BaseQualityEstimator', 'QualityResult']


class BaseQualityEstimator(ABC):
    """Abstract base class for face image quality assessment models.

    Quality estimators predict a single scalar score from an aligned face crop,
    where higher values indicate better quality (sharpness, frontalness,
    illumination, low occlusion). The score is typically used to filter or
    rank faces prior to recognition.
    """

    @abstractmethod
    def _initialize_model(self) -> None:
        """Load model weights and create the inference session."""

    @abstractmethod
    def preprocess(self, aligned_face: np.ndarray) -> np.ndarray:
        """Convert an aligned BGR face crop (typically 112x112) into the model input, typically (1, C, H, W)."""

    @abstractmethod
    def score_aligned(self, aligned_face: np.ndarray) -> QualityResult:
        """Score a pre-aligned face crop.

        Use this when the input is already aligned to the model's expected
        layout (e.g., from `uniface.face_alignment`).

        Args:
            aligned_face: Aligned face crop in BGR format.

        Returns:
            QualityResult with the predicted score.
        """

    @abstractmethod
    def predict(self, image: np.ndarray, landmarks: np.ndarray) -> QualityResult:
        """Perform end-to-end quality estimation from a full image and landmarks.

        Aligns the face using the provided 5-point landmarks, then scores it.

        Args:
            image: Input image in BGR format containing the face.
            landmarks: (5, 2) array of 5-point facial landmarks for alignment.

        Returns:
            QualityResult with the predicted score.
        """

    def __call__(self, image: np.ndarray, landmarks: np.ndarray) -> QualityResult:
        """Callable shortcut for `predict`."""
        return self.predict(image, landmarks)
