# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from uniface.attribute.base import BaseAttribute
from uniface.common import validate_image
from uniface.constants import EmotionWeights
from uniface.face_utils import face_alignment
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.types import EmotionResult, Face

if TYPE_CHECKING:
    import torch

__all__ = ['Emotion']


class Emotion(BaseAttribute):
    """Emotion recognition model using a TorchScript model.

    Predicts one of several emotion categories from a face image. It requires
    5-point facial landmarks for alignment.

    Raises:
        ImportError: If torch is missing or does not provide `torch.jit.load`.
        RuntimeError: If the TorchScript model fails to load or initialize.
    """

    def __init__(
        self,
        *,
        model_name: EmotionWeights = EmotionWeights.AFFECNET7,
        input_size: tuple[int, int] = (112, 112),
    ) -> None:
        """Initializes the emotion recognition model.

        Args:
            model_name (EmotionWeights): The enum for the model weights to load.
            input_size (tuple[int, int]): The expected input size for the model.
        """
        # torch is imported only here and in the methods below, so `import uniface` stays fast
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                'Emotion requires the optional dependency torch. Install with: pip install "torch<2.16"'
            ) from exc
        # checked before the weights download, so an unusable torch fails fast
        if not callable(getattr(getattr(torch, 'jit', None), 'load', None)):
            raise ImportError(
                f'Emotion needs torch.jit.load, which torch {getattr(torch, "__version__", "?")} does not provide. '
                'Install with: pip install "torch<2.16"'
            )

        Logger.info(f'Initializing Emotion with model={model_name.name}')

        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        self.input_size = input_size
        self.model_path = verify_model_weights(model_name)

        # Define emotion labels based on the selected model
        self.emotion_labels = [
            'Neutral',
            'Happy',
            'Sad',
            'Surprise',
            'Fear',
            'Disgust',
            'Angry',
        ]
        if model_name == EmotionWeights.AFFECNET8:
            self.emotion_labels.append('Contempt')

        self._initialize_model()

    def _initialize_model(self) -> None:
        """Loads and initializes the TorchScript model for inference."""
        import torch

        try:
            self.model = torch.jit.load(self.model_path, map_location=self.device)
            self.model.eval()
            # Warm-up with a dummy input for faster first inference
            dummy_input = torch.randn(1, 3, *self.input_size).to(self.device)
            with torch.no_grad():
                self.model(dummy_input)
            Logger.info(f'Successfully initialized Emotion model on {self.device}')
        except Exception as e:
            Logger.error(f"Failed to load Emotion model from '{self.model_path}'", exc_info=True)
            raise RuntimeError(f'Failed to initialize Emotion model: {e}') from e

    def preprocess(self, image: np.ndarray, landmarks: list | np.ndarray) -> torch.Tensor:
        """Aligns the face using landmarks and preprocesses it into a tensor.

        Args:
            image (np.ndarray): The full input image in BGR format.
            landmarks (list | np.ndarray): The 5-point facial landmarks.

        Returns:
            torch.Tensor: The preprocessed image tensor ready for inference.

        Raises:
            ValueError: If `image` is empty, not 3-channel BGR, or not `uint8`.
        """
        import torch

        validate_image(image)
        landmarks = np.asarray(landmarks)

        aligned_image, _ = face_alignment(image, landmarks)

        # Convert BGR to RGB, resize, normalize, and convert to a CHW tensor
        rgb_image = cv2.cvtColor(aligned_image, cv2.COLOR_BGR2RGB)
        resized_image = cv2.resize(rgb_image, self.input_size).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized_image = (resized_image - mean) / std
        transposed_image = normalized_image.transpose((2, 0, 1))

        return torch.from_numpy(transposed_image).unsqueeze(0).to(self.device)

    def postprocess(self, prediction: torch.Tensor) -> EmotionResult:
        """Processes the raw model output to get the emotion label and confidence score."""
        import torch

        probabilities = torch.nn.functional.softmax(prediction, dim=1).squeeze().cpu().numpy()
        pred_index = np.argmax(probabilities)
        emotion_label = self.emotion_labels[pred_index]
        confidence = float(probabilities[pred_index])
        return EmotionResult(emotion=emotion_label, confidence=confidence)

    def predict(self, image: np.ndarray, face: Face) -> EmotionResult:
        """Predict emotion and enrich the Face in-place.

        Args:
            image: The full input image in BGR format.
            face: Detected face; `face.landmarks` is used for alignment.

        Returns:
            `EmotionResult` with emotion label and confidence score.
        """
        import torch

        input_tensor = self.preprocess(image, face.landmarks)
        with torch.no_grad():
            output = self.model(input_tensor)
            if isinstance(output, tuple):
                output = output[0]

        result = self.postprocess(output)
        face.emotion = result.emotion
        face.emotion_confidence = result.confidence
        return result
