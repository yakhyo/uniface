# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import cv2
import numpy as np

from uniface.attribute.base import BaseAttribute
from uniface.common import softmax, validate_image
from uniface.constants import HSEmotionWeights
from uniface.face_utils import face_alignment
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.onnx_utils import create_onnx_session
from uniface.types import EmotionResult, Face

__all__ = ['HSEmotion']


class HSEmotion(BaseAttribute):
    """HSEmotion facial expression model using ONNX Runtime.

    Returns the same labels as `Emotion` without needing PyTorch. It requires
    5-point facial landmarks for alignment.

    Reference:
        https://github.com/av-savchenko/face-emotion-recognition

    Args:
        model_name: Model weights to load. `B2_7` predicts seven expressions, `B0_8` also
            predicts contempt. Defaults to `HSEmotionWeights.B2_7`.
        providers: ONNX Runtime execution providers. If None, auto-detects the best available provider.

    Raises:
        RuntimeError: If the ONNX model fails to load or initialize.

    Example:
        >>> from uniface.attribute import HSEmotion
        >>> emotion = HSEmotion()
        >>> result = emotion.predict(image, face)
    """

    def __init__(
        self,
        *,
        model_name: HSEmotionWeights = HSEmotionWeights.B2_7,
        providers: list[str] | None = None,
    ) -> None:
        Logger.info(f'Initializing HSEmotion with model={model_name.name}')
        # Alphabetical by the original names: anger, contempt, disgust, fear, happiness, ...
        self.emotion_labels = ['Angry', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        if model_name == HSEmotionWeights.B2_7:
            self.emotion_labels.remove('Contempt')

        self.providers = providers
        self.model_path = verify_model_weights(model_name)
        self._initialize_model()

    def _initialize_model(self) -> None:
        try:
            self.session = create_onnx_session(self.model_path, providers=self.providers)
            input_cfg = self.session.get_inputs()[0]
            self.input_name = input_cfg.name
            self.input_size = tuple(input_cfg.shape[2:4][::-1])  # (width, height)
            self.output_names = [output.name for output in self.session.get_outputs()]
        except Exception as e:
            Logger.error(f"Failed to load HSEmotion model from '{self.model_path}'", exc_info=True)
            raise RuntimeError(f'Failed to initialize HSEmotion model: {e}') from e

    def preprocess(self, image: np.ndarray, landmarks: list | np.ndarray) -> np.ndarray:
        """Align the face and convert it to a normalized (1, 3, H, W) tensor."""
        validate_image(image)
        aligned, _ = face_alignment(image, np.asarray(landmarks), image_size=(224, 224))

        rgb = cv2.cvtColor(cv2.resize(aligned, self.input_size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return ((rgb - mean) / std).transpose(2, 0, 1)[np.newaxis]

    def postprocess(self, prediction: np.ndarray) -> EmotionResult:
        """Convert (1, N) logits into the top label and its softmax probability."""
        probabilities = softmax(prediction[0])
        index = int(np.argmax(probabilities))
        return EmotionResult(emotion=self.emotion_labels[index], confidence=float(probabilities[index]))

    def predict(self, image: np.ndarray, face: Face) -> EmotionResult:
        """Predict the expression from `face.landmarks` and enrich the Face in-place."""
        input_tensor = self.preprocess(image, face.landmarks)
        output = self.session.run(self.output_names, {self.input_name: input_tensor})[0]

        result = self.postprocess(output)
        face.emotion = result.emotion
        face.emotion_confidence = result.confidence
        return result
