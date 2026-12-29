# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import cv2
import numpy as np

from uniface.common import validate_image
from uniface.constants import SegFormerWeights
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.onnx_utils import create_onnx_session

from .base import BaseFaceParser

__all__ = ['SegFormer']


class SegFormer(BaseFaceParser):
    """SegFormer: Transformer-based Face Parsing with ONNX Runtime.

    SegFormer segments a face image into the same 19 facial component classes as
    BiSeNet (skin, brows, eyes, nose, lips, hair, etc.) and takes the same input: a
    face crop in BGR format, resized to 512x512 internally. Its encoder is a Mix
    Transformer (MiT) pretrained on ImageNet; the decoder is a light MLP head.

    SegFormer-B0 is smaller than both BiSeNet models and more accurate on LaPa
    (mean F1 75.9 vs 74.7 and 75.0); SegFormer-B1 reaches 77.1 and SegFormer-B2
    is the most accurate (77.8).
    It is slower on CPU: B0 is about 2.5x slower than BiSeNet ResNet18 per face.
    The weights are for non-commercial use only: the encoder starts from NVIDIA's
    MiT weights and the models were trained on CelebAMask-HQ.

    Raises:
        RuntimeError: If the ONNX model fails to load or initialize.

    References:
        https://arxiv.org/abs/2105.15203
        https://github.com/yakhyo/face-parsing

    Args:
        model_name (SegFormerWeights): The enum specifying the parsing model to load.
            Options: B0, B1, B2.
            Defaults to `SegFormerWeights.B0`.
        providers (list[str] | None): ONNX Runtime execution providers. If None, auto-detects
            the best available provider. Example: ['CPUExecutionProvider'] to force CPU.

    Attributes:
        input_size (tuple[int, int]): Model input dimensions (width, height), read from the ONNX model.
        input_mean (np.ndarray): Per-channel mean values for normalization (ImageNet).
        input_std (np.ndarray): Per-channel std values for normalization (ImageNet).
        mask_type (str): Output type identifier - "class_ids" for SegFormer.

    Example:
        >>> from uniface.parsing import SegFormer
        >>> from uniface.constants import SegFormerWeights
        >>> from uniface import RetinaFace
        >>>
        >>> detector = RetinaFace()
        >>> parser = SegFormer(model_name=SegFormerWeights.B2)
        >>>
        >>> faces = detector.detect(image)
        >>> for face in faces:
        ...     x1, y1, x2, y2 = map(int, face.bbox[:4])
        ...     face_crop = image[y1:y2, x1:x2]
        ...     if face_crop.size == 0:
        ...         continue
        ...     mask = parser.parse(face_crop)
        ...     print(f'Mask shape: {mask.shape}, unique classes: {np.unique(mask)}')
    """

    mask_type = 'class_ids'

    def __init__(
        self,
        *,
        model_name: SegFormerWeights = SegFormerWeights.B0,
        providers: list[str] | None = None,
    ) -> None:
        Logger.info(f'Initializing SegFormer with model={model_name}')

        self.input_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.input_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.providers = providers

        self.model_path = verify_model_weights(model_name)
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize the ONNX model from the stored model path.

        Raises:
            RuntimeError: If the model fails to load or initialize.
        """
        try:
            self.session = create_onnx_session(self.model_path, providers=self.providers, coreml=False)

            # Get input configuration
            input_cfg = self.session.get_inputs()[0]
            input_shape = input_cfg.shape
            self.input_name = input_cfg.name
            self.input_size = tuple(input_shape[2:4][::-1])  # Update from model

            # Get output configuration
            outputs = self.session.get_outputs()
            self.output_names = [output.name for output in outputs]

            Logger.info(f'SegFormer initialized with input size {self.input_size}')

        except Exception as e:
            Logger.error(f"Failed to load parsing model from '{self.model_path}'", exc_info=True)
            raise RuntimeError(f'Failed to initialize parsing model: {e}') from e

    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """Preprocess a face image for parsing.

        Args:
            face_image (np.ndarray): A face image in BGR format.

        Returns:
            np.ndarray: Preprocessed image tensor with shape (1, 3, H, W).

        Raises:
            ValueError: If `face_image` is empty, not 3-channel BGR, or not `uint8`.
        """
        validate_image(face_image)

        # Convert BGR to RGB
        image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

        # Resize to model input size
        image = cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)

        # Normalize to [0, 1] and apply normalization
        image = image.astype(np.float32) / 255.0
        image = (image - self.input_mean) / self.input_std

        # HWC -> CHW -> NCHW
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0).astype(np.float32)

        return image

    def postprocess(self, outputs: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
        """Postprocess model output to segmentation mask.

        Args:
            outputs (np.ndarray): Raw model output.
            original_size (tuple[int, int]): Original image size (width, height).

        Returns:
            np.ndarray: Segmentation mask resized to original dimensions.
        """
        # Get the class with highest score for each pixel
        predicted_mask = outputs.squeeze(0).argmax(0).astype(np.uint8)

        # Resize back to original size
        restored_mask = cv2.resize(predicted_mask, original_size, interpolation=cv2.INTER_NEAREST)

        return restored_mask

    def parse(self, image: np.ndarray, *, landmarks: np.ndarray | None = None) -> np.ndarray:
        """Perform end-to-end face parsing on a face image.

        SegFormer operates on face crops and does not require landmarks.
        The `landmarks` parameter is accepted for API compatibility but ignored.

        Args:
            image (np.ndarray): A face image in BGR format.
            landmarks (np.ndarray | None): Ignored. Accepted for interface
                compatibility with `BaseFaceParser`.

        Returns:
            np.ndarray: Segmentation mask with the same size as input image.
        """
        original_size = (image.shape[1], image.shape[0])  # (width, height)
        input_tensor = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

        return self.postprocess(outputs[0], original_size)
