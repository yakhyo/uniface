# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import math
import sys
from typing import Literal

import cv2
import numpy as np

from uniface.common import distance2bbox, distance2kps, non_max_suppression, resize_image
from uniface.constants import SCRFDWeights
from uniface.log import Logger
from uniface.model_store import verify_model_weights
from uniface.onnx_utils import create_onnx_session
from uniface.types import Face

from .base import BaseDetector

__all__ = ['SCRFD']


class SCRFD(BaseDetector):
    """Face detector based on the SCRFD architecture.

    Title: "Sample and Computation Redistribution for Efficient Face Detection"
    Paper: https://arxiv.org/abs/2105.04714
    Code: https://github.com/yakhyo/scrfd-pytorch

    Args:
        model_name (SCRFDWeights): Predefined model enum (e.g., `SCRFD_10G_KPS`).
            Specifies the SCRFD variant to load. Defaults to SCRFD_10G_KPS.
        confidence_threshold (float): Confidence threshold for filtering detections. Defaults to 0.5.
        nms_threshold (float): Non-Maximum Suppression threshold. Defaults to 0.4.
        input_size (tuple[int, int]): Input image size (width, height). Both values must be
            multiples of 8. Defaults to (640, 640).
        providers (list[str] | None): ONNX Runtime execution providers. If None, auto-detects
            the best available provider. Example: ['CPUExecutionProvider'] to force CPU.
            On macOS, SCRFD always runs on the CPU.

    Attributes:
        model_name (SCRFDWeights): Selected model variant.
        confidence_threshold (float): Threshold used to filter low-confidence detections.
        nms_threshold (float): Threshold used during NMS to suppress overlapping boxes.
        input_size (tuple[int, int]): Image size to which inputs are resized before inference.
        _feat_stride_fpn (list[int]): Feature map strides corresponding to each detection level.
        _num_anchors (int): Number of anchors per feature location.
        _center_cache (Dict): Cached anchor centers and strides per input size.
        _model_path (str): Absolute path to the downloaded/verified model weights.

    Raises:
        ValueError: If the model weights are invalid or not found, or `input_size` is not a multiple of 8.
        RuntimeError: If the ONNX model fails to load or initialize.
    """

    supports_landmarks = True
    supports_alignment = True

    def __init__(
        self,
        *,
        model_name: SCRFDWeights = SCRFDWeights.SCRFD_10G_KPS,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        input_size: tuple[int, int] = (640, 640),
        providers: list[str] | None = None,
    ) -> None:
        # shortcut: the scrfd-pytorch export fails on CoreML, so SCRFD uses the CPU on macOS; remove once it runs there
        if sys.platform == 'darwin':
            providers = ['CPUExecutionProvider']

        super().__init__(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
            input_size=input_size,
            providers=providers,
        )

        if input_size[0] <= 0 or input_size[1] <= 0 or input_size[0] % 8 != 0 or input_size[1] % 8 != 0:
            raise ValueError(f'input_size dimensions must be positive multiples of 8, got {input_size}')

        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.providers = providers

        # ------- SCRFD model params ------
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2
        self._center_cache = {}
        # ---------------------------------

        Logger.info(
            f'Initializing SCRFD with model={self.model_name}, confidence_threshold={self.confidence_threshold}, '
            f'nms_threshold={self.nms_threshold}, input_size={self.input_size}'
        )

        self._model_path = verify_model_weights(self.model_name)
        Logger.info(f'Verified model weights located at: {self._model_path}')

        self._initialize_model(self._model_path)

    def _initialize_model(self, model_path: str) -> None:
        """Initialize an ONNX model session from the given path.

        Args:
            model_path: The file path to the ONNX model.

        Raises:
            RuntimeError: If the model fails to load.
        """
        try:
            self.session = create_onnx_session(model_path, providers=self.providers)
            self.input_names = self.session.get_inputs()[0].name
            self.output_names = [x.name for x in self.session.get_outputs()]
            Logger.info(f'Successfully initialized the model from {model_path}')
        except Exception as e:
            Logger.error(f"Failed to load model from '{model_path}': {e}", exc_info=True)
            raise RuntimeError(f"Failed to initialize model session for '{model_path}'") from e

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for inference.

        Converts BGR input to RGB and normalizes with mean 127.5 and std 128.0.

        Args:
            image: Input image with shape (H, W, C) in BGR format.

        Returns:
            Preprocessed image tensor with shape (1, C, H, W).
        """
        return cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 128.0,
            size=(image.shape[1], image.shape[0]),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )

    def inference(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        """Perform model inference on the preprocessed image tensor.

        Args:
            input_tensor: Preprocessed input tensor with shape (1, C, H, W).

        Returns:
            List of raw model outputs.
        """
        return self.session.run(self.output_names, {self.input_names: input_tensor})

    def _anchors(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Build the anchor centers and strides for one input size.

        Anchors follow the model's output order: level, row, column, anchor.

        Args:
            height: Height of the model input.
            width: Width of the model input.

        Returns:
            Tuple of (centers, strides) with shapes (n, 2) as [x, y] and (n, 1).
        """
        cache_key = (height, width)
        if cache_key in self._center_cache:
            return self._center_cache[cache_key]

        centers, strides = [], []
        for stride in self._feat_stride_fpn:
            fm_height, fm_width = math.ceil(height / stride), math.ceil(width / stride)
            y, x = np.mgrid[:fm_height, :fm_width]
            level = (np.stack((x, y), axis=-1).astype(np.float32) * stride).reshape(-1, 2)
            level = np.repeat(level, self._num_anchors, axis=0)
            centers.append(level)
            strides.append(np.full((len(level), 1), stride, dtype=np.float32))

        anchors = (np.concatenate(centers), np.concatenate(strides))
        if len(self._center_cache) < 100:
            self._center_cache[cache_key] = anchors
        return anchors

    def postprocess(
        self,
        outputs: list[np.ndarray],
        image_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode model outputs and keep the anchors above the confidence threshold.

        Args:
            outputs: Raw model outputs as [loc (1, n, 4), conf (1, n, 1), landmarks (1, n, 10)].
            image_size: Size of the model input as (height, width).

        Returns:
            Tuple of (scores, bboxes, landmarks) with shapes (k,), (k, 4) and (k, 5, 2),
            in model-input pixels.
        """
        loc, conf, kps = (output[0] for output in outputs)
        centers, strides = self._anchors(*image_size)

        scores = conf[:, 0]
        keep = scores >= self.confidence_threshold

        bboxes = distance2bbox(centers, loc * strides)
        landmarks = distance2kps(centers, kps * strides).reshape(-1, 5, 2)

        return scores[keep], bboxes[keep], landmarks[keep]

    def detect(
        self,
        image: np.ndarray,
        *,
        max_num: int = 0,
        metric: Literal['default', 'max'] = 'max',
        center_weight: float = 2.0,
    ) -> list[Face]:
        """Perform face detection on an input image and return bounding boxes and facial landmarks.

        Args:
            image (np.ndarray): Input image as a NumPy array of shape (H, W, C).
            max_num (int): Maximum number of detections to return. Use 0 to return all detections. Defaults to 0.
            metric (Literal["default", "max"]): Metric for ranking detections when `max_num` is limited.
                - "default": Prioritize detections closer to the image center.
                - "max": Prioritize detections with larger bounding box areas.
            center_weight (float): Weight for penalizing detections farther from the image center
                when using the "default" metric. Defaults to 2.0.

        Returns:
            list[Face]: List of Face objects, each containing:
                - bbox (np.ndarray): Bounding box coordinates with shape (4,) as [x1, y1, x2, y2]
                - confidence (float): Detection confidence score (0.0 to 1.0)
                - landmarks (np.ndarray): 5-point facial landmarks with shape (5, 2)

        Example:
            >>> faces = detector.detect(image)
            >>> for face in faces:
            ...     bbox = face.bbox  # np.ndarray with shape (4,)
            ...     confidence = face.confidence  # float
            ...     landmarks = face.landmarks  # np.ndarray with shape (5, 2)
            ...     # Can pass landmarks directly to recognition
            ...     embedding = recognizer.get_normalized_embedding(image, face.landmarks)
        """

        original_height, original_width = image.shape[:2]

        image, resize_factors = resize_image(image, target_shape=self.input_size)

        image_tensor = self.preprocess(image)

        outputs = self.inference(image_tensor)

        # Postprocessing
        scores, bboxes, landmarks = self.postprocess(outputs, image_size=image.shape[:2])

        # Handle case when no faces are detected
        if len(scores) == 0:
            return []

        order = scores.argsort()[::-1]

        bboxes = bboxes / np.tile(resize_factors, 2)
        landmarks = landmarks / resize_factors

        pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]

        keep = non_max_suppression(pre_det, threshold=self.nms_threshold)

        detections = pre_det[keep, :]
        landmarks = landmarks[order, :, :]
        landmarks = landmarks[keep, :, :].astype(np.float32)

        # Filter to top max_num faces if requested
        detections, landmarks = self._select_top_detections(
            detections, landmarks, max_num, (original_height, original_width), metric, center_weight
        )

        return self._detections_to_faces(detections, landmarks)
