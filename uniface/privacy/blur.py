# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import cv2
import numpy as np

if TYPE_CHECKING:
    from uniface.types import Face

__all__ = ['BlurFace', 'EllipticalBlur']

_MAX_BLOCKS_ACROSS = 8
_BLUR_SIDE = 64


def _blur_shrunk(region: np.ndarray, kernel_size: int, median: bool = False) -> np.ndarray:
    """Blur a copy of the region shrunk to a short side of ``_BLUR_SIDE`` pixels, then scale it back up.

    The result looks like a blur at full size, but its cost no longer grows with the region and the kernel.
    """
    h, w = region.shape[:2]
    scale = max(1.0, min(h, w) / _BLUR_SIDE)
    small = cv2.resize(region, (max(1, round(w / scale)), max(1, round(h / scale))), interpolation=cv2.INTER_AREA)
    k = max(3, round(kernel_size / scale)) | 1
    small = cv2.medianBlur(small, k) if median else cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _gaussian_blur(region: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Apply Gaussian blur to a region."""
    h, w = region.shape[:2]
    kernel_size = max(3, int((min(h, w) / 7) * strength)) | 1
    return _blur_shrunk(region, kernel_size)


def _median_blur(region: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Apply median blur to a region."""
    h, w = region.shape[:2]
    kernel_size = max(3, int((min(h, w) / 7) * strength)) | 1
    return _blur_shrunk(region, kernel_size, median=True)


def _pixelate_blur(region: np.ndarray, blocks: int = 10) -> np.ndarray:
    """Apply pixelation to a region."""
    h, w = region.shape[:2]
    # Face recognition still matches a face shown in more blocks than this
    blocks = max(blocks, min(h, w) // _MAX_BLOCKS_ACROSS)
    temp_h, temp_w = max(1, h // blocks), max(1, w // blocks)
    temp = cv2.resize(region, (temp_w, temp_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)


def _blackout_blur(region: np.ndarray, color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Replace region with solid color."""
    return np.full_like(region, color)


class EllipticalBlur:
    """Elliptical blur with soft, feathered edges.

    This blur applies Gaussian blur within an elliptical mask that follows
    the natural oval shape of faces, using the image around each face for proper blending.

    Args:
        blur_strength (float): Blur intensity multiplier. Defaults to 5.0.
        margin (int): Extra pixels to extend ellipse beyond bbox. Defaults to 20.
    """

    def __init__(self, *, blur_strength: float = 5.0, margin: int = 20):
        self.blur_strength = blur_strength
        self.margin = margin

    def __call__(
        self,
        image: np.ndarray,
        bboxes: list[tuple | list],
        inplace: bool = False,
    ) -> np.ndarray:
        if not inplace:
            image = image.copy()

        h, w = image.shape[:2]

        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox)
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            axes_x = (x2 - x1) // 2 + self.margin
            axes_y = (y2 - y1) // 2 + self.margin
            kernel_size = max(3, int((min(axes_y, axes_x) * 2 / 7) * self.blur_strength)) | 1
            # Radius of the blur that softens the mask edge: wider on large faces, so it fades out fully
            feather = max(25, min(axes_x, axes_y) // 8)

            # Only the ellipse and its feathered edge can change, so work on that region alone
            rx1, ry1 = max(0, center_x - abs(axes_x) - feather), max(0, center_y - abs(axes_y) - feather)
            rx2, ry2 = min(w, center_x + abs(axes_x) + feather + 1), min(h, center_y + abs(axes_y) + feather + 1)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            region = image[ry1:ry2, rx1:rx2]

            # Create soft elliptical mask
            mask = np.zeros(region.shape[:2], dtype=np.float32)
            cv2.ellipse(mask, (center_x - rx1, center_y - ry1), (axes_x, axes_y), 0, 0, 360, 1.0, -1)
            mask = _blur_shrunk(mask, 2 * feather + 1)

            blurred = _blur_shrunk(region, kernel_size)
            image[ry1:ry2, rx1:rx2] = cv2.blendLinear(blurred, region, mask, 1 - mask)

        return image


class BlurFace:
    """Face blurring with multiple anonymization methods.

    Args:
        method (str): Blur method - 'gaussian', 'pixelate', 'blackout', 'elliptical', or 'median'.
            Defaults to 'pixelate'.
        blur_strength (float): Intensity for gaussian/elliptical/median. Defaults to 5.0.
        pixel_blocks (int): Smallest block size in pixels for pixelate. Larger faces get larger
            blocks, so that at most 8 span the face. Defaults to 15.
        color (tuple[int, int, int]): Fill color (BGR) for blackout. Defaults to (0, 0, 0).
        margin (int): Edge margin for elliptical. Defaults to 20.

    Example:
        >>> blurrer = BlurFace(method='pixelate')
        >>> anonymized = blurrer.anonymize(image, faces)
    """

    VALID_METHODS: ClassVar[set[str]] = {'gaussian', 'pixelate', 'blackout', 'elliptical', 'median'}

    def __init__(
        self,
        *,
        method: str = 'pixelate',
        blur_strength: float = 5.0,
        pixel_blocks: int = 15,
        color: tuple[int, int, int] = (0, 0, 0),
        margin: int = 20,
    ):
        self.method = method.lower()
        self._blur_strength = blur_strength
        self._pixel_blocks = pixel_blocks
        self._color = color
        self._margin = margin

        if self.method not in self.VALID_METHODS:
            raise ValueError(f"Invalid blur method: '{method}'. Choose from: {sorted(self.VALID_METHODS)}")

        if self.method == 'elliptical':
            self._elliptical = EllipticalBlur(blur_strength=blur_strength, margin=margin)

    def _blur_region(self, region: np.ndarray) -> np.ndarray:
        """Apply blur to a single region based on the configured method."""
        if self.method == 'gaussian':
            return _gaussian_blur(region, self._blur_strength)
        elif self.method == 'median':
            return _median_blur(region, self._blur_strength)
        elif self.method == 'pixelate':
            return _pixelate_blur(region, self._pixel_blocks)
        elif self.method == 'blackout':
            return _blackout_blur(region, self._color)
        return region  # unreachable: blur_regions dispatches 'elliptical' before _blur_region is called

    def anonymize(
        self,
        image: np.ndarray,
        faces: list[Face],
        inplace: bool = False,
    ) -> np.ndarray:
        """Anonymize faces in an image.

        Args:
            image (np.ndarray): Input image (BGR format).
            faces (list[Face]): Detected faces. Each face's `bbox` [x1, y1, x2, y2] is anonymized.
            inplace (bool): Modify image in-place if True. Defaults to False.

        Returns:
            np.ndarray: Image with anonymized faces.
        """
        if not faces:
            return image if inplace else image.copy()

        bboxes = [face.bbox for face in faces]
        return self.blur_regions(image, bboxes, inplace)

    def blur_regions(
        self,
        image: np.ndarray,
        bboxes: list[tuple | list],
        inplace: bool = False,
    ) -> np.ndarray:
        """Blur specific rectangular regions in an image.

        Args:
            image (np.ndarray): Input image (BGR format).
            bboxes (List): Bounding boxes as [x1, y1, x2, y2].
            inplace (bool): Modify image in-place if True. Defaults to False.

        Returns:
            np.ndarray: Image with blurred regions.
        """
        if not bboxes:
            return image if inplace else image.copy()

        if self.method == 'elliptical':
            return self._elliptical(image, bboxes, inplace)

        if not inplace:
            image = image.copy()

        h, w = image.shape[:2]

        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                image[y1:y2, x1:x2] = self._blur_region(image[y1:y2, x1:x2])

        return image

    def __repr__(self) -> str:
        return f"BlurFace(method='{self.method}')"
