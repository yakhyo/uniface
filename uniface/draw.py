# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING

import cv2
import numpy as np

from uniface.common import validate_image

if TYPE_CHECKING:
    from uniface.types import Face

__all__ = [
    'FACE_PARSING_COLORS',
    'FACE_PARSING_LABELS',
    'calculate_optimal_line_thickness',
    'calculate_optimal_text_scale',
    'draw_corner_bbox',
    'draw_detections',
    'draw_gaze',
    'draw_head_pose',
    'draw_head_pose_axis',
    'draw_head_pose_cube',
    'draw_landmarks',
    'draw_mesh',
    'draw_quality_score',
    'draw_text_label',
    'draw_tracks',
    'vis_parsing_maps',
]

# Face parsing component names (19 classes)
FACE_PARSING_LABELS = [
    'background',
    'skin',
    'l_brow',
    'r_brow',
    'l_eye',
    'r_eye',
    'eye_g',
    'l_ear',
    'r_ear',
    'ear_r',
    'nose',
    'mouth',
    'u_lip',
    'l_lip',
    'neck',
    'neck_l',
    'cloth',
    'hair',
    'hat',
]

# Color palette for face parsing visualization (BGR).
# Element-reversed from the standard CelebAMask-HQ RGB palette so the visual
# class→color mapping matches what users saw with the original implementation.
FACE_PARSING_COLORS = [
    [0, 0, 0],
    [0, 85, 255],
    [0, 170, 255],
    [85, 0, 255],
    [170, 0, 255],
    [0, 255, 0],
    [0, 255, 85],
    [0, 255, 170],
    [85, 255, 0],
    [170, 255, 0],
    [255, 0, 0],
    [255, 0, 85],
    [255, 0, 170],
    [255, 85, 0],
    [255, 170, 0],
    [0, 255, 255],
    [85, 255, 255],
    [170, 255, 255],
    [255, 0, 255],
]

#: Iris points of a 478-point mesh, drawn red so they read against the mesh points.
_IRIS_COLOR = (60, 60, 255)

#: Default face box color: amber #FFC53D (BGR), clear on skin and on light or dark backgrounds.
_BOX_COLOR = (61, 197, 255)

#: Gaze arrows and the head-pose cube: cyan #22D3EE (BGR), apart from the amber boxes.
_POSE_COLOR = (238, 211, 34)


def _subpx(points) -> np.ndarray:
    """Points as OpenCV `shift=4` fixed-point coordinates, for anti-aliased sub-pixel drawing."""
    return np.round(np.asarray(points, dtype=float) * 16).astype(np.int32)


def _blend_layer(image: np.ndarray, pts: np.ndarray, pad: int, paint, alpha: float = 0.25) -> None:
    """Blend what `paint(layer, origin)` draws back onto `image` at `alpha`, only around `pts`.

    `layer` is a copy of just that region, so `paint` must subtract `origin`, the region's top-left
    pixel, from every point it draws.
    """
    h, w = image.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + pad
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x0 >= x1 or y0 >= y1:
        return
    region = image[y0:y1, x0:x1]
    layer = region.copy()
    paint(layer, np.array([x0, y0]))
    region[:] = cv2.addWeighted(layer, alpha, region, 1 - alpha, 0)


def _dots(image: np.ndarray, points, radius: int, color: tuple[int, int, int]) -> None:
    """Anti-aliased dots, each over a soft dark ring so it reads on light and dark skin alike."""
    if not len(points):
        return
    pts = np.asarray(points, dtype=float)[:, :2]
    ring = round(radius * 1.45 * 16)

    def shade(layer, origin):
        for p in _subpx(pts - origin):
            cv2.circle(layer, tuple(p), ring, (0, 0, 0), -1, cv2.LINE_AA, shift=4)

    _blend_layer(image, pts, int(radius * 1.45) + 2, shade, alpha=0.35)
    for p in _subpx(pts):
        cv2.circle(image, tuple(p), radius * 16, color, -1, cv2.LINE_AA, shift=4)


def _arrow(image: np.ndarray, start, end, color: tuple[int, int, int], thickness: int) -> None:
    """An anti-aliased arrow with a filled head over a soft dark shadow."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    d = end - start
    n = float(np.hypot(*d))
    if n < 1:
        return
    u = d / n
    head = min(thickness * 3.4, n * 0.6)
    side = np.array([-u[1], u[0]]) * head * 0.48
    tip = np.array([end, end - u * head + side, end - u * head - side])
    shaft = np.array([start, end - u * head * 0.8])

    def shadow(layer, origin):
        a, b = _subpx(shaft - origin)
        cv2.line(layer, tuple(a), tuple(b), (0, 0, 0), thickness + 3, cv2.LINE_AA, shift=4)
        cv2.fillPoly(layer, [_subpx(tip - origin)], (0, 0, 0), cv2.LINE_AA, shift=4)

    _blend_layer(image, np.vstack([shaft, tip]), thickness + 3, shadow)
    cv2.line(image, tuple(_subpx(shaft[0])), tuple(_subpx(shaft[1])), color, thickness, cv2.LINE_AA, shift=4)
    cv2.fillPoly(image, [_subpx(tip)], color, cv2.LINE_AA, shift=4)


def _get_color(idx: int) -> tuple[int, int, int]:
    """Get a visually distinct BGR color for a given index.

    Uses golden-ratio hue stepping in HSV space to maximize perceptual
    separation between consecutive indices. Works for any non-negative index.

    Args:
        idx: Non-negative integer index (e.g. track ID).

    Returns:
        BGR color tuple suitable for OpenCV drawing functions.
    """
    golden_ratio = 0.618033988749895
    hue = (idx * golden_ratio) % 1.0
    # HSV -> RGB with fixed saturation=0.85 and value=0.95 for vivid colors
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def calculate_optimal_line_thickness(resolution_wh: tuple[int, int]) -> int:
    """Calculate adaptive line thickness based on image resolution.

    Args:
        resolution_wh: Image resolution as `(width, height)`.

    Returns:
        Recommended line thickness in pixels.

    Example:
        >>> calculate_optimal_line_thickness((1920, 1080))
        4
        >>> calculate_optimal_line_thickness((640, 480))
        2
    """
    return max(round(sum(resolution_wh) / 2 * 0.003), 2)


def _face_weights(image: np.ndarray, bbox) -> tuple[int, int]:
    """Line thickness and landmark dot radius for one face.

    A face a third of the image tall gets the full image-size thickness; smaller faces get thinner lines
    (by the square root of their size, down to 2 px) and dots about 4% of their size, so a small face in a
    large image is not buried under heavy marks.
    """
    full = calculate_optimal_line_thickness(image.shape[1::-1])
    face = max(0.0, float(min(bbox[2] - bbox[0], bbox[3] - bbox[1])))
    thickness = int(np.clip(round(full * np.sqrt(face / (min(image.shape[:2]) / 3))), 2, full))
    return thickness, int(np.clip(round(face * 0.04), 1, thickness + 1))


def _label_scale(thickness: int) -> float:
    """Font scale for a face's label: text about five line widths tall, so it grows with the image like the lines."""
    return max(0.4, 0.22 * thickness)


def _box(image: np.ndarray, bbox, color: tuple[int, int, int], thickness: int, corner: bool) -> None:
    """One face's box: rounded corner brackets, or a plain rectangle."""
    if corner:
        draw_corner_bbox(image, bbox, color=color, thickness=thickness)
    else:
        x1, y1, x2, y2 = map(int, bbox[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)


def _label(image: np.ndarray, bbox, text: str, color, thickness: int, text_color=(0, 0, 0)) -> None:
    """A label on the top-left corner of one face's box, sized like the box lines."""
    x, y = int(bbox[0]), int(bbox[1])
    draw_text_label(image, text, x, y, bg_color=color, text_color=text_color, font_scale=_label_scale(thickness))


def _pose_axes(pitch: float, yaw: float, roll: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The head's x, y and z axes projected onto the image, from angles in degrees."""
    yaw_r, pitch_r, roll_r = np.radians([-yaw, pitch, roll])
    cos_y, sin_y = np.cos(yaw_r), np.sin(yaw_r)
    cos_p, sin_p = np.cos(pitch_r), np.sin(pitch_r)
    cos_r, sin_r = np.cos(roll_r), np.sin(roll_r)
    ex = np.array([cos_y * cos_r, cos_p * sin_r + cos_r * sin_p * sin_y])
    ey = np.array([-cos_y * sin_r, cos_p * cos_r - sin_p * sin_y * sin_r])
    ez = np.array([sin_y, -cos_y * sin_p])
    return ex, ey, ez


def calculate_optimal_text_scale(resolution_wh: tuple[int, int]) -> float:
    """Calculate adaptive font scale based on image resolution.

    Args:
        resolution_wh: Image resolution as `(width, height)`.

    Returns:
        Recommended font scale factor.

    Example:
        >>> calculate_optimal_text_scale((1920, 1080))
        1.08
        >>> calculate_optimal_text_scale((640, 480))
        0.48
    """
    return min(resolution_wh) * 1e-3


def draw_corner_bbox(
    image: np.ndarray,
    bbox: np.ndarray,
    color: tuple[int, int, int] = _BOX_COLOR,
    thickness: int | None = None,
    proportion: float = 0.2,
    roundness: float = 0.35,
) -> None:
    """Draw a bounding box with rounded corner brackets on an image.

    Draws a faint full outline and thick corner brackets over a soft dark shadow,
    so the box reads on bright and dark backgrounds alike.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Bounding box in xyxy format `[x1, y1, x2, y2]`.
        color: BGR color of the box. Defaults to amber `(61, 197, 255)`.
        thickness: Thickness of corner bracket lines. Defaults to a weight set by the face's size, as in
            `draw_detections`.
        proportion: Corner length as a fraction of the shorter side.
            Defaults to 0.2.
        roundness: Corner radius as a fraction of the corner length; 0 draws
            square corners. Defaults to 0.35.
    """
    if thickness is None:
        thickness = _face_weights(image, bbox)[0]
    x1, y1, x2, y2 = map(int, bbox[:4])
    corner_length = int(proportion * min(x2 - x1, y2 - y1))
    r = int(roundness * corner_length)
    aa = cv2.LINE_AA

    def sides(layer, origin):
        ox, oy = map(int, origin)
        a1, b1, a2, b2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
        # Thin sides, stopping where the corner arcs start so no square corner shows
        cv2.line(layer, (a1 + r, b1), (a2 - r, b1), color, 1, aa)
        cv2.line(layer, (a1 + r, b2), (a2 - r, b2), color, 1, aa)
        cv2.line(layer, (a1, b1 + r), (a1, b2 - r), color, 1, aa)
        cv2.line(layer, (a2, b1 + r), (a2, b2 - r), color, 1, aa)

    def brackets(layer, origin, color, width):
        ox, oy = map(int, origin)
        a1, b1, a2, b2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
        # Per corner: arc center, arc start angle (OpenCV angles run clockwise), and the ends of its two arms
        corners = (
            ((a1 + r, b1 + r), 180, (a1 + corner_length, b1), (a1, b1 + corner_length)),
            ((a2 - r, b1 + r), 270, (a2 - corner_length, b1), (a2, b1 + corner_length)),
            ((a2 - r, b2 - r), 0, (a2 - corner_length, b2), (a2, b2 - corner_length)),
            ((a1 + r, b2 - r), 90, (a1 + corner_length, b2), (a1, b2 - corner_length)),
        )
        for (cx, cy), start, h_end, v_end in corners:
            if r > 0:
                cv2.ellipse(layer, (cx, cy), (r, r), 0, start, start + 90, color, width, aa)
            cv2.line(layer, (cx, h_end[1]), h_end, color, width, aa)
            cv2.line(layer, (v_end[0], cy), v_end, color, width, aa)

    box = np.array([[x1, y1], [x2, y2]])
    # A faint outline keeps the box shape without boxing in the face; a soft dark shadow under the
    # brackets keeps the color readable on bright and dark backgrounds alike
    _blend_layer(image, box, 1, sides, alpha=0.16)
    shadow_width = round(thickness * 1.9)
    _blend_layer(image, box, shadow_width, lambda layer, o: brackets(layer, o, (0, 0, 0), shadow_width), alpha=0.27)
    brackets(image, (0, 0), color, thickness)


def draw_text_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float | None = None,
    font_thickness: int | None = None,
    padding: int | None = None,
) -> None:
    """Draw text on a rounded chip above a given position.

    The label is placed so that its bottom edge sits at *y*, making it
    suitable for positioning above a bounding box top-left corner. A label
    that would leave the image is moved inside it.

    Args:
        image: Input image to draw on (modified in-place).
        text: The text string to render.
        x: Left x-coordinate for the label.
        y: Bottom y-coordinate for the label (e.g. `bbox[1]`).
        bg_color: BGR background fill color.
        text_color: BGR text color. Defaults to white.
        font_scale: OpenCV font scale factor. Defaults to the size face labels get for a face a third of
            the image tall, so the text grows with the image like the box lines.
        font_thickness: OpenCV font thickness. Defaults to `font_scale` rounded, at least 1.
        padding: Pixel padding around the text. Defaults to 10 times `font_scale`, at least 3.
    """
    if font_scale is None:
        font_scale = _label_scale(calculate_optimal_line_thickness(image.shape[1::-1]))
    font_thickness = font_thickness or max(1, round(font_scale))
    padding = padding if padding is not None else max(3, round(font_scale * 10))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    w, h = tw + padding * 2, th + baseline + padding * 2
    x = int(min(max(x, 0), max(image.shape[1] - w, 0)))
    y = int(min(max(y, h), image.shape[0]))
    x2, y1 = x + w, y - h
    r = max(1, round(h * 0.28))

    cv2.rectangle(image, (x + r, y1), (x2 - r, y), bg_color, -1)
    cv2.rectangle(image, (x, y1 + r), (x2, y - r), bg_color, -1)
    for cx, cy in ((x + r, y1 + r), (x2 - r, y1 + r), (x + r, y - r), (x2 - r, y - r)):
        cv2.circle(image, (cx, cy), r, bg_color, -1, cv2.LINE_AA)
    cv2.putText(
        image,
        text,
        (x + padding, y - padding - baseline // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        font_thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    *,
    image: np.ndarray,
    faces: list[Face] | None = None,
    bboxes: list[np.ndarray] | list[list[float]] | None = None,
    scores: np.ndarray | list[float] | None = None,
    landmarks: list[np.ndarray] | list[list[list[float]]] | None = None,
    vis_threshold: float = 0.6,
    draw_score: bool = False,
    corner_bbox: bool = True,
) -> None:
    """Draw bounding boxes, landmarks, and optional scores on an image.

    Modifies the image in-place.

    Accepts either a list of `Face` objects (preferred) or separate
    lists of bboxes, scores, and landmarks for backward compatibility.

    Args:
        image: Input image to draw on (modified in-place).
        faces: List of Face objects from detection. When provided,
            `bboxes`, `scores`, and `landmarks` are ignored.
        bboxes: List of bounding boxes in xyxy format `[x1, y1, x2, y2]`.
        scores: List of confidence scores.
        landmarks: List of landmark sets with shape `(5, 2)`.
        vis_threshold: Confidence threshold for filtering. Defaults to 0.6.
        draw_score: Whether to draw confidence scores. Defaults to False.
        corner_bbox: Use corner-style bounding boxes. Defaults to True.

    Raises:
        ValueError: If `faces` is None and any of `bboxes`, `scores`, or `landmarks`
            is missing, or if their lengths do not match.

    Example:
        >>> draw_detections(image=image, faces=faces)
        >>> draw_detections(image=image, faces=faces, vis_threshold=0.7, draw_score=True)
    """
    if faces is not None:
        bboxes = [f.bbox for f in faces]
        scores = [f.confidence for f in faces]
        landmarks = [f.landmarks for f in faces]
    elif bboxes is None or scores is None or landmarks is None:
        raise ValueError('Provide either faces or all of bboxes, scores, and landmarks')
    elif not (len(bboxes) == len(scores) == len(landmarks)):
        raise ValueError(
            f'Expected bboxes, scores, and landmarks to have the same length, '
            f'got {len(bboxes)}, {len(scores)}, and {len(landmarks)}'
        )

    for i, score in enumerate(scores):
        if score < vis_threshold:
            continue

        bbox = np.array(bboxes[i], dtype=np.int32)
        line_thickness, dot_radius = _face_weights(image, bbox)
        _box(image, bbox, _BOX_COLOR, line_thickness, corner_bbox)
        if draw_score:
            _label(image, bbox, f'{score:.2f}', _BOX_COLOR, line_thickness)

        if landmarks[i] is not None:
            _dots(image, landmarks[i], dot_radius, _BOX_COLOR)


def draw_mesh(
    image: np.ndarray,
    landmarks: np.ndarray,
    *,
    mode: str = 'partial',
    color: tuple[int, int, int] = (0, 255, 0),
    point_color: tuple[int, int, int] = (0, 220, 255),
    point_radius: int | None = None,
) -> np.ndarray:
    """Draw a dense face mesh onto an image.

    Args:
        image: Image to draw on, modified in place.
        landmarks: Dense landmarks with shape (N, 2) or (N, 3), where N is 468 or 478;
            the depth component is ignored. Typically `FaceMeshResult.landmarks`.
        mode: What to render.
            - `'partial'`: sparse contour edges plus every landmark point (default).
            - `'full'`: the dense tessellation, 2556 edges. Detailed but heavy —
              prefer `'partial'` or `'points'` for video.
            - `'points'`: landmark points only, no edges.
        color: Edge color in BGR.
        point_color: Landmark point color in BGR. A 478-point mesh draws its ten iris
            points separately, in red with a circle fitted to each, so they stand out.
        point_radius: Landmark dot radius in pixels. Defaults to the face height over 190,
            small enough that 468 dots stay apart around the eyes and lips.

    Returns:
        The annotated image (the same array that was passed in).

    Raises:
        ValueError: If `mode` is not one of the three supported values.

    Example:
        >>> results = FaceMesh().predict(image, faces)
        >>> draw_mesh(image, results[0].landmarks)
    """
    if mode not in ('full', 'partial', 'points'):
        raise ValueError(f"mode must be 'full', 'partial', or 'points', got {mode!r}")

    # Imported lazily: a module-level import would pull in uniface.landmark and
    # therefore onnxruntime, which is an optional extra. draw_mesh stays usable
    # in a numpy/OpenCV-only environment.
    from uniface.landmark._tessellation import (
        FACEMESH_TESSELATION_FULL,
        FACEMESH_TESSELATION_PARTIAL,
        IRIS_LEFT,
        IRIS_RIGHT,
        NUM_MESH_LANDMARKS,
    )

    points = np.rint(np.asarray(landmarks)[:, :2]).astype(np.int32)
    # The tessellation only indexes the mesh and the irises are drawn separately, so
    # keep the two sets apart from here on.
    mesh = points[:NUM_MESH_LANDMARKS]

    face_height = mesh[:, 1].max() - mesh[:, 1].min()
    radius = point_radius if point_radius is not None else max(1, round(face_height / 190))

    if mode in ('full', 'partial'):
        edges = FACEMESH_TESSELATION_FULL if mode == 'full' else FACEMESH_TESSELATION_PARTIAL
        cv2.polylines(image, points[np.asarray(edges, dtype=np.intp)], False, color, 1, cv2.LINE_AA)

    if mode in ('partial', 'points'):
        for x, y in mesh:
            cv2.circle(image, (x, y), radius, point_color, -1, cv2.LINE_AA)

    # Circle each iris and mark its five points. Slicing past a 468-point mesh yields
    # an empty array, so this is a no-op there rather than a branch. Drawn in every
    # mode, since the irises are the whole reason to pick the 478-point model.
    for iris in (points[IRIS_LEFT], points[IRIS_RIGHT]):
        if len(iris) == 0:
            continue
        center = iris[0]
        iris_radius = round(float(np.linalg.norm(iris[1:] - center, axis=1).mean()))
        cv2.circle(image, center, max(iris_radius, 1), _IRIS_COLOR, 1, cv2.LINE_AA)
        for x, y in iris:
            cv2.circle(image, (x, y), max(radius, 2), _IRIS_COLOR, -1, cv2.LINE_AA)

    return image


def draw_landmarks(
    image: np.ndarray,
    landmarks: np.ndarray,
    *,
    color: tuple[int, int, int] = _BOX_COLOR,
    radius: int | None = None,
) -> np.ndarray:
    """Draw facial landmark points, each over a soft dark ring.

    Args:
        image: Image to draw on, modified in place.
        landmarks: Points with shape (N, 2) or (N, 3), such as the 68, 98 or 106 points of `PIPNet`
            or `Landmark106`; the third column is ignored.
        color: BGR dot color. Defaults to amber.
        radius: Dot radius in pixels. Defaults to the height the points span over 100, small enough
            that neighbouring points stay apart.

    Returns:
        The annotated image (the same array that was passed in).

    Example:
        >>> points = Landmark106().get_landmarks(image, face.bbox)
        >>> draw_landmarks(image, points)
    """
    points = np.asarray(landmarks, dtype=float)[:, :2]
    if radius is None:
        radius = max(1, round(np.ptp(points[:, 1]) / 100)) if len(points) else 1
    _dots(image, points, radius, color)
    return image


def draw_gaze(
    image: np.ndarray,
    bbox: np.ndarray,
    pitch: np.ndarray | float,
    yaw: np.ndarray | float,
    *,
    landmarks: np.ndarray | None = None,
    draw_bbox: bool = True,
    corner_bbox: bool = True,
    draw_angles: bool = True,
) -> None:
    """Draw gaze direction with optional bounding box on an image.

    The arrow starts at the box centre, or at each eye when the face's landmarks are given.

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Face bounding box in xyxy format `[x1, y1, x2, y2]`.
        pitch: Vertical gaze angle in radians.
        yaw: Horizontal gaze angle in radians.
        landmarks: The face's 5-point landmarks; the first two are the eyes. Defaults to None.
        draw_bbox: Whether to draw the bounding box. Defaults to True.
        corner_bbox: Use corner-style bounding box. Defaults to True.
        draw_angles: Whether to display pitch/yaw values as text. Defaults to True.
    """

    x_min, y_min, x_max, y_max = map(int, bbox[:4])
    line_thickness = _face_weights(image, bbox)[0]
    if draw_bbox:
        _box(image, bbox, _BOX_COLOR, line_thickness, corner_bbox)

    # one arrow from the box centre a box width long, or a shorter one from each eye
    if landmarks is not None:
        starts, length = np.asarray(landmarks, dtype=float)[:2, :2], (x_max - x_min) * 0.7
    else:
        starts, length = np.array([[(x_min + x_max) / 2, (y_min + y_max) / 2]]), x_max - x_min
    step = np.array([-length * np.sin(yaw) * np.cos(pitch), -length * np.sin(pitch)], dtype=float).ravel()
    radius = round(line_thickness * 1.3) + 1
    for start in starts:
        _arrow(image, start, start + step, _POSE_COLOR, line_thickness)
        center = tuple(_subpx(start))
        cv2.circle(image, center, radius * 16, _POSE_COLOR, -1, cv2.LINE_AA, shift=4)

    if draw_angles:
        _label(image, bbox, f'P:{np.degrees(pitch):.0f}deg Y:{np.degrees(yaw):.0f}deg', _POSE_COLOR, line_thickness)


def draw_head_pose_cube(
    image: np.ndarray,
    bbox: list[int] | np.ndarray,
    pitch: float,
    yaw: float,
    roll: float,
    size: int | None = None,
) -> None:
    """Draw a 3D wireframe cube representing head orientation on an image.

    Projects a 3D cube onto the image plane based on yaw, pitch, and roll
    angles, centered on the face bounding box. The face of the cube the head
    looks through is drawn in cyan over a light fill, the rest in thin white.

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Bounding box as `[x_min, y_min, x_max, y_max]`.
        pitch: Pitch angle in degrees.
        yaw: Yaw angle in degrees.
        roll: Roll angle in degrees.
        size: Cube size in pixels. If None, uses the bounding box width.

    Example:
        >>> from uniface.draw import draw_head_pose_cube
        >>> draw_head_pose_cube(image, [100, 100, 250, 280], pitch=-5.0, yaw=10.0, roll=2.0)
    """
    x_min, y_min, x_max, y_max = map(int, bbox[:4])
    if size is None:
        size = x_max - x_min

    h = size * 0.5
    ex, ey, ez = _pose_axes(pitch, yaw, roll)
    center = np.array([(x_min + x_max) * 0.5, (y_min + y_max) * 0.5])

    square = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    back = np.array([center + h * (sx * ex + sy * ey - ez) for sx, sy in square])  # at the head
    front = np.array([center + h * (sx * ex + sy * ey + ez) for sx, sy in square])  # in the looking direction
    thick = _face_weights(image, bbox)[0]
    thin = max(1, thick // 2)
    sides = [_subpx(np.array([a, b])) for a, b in zip(back, front, strict=True)]

    def under(layer, origin):
        o = _subpx(origin)
        cv2.fillPoly(layer, [_subpx(front) - o], _POSE_COLOR, cv2.LINE_AA, shift=4)
        wire = [_subpx(back) - o, *(s - o for s in sides)]
        cv2.polylines(layer, wire, True, (0, 0, 0), thin + 2, cv2.LINE_AA, shift=4)
        cv2.polylines(layer, [_subpx(front) - o], True, (0, 0, 0), thick + 2, cv2.LINE_AA, shift=4)

    _blend_layer(image, np.vstack([back, front]), thick + 2, under, alpha=0.18)  # light enough to see the face
    cv2.polylines(image, [_subpx(back), *sides], True, (255, 255, 255), thin, cv2.LINE_AA, shift=4)
    cv2.polylines(image, [_subpx(front)], True, _POSE_COLOR, thick, cv2.LINE_AA, shift=4)


def draw_head_pose_axis(
    image: np.ndarray,
    bbox: list[int] | np.ndarray,
    pitch: float,
    yaw: float,
    roll: float,
    size_ratio: float = 0.5,
) -> None:
    """Draw 3D coordinate axes representing head orientation on an image.

    Draws X (red), Y (green), and Z (blue) axes from the center of the
    bounding box, rotated according to yaw, pitch, and roll.

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Bounding box as `[x_min, y_min, x_max, y_max]`.
        pitch: Pitch angle in degrees.
        yaw: Yaw angle in degrees.
        roll: Roll angle in degrees.
        size_ratio: Axis length as a fraction of bbox size. Defaults to 0.5.

    Example:
        >>> from uniface.draw import draw_head_pose_axis
        >>> draw_head_pose_axis(image, [100, 100, 250, 280], pitch=-5.0, yaw=10.0, roll=2.0)
    """
    x_min, y_min, x_max, y_max = map(int, bbox[:4])
    tdx = int(x_min + (x_max - x_min) * 0.5)
    tdy = int(y_min + (y_max - y_min) * 0.5)
    size = min(x_max - x_min, y_max - y_min) * size_ratio

    # X axis red, Y green, Z blue
    for axis, color in zip(_pose_axes(pitch, yaw, roll), ((0, 0, 255), (0, 255, 0), (255, 0, 0)), strict=True):
        cv2.line(image, (tdx, tdy), (int(size * axis[0] + tdx), int(size * axis[1] + tdy)), color, 2)


def draw_head_pose(
    image: np.ndarray,
    bbox: np.ndarray | list[int],
    pitch: float,
    yaw: float,
    roll: float,
    *,
    draw_type: str = 'cube',
    draw_bbox: bool = False,
    corner_bbox: bool = True,
    draw_angles: bool = True,
) -> None:
    """Draw head pose visualization with optional bounding box on an image.

    High-level convenience function that combines bounding box drawing with
    a 3D shape visualization of head orientation.

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Face bounding box in xyxy format `[x1, y1, x2, y2]`.
        pitch: Pitch angle in degrees (rotation around X-axis).
        yaw: Yaw angle in degrees (rotation around Y-axis).
        roll: Roll angle in degrees (rotation around Z-axis).
        draw_type: Visualization type, `'cube'` or `'axis'`.
            Defaults to `'cube'`.
        draw_bbox: Whether to draw the bounding box. Defaults to False.
        corner_bbox: Use corner-style bounding box. Defaults to True.
        draw_angles: Whether to display angle values as text. Defaults to True.

    Raises:
        ValueError: If `draw_type` is not `'cube'` or `'axis'`.

    Example:
        >>> from uniface.headpose import HeadPose
        >>> from uniface.draw import draw_head_pose
        >>> estimator = HeadPose()
        >>> result = estimator.estimate(face_crop)
        >>> draw_head_pose(image, bbox, result.pitch, result.yaw, result.roll)
    """
    if draw_type not in ('cube', 'axis'):
        raise ValueError(f"draw_type must be 'cube' or 'axis', got {draw_type!r}")

    line_thickness = _face_weights(image, bbox)[0]
    bbox = [int(v) for v in bbox[:4]]
    if draw_bbox:
        _box(image, bbox, _BOX_COLOR, line_thickness, corner_bbox)

    if draw_type == 'axis':
        draw_head_pose_axis(image, bbox, pitch, yaw, roll)
    else:
        draw_head_pose_cube(image, bbox, pitch, yaw, roll)

    if draw_angles:
        _label(image, bbox, f'P:{pitch:.0f} Y:{yaw:.0f} R:{roll:.0f}', _POSE_COLOR, line_thickness)


def draw_quality_score(
    image: np.ndarray,
    bbox: list[int] | np.ndarray,
    score: float,
    *,
    draw_bbox: bool = True,
    corner_bbox: bool = True,
    low_threshold: float = 0.3,
    high_threshold: float = 0.6,
) -> None:
    """Draw a face image quality score with a color-coded label.

    Color encoding (BGR):
    - Red    if score < low_threshold
    - Orange if low_threshold <= score < high_threshold
    - Green  if score >= high_threshold

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        bbox: Face bounding box in xyxy format `[x1, y1, x2, y2]`.
        score: Quality score in [0, 1]. Higher = better quality.
        draw_bbox: Whether to draw the bounding box. Defaults to True.
        corner_bbox: Use corner-style bounding box. Defaults to True.
        low_threshold: Below this, the label is drawn in red. Defaults to 0.3.
        high_threshold: At/above this, the label is drawn in green. Defaults to 0.6.

    Example:
        >>> from uniface.draw import draw_quality_score
        >>> draw_quality_score(image, face.bbox, result.score)
    """
    if score < low_threshold:
        color = (0, 0, 255)  # red
    elif score < high_threshold:
        color = (0, 165, 255)  # orange
    else:
        color = (0, 255, 0)  # green

    line_thickness = _face_weights(image, bbox)[0]
    if draw_bbox:
        _box(image, bbox, color, line_thickness, corner_bbox)
    _label(image, bbox, f'Q:{score:.2f}', color, line_thickness, text_color=(255, 255, 255))


def draw_tracks(
    *,
    image: np.ndarray,
    faces: list[Face],
    draw_landmarks: bool = True,
    draw_id: bool = True,
    corner_bbox: bool = True,
) -> None:
    """Draw tracked faces with color-coded track IDs on an image.

    Each track ID is assigned a deterministic color for consistent visualization
    across frames. Faces without a `track_id` are drawn in gray.

    Modifies the image in-place.

    Args:
        image: Input image to draw on (modified in-place).
        faces: List of Face objects (with `track_id` assigned by BYTETracker).
        draw_landmarks: Whether to draw facial landmarks. Defaults to True.
        draw_id: Whether to draw track ID labels. Defaults to True.
        corner_bbox: Use corner-style bounding boxes. Defaults to True.

    Example:
        >>> from uniface import BYTETracker, RetinaFace
        >>> from uniface.draw import draw_tracks
        >>> detector = RetinaFace()
        >>> tracker = BYTETracker()
        >>> draw_tracks(image=frame, faces=faces)
    """
    untracked_color = (128, 128, 128)

    for face in faces:
        bbox = np.array(face.bbox, dtype=np.int32)
        line_thickness, dot_radius = _face_weights(image, bbox)
        track_id = face.track_id
        color = _get_color(track_id) if track_id is not None else untracked_color

        _box(image, bbox, color, line_thickness, corner_bbox)
        if draw_id and track_id is not None:
            _label(image, bbox, f'ID:{track_id}', color, line_thickness, text_color=(255, 255, 255))
        if draw_landmarks and face.landmarks is not None:
            _dots(image, face.landmarks, dot_radius, color)


def vis_parsing_maps(
    image: np.ndarray,
    segmentation_mask: np.ndarray,
    *,
    save_image: bool = False,
    save_path: str = 'result.png',
) -> np.ndarray:
    """Visualize face parsing segmentation mask by overlaying colored regions.

    Args:
        image: Input face image in BGR format with shape `(H, W, 3)`.
        segmentation_mask: Segmentation mask with shape `(H, W)` where each
            pixel value represents a facial component class (0-18).
        save_image: Whether to save the visualization to disk. Defaults to False.
        save_path: Path to save the visualization if *save_image* is True.

    Returns:
        Blended image with segmentation overlay in BGR format.

    Raises:
        ValueError: If `image` is empty, not 3-channel BGR, or not `uint8`.

    Example:
        >>> import cv2
        >>> from uniface.parsing import BiSeNet
        >>> from uniface.draw import vis_parsing_maps
        >>> parser = BiSeNet()
        >>> face_image = cv2.imread('face.jpg')
        >>> mask = parser.parse(face_image)
        >>> result = vis_parsing_maps(face_image, mask)
        >>> cv2.imwrite('parsed_face.jpg', result)
    """
    validate_image(image)
    segmentation_mask = np.asarray(segmentation_mask, dtype=np.uint8)

    # Map class IDs to BGR colors through a 256-entry LUT; IDs beyond the color table stay black.
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    lut[: len(FACE_PARSING_COLORS), 0] = FACE_PARSING_COLORS
    segmentation_mask_color = cv2.LUT(cv2.cvtColor(segmentation_mask, cv2.COLOR_GRAY2BGR), lut)

    # Blend image and color mask directly (both in BGR format)
    blended_image = cv2.addWeighted(image, 0.6, segmentation_mask_color, 0.4, 0)

    if save_image:
        if save_path.lower().endswith(('.jpg', '.jpeg')):
            cv2.imwrite(save_path, blended_image, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
        else:
            cv2.imwrite(save_path, blended_image)

    return blended_image
