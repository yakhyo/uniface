# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}


def get_source_type(source: str) -> str:
    """Determine if source is image, video, or camera.

    Args:
        source: File path or camera ID string (e.g. ``"0"``).

    Returns:
        One of ``"image"``, ``"video"``, ``"camera"``, or ``"unknown"``.
    """
    if source.isdigit():
        return 'camera'
    suffix = Path(source).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return 'image'
    if suffix in VIDEO_EXTENSIONS:
        return 'video'
    return 'unknown'


def process_video(video_path: str, save_dir: str, suffix: str, process_frame: Callable, *args) -> None:
    """Run ``process_frame`` on every frame of a video and save the result.

    Args:
        video_path: Path to the input video.
        save_dir: Output directory.
        suffix: Added to the input file name: the output is ``<name>_<suffix>.mp4``.
        process_frame: Called as ``process_frame(frame, *args)``. Returns the frame to write.
        *args: Extra arguments for ``process_frame`` (models, thresholds).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, f'{Path(video_path).stem}_{suffix}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f'Processing video: {video_path} ({total_frames} frames)')
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        out.write(process_frame(frame, *args))

        if frame_count % 100 == 0:
            print(f'  Processed {frame_count}/{total_frames} frames...')

    cap.release()
    out.release()
    print(f'Done! Output saved: {output_path}')


def run_camera(camera_id: int, window: str, process_frame: Callable, *args) -> None:
    """Run ``process_frame`` on mirrored webcam frames and show them until ``q`` is pressed.

    Args:
        camera_id: Camera index.
        window: Title of the preview window.
        process_frame: Called as ``process_frame(frame, *args)``. Returns the frame to show.
        *args: Extra arguments for ``process_frame`` (models, thresholds).
    """
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f'Cannot open camera {camera_id}')
        return

    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cv2.imshow(window, process_frame(frame, *args))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
