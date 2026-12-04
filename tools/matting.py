# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Portrait matting and background replacement on images, videos, and webcams.

Usage:
    python tools/matting.py --source path/to/image.jpg
    python tools/matting.py --source path/to/image.jpg --bg transparent
    python tools/matting.py --source path/to/image.jpg --bg-image path/to/bg.jpg
    python tools/matting.py --source path/to/video.mp4 --model ppmatting_v2 --bg blur
    python tools/matting.py --source 0 --model modnet_webcam
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path

from _common import get_source_type
import cv2
import numpy as np

from uniface.constants import MODNetWeights, PPMattingWeights
from uniface.matting import BaseMatting, MODNet, PPMatting

MODELS: dict[str, Callable[[], BaseMatting]] = {
    'modnet': lambda: MODNet(model_name=MODNetWeights.PHOTOGRAPHIC),
    'modnet_webcam': lambda: MODNet(model_name=MODNetWeights.WEBCAM),
    'ppmatting_v2': lambda: PPMatting(model_name=PPMattingWeights.V2),
    'ppmatting_v1': lambda: PPMatting(model_name=PPMattingWeights.V1),
}

SOLID_BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    'green': (0, 177, 64),
    'white': (255, 255, 255),
    'black': (0, 0, 0),
}


def composite_frame(
    frame: np.ndarray,
    matte: np.ndarray,
    bg_mode: str = 'green',
    bg_image: np.ndarray | None = None,
) -> np.ndarray:
    """Composite a BGR frame with its [0, 1] alpha matte."""
    h, w = frame.shape[:2]
    alpha = matte[..., np.newaxis]

    if bg_image is not None:
        bg = cv2.resize(bg_image, (w, h)) if bg_image.shape[:2] != (h, w) else bg_image
    elif bg_mode == 'blur':
        bg = cv2.GaussianBlur(frame, (0, 0), sigmaX=15)
    elif bg_mode == 'alpha':
        gray = np.clip(matte * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif bg_mode == 'transparent':
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = np.clip(matte * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return rgba
    else:
        bg = np.full_like(frame, SOLID_BACKGROUNDS[bg_mode], dtype=np.uint8)

    blended = frame.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)


def process_image(
    matting: BaseMatting,
    image_path: str,
    save_dir: str = 'outputs',
    bg_mode: str = 'green',
    bg_image: np.ndarray | None = None,
) -> None:
    """Process a single image and save both the composite and raw alpha matte."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Failed to load image from '{image_path}'")
        return

    matte = matting.predict(image)
    print(f'Matte range: [{matte.min():.3f}, {matte.max():.3f}]')

    result = composite_frame(image, matte, bg_mode=bg_mode, bg_image=bg_image)

    os.makedirs(save_dir, exist_ok=True)
    stem = Path(image_path).stem
    ext = '.png' if bg_mode == 'transparent' and bg_image is None else '.jpg'
    output_path = os.path.join(save_dir, f'{stem}_matting{ext}')
    cv2.imwrite(output_path, result)
    print(f'Output saved: {output_path}')

    matte_path = os.path.join(save_dir, f'{stem}_matte.png')
    matte_uint8 = np.clip(matte * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(matte_path, matte_uint8)
    print(f'Matte saved: {matte_path}')


def process_video(
    matting: BaseMatting,
    video_path: str,
    save_dir: str = 'outputs',
    bg_mode: str = 'green',
    bg_image: np.ndarray | None = None,
) -> None:
    """Process a video file frame by frame."""
    if bg_mode == 'transparent' and bg_image is None:
        bg_mode = 'green'

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, f'{Path(video_path).stem}_matting.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f'Processing video: {video_path} ({total_frames} frames)')
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        matte = matting.predict(frame)
        result = composite_frame(frame, matte, bg_mode=bg_mode, bg_image=bg_image)
        out.write(result)

        if frame_count % 100 == 0:
            print(f'  Processed {frame_count}/{total_frames} frames...')

    cap.release()
    out.release()
    print(f'Done! Output saved: {output_path}')


def run_camera(
    matting: BaseMatting,
    camera_id: int = 0,
    bg_mode: str = 'green',
    bg_image: np.ndarray | None = None,
) -> None:
    """Run real-time portrait matting on a webcam feed."""
    if bg_mode == 'transparent' and bg_image is None:
        bg_mode = 'green'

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
        matte = matting.predict(frame)
        result = composite_frame(frame, matte, bg_mode=bg_mode, bg_image=bg_image)
        cv2.imshow('Portrait Matting', result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description='Run portrait matting and background replacement')
    parser.add_argument('--source', type=str, required=True, help='Image/video path or camera ID (0, 1, ...)')
    parser.add_argument(
        '--model',
        type=str,
        default='modnet',
        choices=list(MODELS),
        help='Matting model variant (default: modnet)',
    )
    parser.add_argument(
        '--bg',
        type=str,
        default='green',
        choices=['green', 'white', 'black', 'blur', 'alpha', 'transparent'],
        help="Background mode when --bg-image is not set ('transparent' saves 4-channel PNG on images)",
    )
    parser.add_argument('--bg-image', type=str, default=None, help='Optional custom background image path')
    parser.add_argument('--save-dir', type=str, default='outputs', help='Output directory')
    args = parser.parse_args()

    bg_image = None
    if args.bg_image is not None:
        bg_image = cv2.imread(args.bg_image)
        if bg_image is None:
            print(f"Error: Failed to load background image from '{args.bg_image}'")
            return

    matting = MODELS[args.model]()
    source_type = get_source_type(args.source)

    if source_type == 'camera':
        run_camera(matting, int(args.source), bg_mode=args.bg, bg_image=bg_image)
    elif source_type == 'image':
        if not os.path.exists(args.source):
            print(f'Error: Image not found: {args.source}')
            return
        process_image(matting, args.source, args.save_dir, bg_mode=args.bg, bg_image=bg_image)
    elif source_type == 'video':
        if not os.path.exists(args.source):
            print(f'Error: Video not found: {args.source}')
            return
        process_video(matting, args.source, args.save_dir, bg_mode=args.bg, bg_image=bg_image)
    else:
        print(f"Error: Unknown source type for '{args.source}'")
        print('Supported formats: images (.jpg, .png, ...), videos (.mp4, .avi, ...), or camera ID (0, 1, ...)')


if __name__ == '__main__':
    main()
