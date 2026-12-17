# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Age and gender prediction on detected faces.

Usage:
    python tools/attribute.py --source path/to/image.jpg
    python tools/attribute.py --source path/to/video.mp4
    python tools/attribute.py --source 0  # webcam
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from _common import get_source_type, process_video, run_camera
from _draw import Card, draw_attribute_cards
import cv2

from uniface.attribute import AgeGender
from uniface.detection import SCRFD, RetinaFace


def age_gender_card(sex: str, age: int) -> Card:
    """Card content for an age/gender prediction."""
    return Card('Age & Gender', sex, subtitle=f'Age {age}')


def process_image(
    detector,
    age_gender,
    image_path: str,
    save_dir: str = 'outputs',
    threshold: float = 0.6,
):
    """Process a single image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Failed to load image from '{image_path}'")
        return

    faces = detector.detect(image)
    print(f'Detected {len(faces)} face(s)')

    if not faces:
        return

    cards = []

    for i, face in enumerate(faces):
        result = age_gender.predict(image, face)
        print(f'  Face {i + 1}: {result.sex}, {result.age} years old')
        if face.confidence >= threshold:  # same cut-off as the old box drawing
            cards.append((face.bbox, age_gender_card(result.sex, result.age)))
    draw_attribute_cards(image, cards)

    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, f'{Path(image_path).stem}_age_gender.jpg')
    cv2.imwrite(output_path, image)
    print(f'Output saved: {output_path}')


def process_frame(frame, detector, age_gender, threshold: float = 0.6):
    """Process a single video or webcam frame."""
    faces = detector.detect(frame)

    cards = []

    for face in faces:
        result = age_gender.predict(frame, face)
        if face.confidence >= threshold:  # same cut-off as the old box drawing
            cards.append((face.bbox, age_gender_card(result.sex, result.age)))
    draw_attribute_cards(frame, cards)

    cv2.putText(frame, f'Faces: {len(faces)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description='Run age and gender detection')
    parser.add_argument('--source', type=str, required=True, help='Image/video path or camera ID (0, 1, ...)')
    parser.add_argument('--detector', type=str, default='retinaface', choices=['retinaface', 'scrfd'])
    parser.add_argument('--threshold', type=float, default=0.6, help='Visualization threshold')
    parser.add_argument('--save-dir', type=str, default='outputs', help='Output directory')
    args = parser.parse_args()

    detector = RetinaFace() if args.detector == 'retinaface' else SCRFD()
    age_gender = AgeGender()

    source_type = get_source_type(args.source)

    if source_type == 'camera':
        run_camera(int(args.source), 'Age & Gender Detection', process_frame, detector, age_gender, args.threshold)
    elif source_type == 'image':
        if not os.path.exists(args.source):
            print(f'Error: Image not found: {args.source}')
            return
        process_image(detector, age_gender, args.source, args.save_dir, args.threshold)
    elif source_type == 'video':
        if not os.path.exists(args.source):
            print(f'Error: Video not found: {args.source}')
            return
        process_video(args.source, args.save_dir, 'age_gender', process_frame, detector, age_gender, args.threshold)
    else:
        print(f"Error: Unknown source type for '{args.source}'")
        print('Supported formats: images (.jpg, .png, ...), videos (.mp4, .avi, ...), or camera ID (0, 1, ...)')


if __name__ == '__main__':
    main()
