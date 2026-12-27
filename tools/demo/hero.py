# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""README hero: a 3x3 grid of UniFace overlay videos playing at once, each with a feature label.

Input is the folder of overlay-only clips that ``tools/teaser.py`` writes (``*_original_output.mp4``).
Needs ``ffmpeg`` 6.1+ built with libx264 and libsvtav1.

Usage:
    python tools/demo/hero.py --src teaser_final_new/original_output --out assets/demo
    python tools/demo/hero.py --src teaser_final_new/original_output --out assets/demo --only avif
    python tools/demo/hero.py --src teaser_final_new/original_output --out assets/demo --name uniface_hero_alt
    python tools/demo/hero.py --src teaser_final_new/original_output --out docs/public/assets/demo --only clips

Outputs:
    <name>.avif               2060x1220, 25 fps animated AVIF for the README; AV1 keeps only what changes between frames
    <name>.mp4                1920x1080, 25 fps H.264 for social posts, the docs site and GitHub video attachments
    <clip>.mp4 (--only clips) 1280x720, 25 fps H.264, one tile alone from its full-size clip, for a docs module page

The README image sits on a baked light canvas (margin and gutters in the canvas color). The MP4 keeps
6px dark gutters and no margin: the docs site paints over those gutters by position.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

DURATION = 8.0
BACKGROUND = '0x0d1117'  # GitHub dark canvas: the MP4 gutters and the label tags
CANVAS = '0xf4f6f7'  # README canvas, light

# (clip stem, label, crop as w:h:x:y in source pixels or None for a full 16:9 frame, docs clip name)
TILES = [
    ('face_detection_original', 'Detection', None, 'detection'),
    ('facial_landmarks_original', 'Landmarks', None, 'landmarks'),
    ('face_mesh_original', 'Face Mesh', '1080:608:0:150', 'face-mesh'),
    ('face_tracking_original', 'Tracking', None, 'tracking'),
    ('face_recognition_original', 'Recognition', None, 'recognition'),
    ('face_attributes_original', 'Attributes', None, 'attributes'),
    ('head_pose_original', 'Head Pose', None, 'headpose'),
    ('face_parsing_original', 'Face Parsing', None, 'parsing'),
    ('face_anonymization_original', 'Anonymization', None, 'privacy'),
]
# docs module clips that are not in the grid; gaze is a portrait clip, so it takes a 16:9 band around the face
CLIP_ONLY = [
    ('gaze_estimation_original', 'Gaze', '1080:608:0:420', 'gaze'),
    ('portrait_matting_original', 'Portrait Matting', None, 'matting'),
]

FONT_CANDIDATES = [
    '/usr/share/fonts/opentype/inter/Inter-Medium.otf',
    '/Library/Fonts/Inter-Medium.otf',
    '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf',
    '/Library/Fonts/Inter-SemiBold.otf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
]


def _duration(path: Path) -> float:
    out = subprocess.check_output(  # nosec B603 B607
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(path)]
    )
    return float(json.loads(out)['format']['duration'])


def _font(explicit: str | None) -> str:
    for candidate in [explicit, *FONT_CANDIDATES]:
        if candidate and Path(candidate).exists():
            return candidate
    sys.exit('No usable font found; pass --font /path/to/font.ttf')


def render_label(text: str, font_path: str, size: int, out: Path) -> tuple[int, int]:
    """Draw one label as a rounded, semi-transparent tag and save it as an RGBA PNG.

    Args:
        text: Label text.
        font_path: Font file.
        size: Font size in pixels.
        out: PNG path to write.

    Returns:
        The tag's width and height in pixels.
    """
    font = ImageFont.truetype(font_path, size)
    left, top, _, bottom = font.getbbox('H')
    cap = bottom - top  # cap height keeps every tag the same height, with or without descenders
    pad_x, pad_y = round(size * 0.6), round(size * 0.42)
    width = round(font.getlength(text)) + 2 * pad_x
    height = cap + 2 * pad_y
    tag = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tag)
    bg = tuple(int(BACKGROUND[i : i + 2], 16) for i in (2, 4, 6))
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=round(size * 0.42), fill=(*bg, 175))
    draw.text((pad_x - left, pad_y + cap), text, font=font, fill=(255, 255, 255, 240), anchor='ls')
    tag.save(out)
    return width, height


def build(
    src: Path,
    out: Path,
    font: str,
    tile_w: int,
    tile_h: int,
    gap: int,
    fps: int,
    codec: list[str],
    background: str = BACKGROUND,
    margin_px: int = 0,
    tiles: list[tuple[str, str, str | None, str]] = TILES,
    label_frac: float = 0.048,
) -> None:
    """Render one grid video.

    Args:
        src: Folder with ``<stem>_output.mp4`` overlay clips.
        out: Output file path; the extension picks the container.
        font: Font file for the labels.
        tile_w: Width of one tile in pixels.
        tile_h: Height of one tile in pixels.
        gap: Gutter between tiles in pixels.
        fps: Output frame rate.
        codec: Encoder arguments passed to ffmpeg.
        background: Color of the gutters and the margin.
        margin_px: Canvas margin around the grid in pixels.
        tiles: Tiles in grid order; a single tile renders alone, without the grid.
        label_frac: Label font size as a fraction of the tile height.
    """
    font_size = max(11, round(tile_h * label_frac))
    margin = round(font_size * 0.75)
    inputs: list[str] = []
    chains: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (stem, _, crop, _) in enumerate(tiles):
            path = src / f'{stem}_output.mp4'
            if not path.exists():
                sys.exit(f'Missing clip: {path}')
            start = max(0.0, (_duration(path) - DURATION) / 2)
            inputs += ['-ss', f'{start:.2f}', '-t', f'{DURATION}', '-i', str(path)]
            crop_filter = f'crop={crop},' if crop else ''
            chains.append(
                f'[{i}:v]{crop_filter}fps={fps},scale={tile_w}:{tile_h}:flags=lanczos,setsar=1,'
                f'trim=duration={DURATION},setpts=PTS-STARTPTS[v{i}]'
            )
        for i, (_, label, _, _) in enumerate(tiles):
            png = Path(tmp) / f'label_{i}.png'
            _, tag_h = render_label(label, font, font_size, png)
            inputs += ['-i', str(png)]
            chains.append(f'[v{i}][{len(tiles) + i}:v]overlay=x={margin}:y={tile_h - tag_h - margin}[t{i}]')
        graph = ';'.join(chains) + ';' + ''.join(f'[t{i}]' for i in range(len(tiles)))
        if len(tiles) > 1:
            layout = '|'.join(f'{(i % 3) * (tile_w + gap)}_{(i // 3) * (tile_h + gap)}' for i in range(len(tiles)))
            graph += f'xstack=inputs={len(tiles)}:layout={layout}:fill={background},'
        if margin_px:
            graph += f'pad=iw+{2 * margin_px}:ih+{2 * margin_px}:{margin_px}:{margin_px}:color={background},'
        graph += 'format=yuv420p[v]'
        cmd = ['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex', graph, '-map', '[v]', '-an', *codec, str(out)]
        subprocess.run(cmd, check=True)  # nosec B603
    print(f'{out}  {out.stat().st_size / 1e6:.1f} MB')


def main() -> None:
    parser = argparse.ArgumentParser(description='Render the README hero grid from teaser overlay clips.')
    parser.add_argument('--src', type=Path, required=True, help='Folder of *_original_output.mp4 clips from teaser.py')
    parser.add_argument('--out', type=Path, default=Path('assets/demo'))
    parser.add_argument('--only', choices=['avif', 'mp4', 'clips'])
    parser.add_argument('--font', help='Font file for the labels (Inter Medium by default when installed)')
    parser.add_argument('--name', default='uniface_hero', help='Output file name without extension')
    args = parser.parse_args()

    if shutil.which('ffmpeg') is None:
        sys.exit('ffmpeg is required')
    font = _font(args.font)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.only == 'clips':
        for tile in TILES + CLIP_ONLY:
            if tile[3] == 'headpose':
                continue  # the docs clip also has a 3D head, rendered in Blender
            h264 = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-movflags', '+faststart']
            # shown 575-690 px wide on a docs page: 24 px labels read at 11-13 px, the size of the figure captions
            build(args.src, args.out / f'{tile[3]}.mp4', font, 1280, 720, 0, 25, h264, tiles=[tile], label_frac=1 / 30)
        return

    if args.only in (None, 'avif'):
        build(
            args.src,
            args.out / f'{args.name}.avif',
            font,
            636,
            356,
            16,
            25,
            ['-c:v', 'libsvtav1', '-preset', '8', '-crf', '32', '-g', '250', '-loop', '0'],
            CANVAS,
            60,
        )
    if args.only in (None, 'mp4'):
        build(
            args.src,
            args.out / f'{args.name}.mp4',
            font,
            636,
            356,
            6,
            25,
            ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-movflags', '+faststart'],
        )


if __name__ == '__main__':
    main()
