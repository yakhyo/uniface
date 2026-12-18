"""Annotation renderer for UniFace demo images.

Draws with PIL rather than OpenCV so text is a real anti-aliased typeface instead
of a Hershey stroke font, and so brackets and chips can be alpha-blended. Every
stroke is laid over a soft dark shadow, which is what lets a single accent colour
stay legible on both a bright wall and a night crowd.
"""

from __future__ import annotations

import contextlib
import glob
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ACCENT = (34, 211, 238)
MATCH = (16, 205, 140)
REJECT = (251, 89, 110)
AMBER = (251, 176, 36)
VIOLET = (167, 139, 250)
BOX = (255, 197, 61)  # amber #FFC53D, the library's default face box color (uniface.draw)
DISPLAY = 720  # CSS px a figure is shown at in the docs and README; line weights are set for this

# Figure layout, after the SCRFD README demo: photos as rounded cards with a soft shadow on a light grey
# canvas, a dark caption under each card, results as tinted pills. No title bars or footers: the page
# heading around a figure already says what it shows.
CANVAS = (244, 246, 247)
TEXT, MUTED = (24, 28, 36), (104, 112, 124)
FIG_W = 1600  # every figure is this wide, so type and margins match across the set at any display width
M, G = 56, 32  # figure margin, gap between cards
PT_LABEL, PT_SUB = 28, 24  # caption, secondary rows: about 12.5 and 11 px at the 720 px display width
CAPTION_GAP = 22  # card bottom to caption top
CAPTION_H = CAPTION_GAP + PT_LABEL + 14  # a caption row, with room for a pill
STATS_BAR = 56  # height of a bar of stat cells
STATS_H = CAPTION_GAP + STATS_BAR + 8
INK = (11, 15, 25)
PAPER = (248, 250, 252)

_FONT_CANDIDATES = (
    '/System/Library/Fonts/SFNSRounded.ttf',
    '/System/Library/Fonts/HelveticaNeue.ttc',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
)
_FONT_CACHE: dict[tuple[int, str], ImageFont.FreeTypeFont] = {}


def _font_path() -> str:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path

    import matplotlib

    hits = glob.glob(os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data/fonts/ttf/DejaVuSans-Bold.ttf'))
    if not hits:
        raise RuntimeError('no usable TrueType font found')
    return hits[0]


def font(size: int, weight: str = 'Regular') -> ImageFont.FreeTypeFont:
    """The figure font; `weight` ('Regular', 'Medium', 'Semibold') applies where the font has weights."""
    key = (max(9, int(size)), weight)
    if key not in _FONT_CACHE:
        f = ImageFont.truetype(_font_path(), key[0])
        with contextlib.suppress(OSError):  # not a variable font: it has one weight only
            f.set_variation_by_name(weight)
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def tint(color) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """A pale fill and a dark text shade of `color`, for a pill that reads on the light canvas."""
    c = np.asarray(color, dtype=float)
    return tuple(int(v) for v in c + (255 - c) * 0.84), tuple(int(v) for v in c * 0.55)


def paste_card(base: Image.Image, img, xy, radius: int = 18, blur: int = 14, shadow: float = 0.13) -> None:
    """Paste `img` onto `base` at `xy` with anti-aliased rounded corners over a soft drop shadow."""
    img = img if isinstance(img, Image.Image) else to_pil(img)
    w, h = img.size
    big = Image.new('L', (w * 4, h * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * 4 - 1, h * 4 - 1], radius * 4, fill=255)
    mask = big.resize((w, h), Image.LANCZOS)
    m = 3 * blur
    sh = Image.new('L', (w + 2 * m, h + 2 * m), 0)
    sh.paste(mask.point(lambda v: round(v * shadow)), (m, m))
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    x, y = (int(v) for v in xy)
    base.paste(Image.new('RGB', sh.size, (16, 24, 40)), (x - m, y - m + blur // 2), sh)
    base.paste(img.convert('RGB'), (x, y), mask)


def pill(draw: ImageDraw.ImageDraw, text: str, xy, color, size: int = PT_LABEL - 4, anchor: str = 'right'):
    """A rounded pill tinted by `color`; `xy` is its top-right or top-left corner, or its centre for 'center'."""
    fill, ink = tint(color)
    f = font(size, 'Medium')
    left, top, right, bottom = draw.textbbox((0, 0), text, font=f)
    px, py = size * 0.62, size * 0.34
    w, h = right - left + 2 * px, bottom - top + 2 * py
    x, y = xy
    x = {'right': x - w, 'center': x - w / 2, 'left': x}[anchor]
    y = y - h / 2 if anchor == 'center' else y
    draw.rounded_rectangle([x, y, x + w, y + h], h / 2, fill=fill)
    draw.text((x + px - left, y + py - top), text, font=f, fill=ink)
    return w, h


def caption(c: Canvas, x: float, y: float, w: float, label, extra=None) -> None:
    """Caption row under a card spanning x..x+w: the label, and on the right a pill `(text, colour)` or muted text.

    A list label, `[(name, value), ...]`, is drawn instead as one rounded bar split into equal cells, each a muted
    name and its value on one line, so cards that report the same measures line them up.
    """
    if isinstance(label, list):
        h, cw = STATS_BAR, w / len(label)
        c.draw.rounded_rectangle([x, y, x + w, y + h], h / 2, fill=(255, 255, 255), outline=(226, 230, 235), width=2)
        fn, fv = font(PT_SUB - 2), font(PT_SUB + 2, 'Semibold')
        for i, (name, value) in enumerate(label):
            if i:
                c.draw.line([(x + i * cw, y + 12), (x + i * cw, y + h - 12)], fill=(226, 230, 235), width=2)
            nw, vw = c.draw.textlength(name, font=fn), c.draw.textlength(value, font=fv)
            left = x + i * cw + (cw - nw - 10 - vw) / 2
            c.draw.text((left, y + h / 2), name, font=fn, fill=MUTED, anchor='lm')
            c.draw.text((left + nw + 10, y + h / 2), value, font=fv, fill=TEXT, anchor='lm')
        return
    c.draw.text((x + 2, y), label, font=font(PT_LABEL, 'Medium'), fill=TEXT)
    if isinstance(extra, tuple):
        pill(c.draw, extra[0], (x + w, y - 4), extra[1])
    elif extra:
        c.draw.text((x + w - 2, y), extra, font=font(PT_LABEL), fill=MUTED, anchor='ra')


def to_pil(image: np.ndarray) -> Image.Image:
    """BGR uint8 array (OpenCV convention) -> RGB PIL image."""
    return Image.fromarray(image[:, :, ::-1].copy())


def to_bgr(image: Image.Image) -> np.ndarray:
    return np.array(image.convert('RGB'))[:, :, ::-1].copy()


def _rounded_corner(a, corner, b, r, steps=12):
    """Polyline a -> corner -> b with the corner replaced by a quarter circle of radius r."""
    (ax, ay), (cx, cy), (bx, by) = a, corner, b
    ua = ((ax - cx) / math.hypot(ax - cx, ay - cy), (ay - cy) / math.hypot(ax - cx, ay - cy))
    ub = ((bx - cx) / math.hypot(bx - cx, by - cy), (by - cy) / math.hypot(bx - cx, by - cy))
    ox, oy = cx + (ua[0] + ub[0]) * r, cy + (ua[1] + ub[1]) * r  # arc center
    arc = [
        (ox - (ub[0] * math.cos(t) + ua[0] * math.sin(t)) * r, oy - (ub[1] * math.cos(t) + ua[1] * math.sin(t)) * r)
        for t in (i / steps * math.pi / 2 for i in range(steps + 1))
    ]
    return (a, *arc, b)


class Canvas:
    """A PIL drawing surface with an alpha overlay for translucent fills."""

    def __init__(self, image: Image.Image | np.ndarray, px: float | None = None):
        """`px` is image pixels per on-screen pixel; give it when the image is shrunk into a larger figure."""
        self.base = to_pil(image) if isinstance(image, np.ndarray) else image.convert('RGB')
        self.overlay = Image.new('RGBA', self.base.size, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.overlay)
        self.px = px or max(self.base.size) / DISPLAY

    def stroke(self, face: float) -> float:
        """Line width for a face `face` image pixels across.

        Grows with the square root of the face's size on screen, held to 1.2-2.4 screen pixels: a close-up
        does not get a heavy line and a face in a crowd does not get a hairline.
        """
        return self.px * float(np.clip(0.25 * np.sqrt(face / self.px), 1.2, 2.4))

    def dot(self, face: float) -> float:
        """Keypoint radius for a face `face` image pixels across.

        Dots sit inside the face, so they follow its size (4% of it) rather than the square root, held to
        0.8-3 screen pixels so they stay visible on a small face and small on a close-up.
        """
        return self.px * float(np.clip(0.04 * face / self.px, 0.8, 3.0))

    @property
    def size(self) -> tuple[int, int]:
        return self.base.size

    def scale(self, factor: float = 1.0) -> float:
        """A resolution-independent unit: 1.0 at 1600px on the long edge."""
        return max(self.base.size) / 1600 * factor

    def result(self) -> Image.Image:
        out = self.base.convert('RGBA')
        out.alpha_composite(self.overlay)
        return out.convert('RGB')

    def save(self, path: str, quality: int = 85) -> str:
        img = self.result()
        if path.lower().endswith(('.jpg', '.jpeg')):
            img.save(path, quality=quality, subsampling=0)
        else:
            img.save(path)
        return path

    def _line(self, pts, color, width, alpha=255):
        self.draw.line(tuple(pts), fill=(*color, alpha), width=max(1, int(width)), joint='curve')

    def corner_box(self, bbox, color=BOX, width=None, proportion=0.24, edge_alpha=42, roundness=0.35):
        """Corner-bracket box: 4 rounded brackets, each over a dark shadow stroke.

        The faint full outline stays at low alpha so the box still reads as a
        rectangle without competing with the face inside it. `roundness` is the
        corner radius as a fraction of the bracket length, as in uniface.draw.
        """
        x1, y1, x2, y2 = (float(v) for v in bbox)
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            return

        width = width or self.stroke(min(w, h))
        length = max(4.0, proportion * min(w, h))

        r = roundness * length
        self.draw.rounded_rectangle(
            [x1, y1, x2, y2], radius=r, outline=(*color, edge_alpha), width=max(1, int(width * 0.4))
        )

        arms = tuple(
            _rounded_corner(*arm, r)
            for arm in (
                ((x1, y1 + length), (x1, y1), (x1 + length, y1)),
                ((x2 - length, y1), (x2, y1), (x2, y1 + length)),
                ((x1, y2 - length), (x1, y2), (x1 + length, y2)),
                ((x2 - length, y2), (x2, y2), (x2, y2 - length)),
            )
        )
        for arm in arms:
            self._line(arm, (0, 0, 0), width * 1.9, alpha=70)
        for arm in arms:
            self._line(arm, color, width, alpha=255)

    def chip(self, text, xy, color=ACCENT, text_color=INK, size=None, anchor='bottom-left', radius=None):
        """Rounded label chip. Clamped so it never leaves the frame."""
        size = int(size or 13 * self.scale())
        f = font(size)
        pad_x, pad_y = size * 0.5, size * 0.3
        left, top, right, bottom = self.draw.textbbox((0, 0), text, font=f)
        tw, th = right - left, bottom - top
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        x, y = xy

        if anchor == 'bottom-left':
            box = [x, y - bh, x + bw, y]
        elif anchor == 'top-left':
            box = [x, y, x + bw, y + bh]
        else:
            raise ValueError(anchor)

        W, H = self.base.size
        dx = min(0, W - 2 - box[2]) - min(0, box[0] - 2)
        dy = min(0, H - 2 - box[3]) - min(0, box[1] - 2)
        box = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]

        rad = radius if radius is not None else bh * 0.28
        self.draw.rounded_rectangle([box[0] + 1, box[1] + 2, box[2] + 1, box[3] + 2], rad, fill=(0, 0, 0, 60))
        self.draw.rounded_rectangle(box, rad, fill=(*color, 255))
        self.draw.text((box[0] + pad_x - left, box[1] + pad_y - top), text, font=f, fill=(*text_color, 255))
        return box

    def points(self, pts, color=ACCENT, radius=None, ring=True):
        """Landmark dots in one accent colour, each with a dark ring for contrast."""
        radius = radius or max(1.5, 2.2 * self.scale())
        for x, y in np.asarray(pts, dtype=float)[:, :2]:
            if ring:
                self.draw.ellipse(
                    [x - radius * 1.45, y - radius * 1.45, x + radius * 1.45, y + radius * 1.45],
                    fill=(0, 0, 0, 90),
                )
            self.draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(*color, 255))

    def arrow(self, start, end, color=ACCENT, width=None, both=False, alpha=255):
        """A line with a filled head at `end`, and at `start` too when `both`, over a soft dark shadow."""
        width = width or self.px * 2
        head = width * 3.4
        (x1, y1), (x2, y2) = start, end
        ang = np.arctan2(y2 - y1, x2 - x1)
        tips = [((x2, y2), ang)] + ([((x1, y1), ang + np.pi)] if both else [])
        # the shaft stops short of each tip so its square end does not poke through the head
        a = (x1 + np.cos(ang) * head * 0.8, y1 + np.sin(ang) * head * 0.8) if both else (x1, y1)
        b = (x2 - np.cos(ang) * head * 0.8, y2 - np.sin(ang) * head * 0.8)
        heads = [
            [(tx, ty)] + [(tx - head * np.cos(ta + s * 0.45), ty - head * np.sin(ta + s * 0.45)) for s in (1, -1)]
            for (tx, ty), ta in tips
        ]
        self._line([a, b], (0, 0, 0), width * 2.2, alpha=int(alpha * 0.25))
        for h in heads:
            self.draw.polygon(
                h, fill=(0, 0, 0, int(alpha * 0.25)), outline=(0, 0, 0, int(alpha * 0.25)), width=int(width)
            )
        self._line([a, b], color, width, alpha=alpha)
        for h in heads:
            self.draw.polygon(h, fill=(*color, alpha))

    def gaze(self, eyes, pitch, yaw, length, color=ACCENT, width=None):
        """An arrow from each eye; `pitch` and `yaw` in radians, projected as uniface.draw.draw_gaze does."""
        dx, dy = -length * np.sin(yaw) * np.cos(pitch), -length * np.sin(pitch)
        for x, y in np.asarray(eyes, dtype=float)[:, :2]:
            self.arrow((x, y), (x + dx, y + dy), color=color, width=width)
        self.points(eyes, color=color, radius=(width or self.px * 2) * 1.3)

    def cube(self, bbox, pitch, yaw, roll, color=ACCENT, width=None):
        """Head pose cube, the geometry of uniface.draw.draw_head_pose_cube, angles in degrees.

        The face of the cube the head looks through is drawn in `color` with a light fill; the rest of the
        wireframe is thin white, so the direction reads at a glance.
        """
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        h, c = (x2 - x1) * 0.5, np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        yr, pr, rr = np.radians([-yaw, pitch, roll])
        ex = np.array([np.cos(yr) * np.cos(rr), np.cos(pr) * np.sin(rr) + np.cos(rr) * np.sin(pr) * np.sin(yr)])
        ey = np.array([-np.cos(yr) * np.sin(rr), np.cos(pr) * np.cos(rr) - np.sin(pr) * np.sin(yr) * np.sin(rr)])
        ez = np.array([np.sin(yr), -np.cos(yr) * np.sin(pr)])
        square = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        back = [tuple(c + h * (sx * ex + sy * ey - ez)) for sx, sy in square]
        front = [tuple(c + h * (sx * ex + sy * ey + ez)) for sx, sy in square]
        width = width or self.px * 2
        for a, b in zip(back, front, strict=True):
            self._line([a, b], (0, 0, 0), width * 1.4, alpha=60)
            self._line([a, b], (255, 255, 255), width * 0.6, alpha=210)
        self._line(back + back[:1], (0, 0, 0), width * 1.4, alpha=60)
        self._line(back + back[:1], (255, 255, 255), width * 0.6, alpha=210)
        self.draw.polygon(front, fill=(*color, 46))
        self._line(front + front[:1], (0, 0, 0), width * 1.9, alpha=70)
        self._line(front + front[:1], color, width, alpha=255)

    def banner(self, text, side='bottom-left', size=None, fg=PAPER, bg=(0, 0, 0), bg_alpha=150):
        """Caption bar. Sized to survive the downscale a README applies."""
        size = int(size or 30 * self.scale())
        f = font(size)
        pad = size * 0.55
        left, top, right, bottom = self.draw.textbbox((0, 0), text, font=f)
        tw, th = right - left, bottom - top
        W, H = self.base.size
        margin = size * 0.7
        bw, bh = tw + pad * 2, th + pad * 1.5
        x = margin if 'left' in side else W - margin - bw
        y = margin if 'top' in side else H - margin - bh
        self.draw.rounded_rectangle([x, y, x + bw, y + bh], bh * 0.24, fill=(*bg, bg_alpha))
        self.draw.text((x + pad - left, y + pad * 0.75 - top), text, font=f, fill=(*fg, 255))


def hstack(images, gap=16, bg=(138, 138, 138)):
    """Side-by-side strip on a mid-grey ground that reads in light and dark themes."""
    ims = [im if isinstance(im, Image.Image) else to_pil(im) for im in images]
    h = max(i.height for i in ims)
    ims = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
    W = sum(i.width for i in ims) + gap * (len(ims) - 1)
    out = Image.new('RGB', (W, h), bg)
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out
