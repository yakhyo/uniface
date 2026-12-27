"""Build every component figure from the demo photographs.

    python3 tools/demo/build_demos.py assets

Companion modules `demo_render.py` (drawing primitives and the figure layout) and `strip.py` (face
crops) sit alongside this file and are imported by name.

Reads `<root>/source/` by filename convention and writes `<root>/demo/`. Missing sources are
skipped with a warning rather than failing the run, so a partial set still produces figures.
"""

import os
import sys

import cv2
from demo_render import (
    ACCENT,
    AMBER,
    BOX,
    CANVAS,
    CAPTION_GAP,
    CAPTION_H,
    DISPLAY,
    FIG_W,
    INK,
    MATCH,
    MUTED,
    PT_LABEL,
    PT_SUB,
    REJECT,
    STATS_H,
    TEXT,
    VIOLET,
    Canvas,
    G,
    M,
    caption,
    font,
    paste_card,
    pill,
    tint,
    to_pil,
)
import numpy as np
from PIL import Image, ImageDraw
import strip

CPU = ['CPUExecutionProvider']
EN_DASH, MINUS = '\N{EN DASH}', '\N{MINUS SIGN}'
ROOT = sys.argv[1].rstrip('/')
SRC, OUT = f'{ROOT}/source', f'{ROOT}/demo'
os.makedirs(OUT, exist_ok=True)


def has(*names):
    missing = [n for n in names if not os.path.exists(f'{SRC}/{n}')]
    if missing:
        print(f'  skip: missing {", ".join(missing)}')
    return not missing


def sq(path, size=600, margin=0.85):
    """Square crop around the largest face.

    Shifts the centre rather than shrinking the radius, so a face near a frame edge still yields a
    full-size crop.
    """
    img = strip.load(path, long=2200)
    f = strip.biggest(img)
    if f is None:
        return None, None, None
    x1, y1, x2, y2 = f.bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    H, W = img.shape[:2]
    half = min(max(x2 - x1, y2 - y1) * (1 + margin) / 2, W / 2, H / 2)
    cx, cy = min(max(cx, half), W - half), min(max(cy, half), H - half)
    x0, y0 = int(cx - half), int(cy - half)
    crop = img[y0 : int(cy + half), x0 : int(cx + half)]
    s = size / crop.shape[1]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    b = np.array([(x1 - x0) * s, (y1 - y0) * s, (x2 - x0) * s, (y2 - y0) * s], dtype=np.float32)
    lm = np.asarray(f.landmarks, dtype=np.float32).copy()
    lm[:, 0] = (lm[:, 0] - x0) * s
    lm[:, 1] = (lm[:, 1] - y0) * s
    return crop, b, lm


def facesub(crop, b, pad_frac=0.2):
    x1, y1, x2, y2 = [int(v) for v in b]
    p = int((x2 - x1) * pad_frac)
    H, W = crop.shape[:2]
    return crop[max(0, y1 - p) : min(H, y2 + p), max(0, x1 - p) : min(W, x2 + p)]


# ----------------------------------------------------------------- layout
def card_w(cols, gap=G):
    """Width of one card when `cols` cards share a row."""
    return (FIG_W - 2 * M - gap * (cols - 1)) // cols


def px_for(width, shown):
    """Canvas `px` for an image `width` pixels wide that ends up `shown` pixels wide in the figure."""
    return width / shown * FIG_W / DISPLAY


def fit(img, w):
    im = img if isinstance(img, Image.Image) else to_pil(img)
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def layout(rows, extra_h=0):
    """Rows of captioned cards on the light canvas; returns the canvas and the y below the last row.

    `rows` is a list of `(panels, cols)`; a panel is `(image, label, extra)` as `caption` takes them,
    and a row of `cols` cards is sized to the figure width. `extra_h` leaves room below for a legend.
    """
    fitted = [([(fit(img, card_w(cols)), lab, ext) for img, lab, ext in panels], cols) for panels, cols in rows]
    heights = [
        max(im.height for im, _, _ in panels)
        + (STATS_H if any(isinstance(lab, list) for _, lab, _ in panels) else CAPTION_H)
        for panels, _ in fitted
    ]
    H = M + sum(heights) + G * (len(rows) - 1) + extra_h + M - 12
    c = Canvas(Image.new('RGB', (FIG_W, H), CANVAS))
    y = M
    for (panels, cols), h in zip(fitted, heights, strict=True):
        w = card_w(cols)
        for k, (im, lab, ext) in enumerate(panels):
            x = M + k * (w + G)
            paste_card(c.base, im, (x, y))
            caption(c, x, y + im.height + CAPTION_GAP, w, lab, ext)
        y += h + G
    return c, y - G


LINE, SOFT, GRAY = (222, 227, 232), (247, 250, 252), (148, 160, 172)  # outlines, box fill, arrows in diagrams


def text(c, x, y, s, size=PT_SUB, weight='Regular', color=MUTED, anchor='la'):
    c.draw.text((x, y), s, font=font(size, weight), fill=color, anchor=anchor)


def box(c, x0, y0, x1, y1):
    """A pale rounded box, drawn under everything placed on the overlay."""
    ImageDraw.Draw(c.base).rounded_rectangle((x0, y0, x1, y1), 16, fill=SOFT, outline=LINE, width=2)


def panel(c, y, h, title='', note='', pad=36):
    """A white card across the figure, with an optional title and a muted note after it."""
    paste_card(c.base, Image.new('RGB', (FIG_W - 2 * M, h), (255, 255, 255)), (M, y), radius=22)
    text(c, M + pad, y + 30, title, 36, 'Medium', TEXT)
    text(c, M + pad + c.draw.textlength(title, font=font(36, 'Medium')) + 18, y + 42, note)


def heat(c, e, x, yc, cell):
    """All 512 values of an embedding as a 64 x 8 grid: teal above zero, pink below."""
    v = np.clip(e.reshape(8, 64) / 0.1, -1, 1)[..., None]
    rgb = np.where(v > 0, 248 + (np.array([8, 145, 178]) - 248) * v, 248 - (np.array([244, 114, 140]) - 248) * v)
    im = Image.fromarray(rgb.astype(np.uint8)).resize((64 * cell, 8 * cell), Image.NEAREST)
    y = round(yc - im.height / 2)
    c.base.paste(im, (x, y))
    ImageDraw.Draw(c.base).rectangle((x - 1, y - 1, x + im.width, y + im.height), outline=LINE)


def badge(c, x, y, s, r=17):
    """A numbered keypoint."""
    c.points([(x, y)], color=BOX, radius=r, ring=False)
    c.draw.ellipse((x - r, y - r, x + r, y + r), outline=(0, 0, 0, 90), width=2)
    text(c, x, y, str(s), r * 1.35, 'Semibold', INK, 'mm')


def tag(c, x, y, s):
    """A dark label over a photo, from `x` and centred on `y`."""
    f = font(PT_SUB, 'Medium')
    c.draw.rounded_rectangle((x, y - 21, x + c.draw.textlength(s, font=f) + 28, y + 21), 12, fill=(*INK, 215))
    c.draw.text((x + 14, y), s, font=f, fill=CANVAS, anchor='lm')


def save(c, name, note=''):
    c.save(f'{OUT}/{name}.jpg', quality=88)
    print(f'  {name:<22} {c.size}  {note}')


def sheet(panels, name, cols=None, note=''):
    """Captioned cards in one row, or wrapped into rows of `cols`."""
    cols = cols or len(panels)
    c, _ = layout([(panels[i : i + cols], cols) for i in range(0, len(panels), cols)])
    save(c, name, note)


# ----------------------------------------------------------------- detection
def detection(src='detect_group.jpg', out='detection', scores=True):
    if not has(src):
        return
    from uniface.constants import SCRFDWeights
    from uniface.detection import SCRFD

    img = strip.load(f'{SRC}/{src}', long=1500)
    det = SCRFD(model_name=SCRFDWeights.SCRFD_10G_KPS, confidence_threshold=0.5, input_size=(1280, 1280), providers=CPU)
    faces = det.detect(img)
    c = Canvas(img.copy(), px=px_for(img.shape[1], card_w(1)))
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        face = min(x2 - x1, y2 - y1)
        c.corner_box(f.bbox)
        c.points(f.landmarks, color=BOX, radius=c.dot(face))
        if scores:
            size = c.px * float(np.clip(0.27 * (x2 - x1) / c.px, 8, 12))
            c.chip(f'{f.confidence:.2f}', (x1, y1 - c.px * 3), color=BOX, text_color=INK, size=size)
    sheet([(c.result(), 'SCRFD 10G', f'{len(faces)} faces, box and 5 keypoints')], out, note=f'{len(faces)} faces')


# ----------------------------------------------------------------- landmarks + mesh
def landmarks(src='landmarks_face.jpg', out='landmarks'):
    if not has(src):
        return
    from uniface.constants import PIPNetWeights
    from uniface.landmark import Landmark106, PIPNet

    crop, _, _ = sq(f'{SRC}/{src}', size=560, margin=0.55)
    box = np.array([0, 0, crop.shape[1], crop.shape[0]], dtype=np.float32)
    sets = [
        ('2d106det', Landmark106(providers=CPU).get_landmarks(crop, box), ACCENT),
        ('PIPNet WFLW', PIPNet(model_name=PIPNetWeights.WFLW_98, providers=CPU).get_landmarks(crop, box), VIOLET),
        (
            'PIPNet 300W',
            PIPNet(model_name=PIPNetWeights.DW300_CELEBA_68, providers=CPU).get_landmarks(crop, box),
            MATCH,
        ),
    ]
    panels = []
    for nm, pts, col in sets:
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        cv = Canvas(crop.copy(), px=px_for(crop.shape[1], card_w(3)))
        cv.points(p, color=col, radius=cv.px * 1.4)  # dense sets: a fixed small dot, or neighbours merge
        panels.append((cv.result(), nm, f'{len(p)} points'))
    sheet(panels, out)


def mesh(src='mesh_face.jpg', out='face_mesh', wire=True):
    """468 beside 478 points.

    `wire` adds a second row in `full` mode, which draws the dense tessellation as edges only,
    with no landmark dots.
    """
    if not has(src):
        return
    from uniface.constants import FaceMeshWeights
    from uniface.draw import draw_mesh
    from uniface.landmark import FaceMesh

    crop, b, lm = sq(f'{SRC}/{src}', size=900, margin=0.6)
    variants = [('468', FaceMeshWeights.V1_468), ('478', FaceMeshWeights.V2_478)]
    pts = {}
    for nm, w in variants:
        pts[nm] = FaceMesh(model_name=w, providers=CPU).predict(crop, bboxes=[b], keypoints=[lm])[0].landmarks

    # BGR.  cyan throughout: the rows differ by what is drawn, dots against edges, not by hue.
    # The library draws iris points in a fixed red, which stays legible against it.
    DOT_EDGE, DOT_PT = (120, 90, 30), (238, 211, 34)

    panels = []
    for nm, _ in variants:
        panel = crop.copy()
        draw_mesh(panel, pts[nm], mode='partial', color=DOT_EDGE, point_color=DOT_PT, point_radius=3)
        panels.append((panel, f'{nm} points', 'with irises' if nm == '478' else None))
    if wire:
        for nm, _ in variants:
            panel = crop.copy()
            draw_mesh(panel, pts[nm], mode='full', color=DOT_PT)
            panels.append((panel, f'{nm}-point mesh', None))
    sheet(panels, out, cols=2)


# ----------------------------------------------------------------- parsing / xseg / matting
_PARTS = {
    'skin': 'Skin',
    'l_brow': 'Left brow',
    'r_brow': 'Right brow',
    'l_eye': 'Left eye',
    'r_eye': 'Right eye',
    'eye_g': 'Glasses',
    'l_ear': 'Left ear',
    'r_ear': 'Right ear',
    'ear_r': 'Earring',
    'nose': 'Nose',
    'mouth': 'Mouth',
    'u_lip': 'Upper lip',
    'l_lip': 'Lower lip',
    'neck': 'Neck',
    'neck_l': 'Necklace',
    'cloth': 'Clothes',
    'hair': 'Hair',
    'hat': 'Hat',
}


def parsing():
    if not has('parse_face.jpg'):
        return
    from uniface.constants import SegFormerWeights
    from uniface.draw import FACE_PARSING_COLORS, FACE_PARSING_LABELS, vis_parsing_maps
    from uniface.parsing import SegFormer

    crop, _, _ = sq(f'{SRC}/parse_face.jpg', size=900, margin=0.6)
    mask = SegFormer(model_name=SegFormerWeights.B2, providers=CPU).parse(crop)
    over = vis_parsing_maps(crop, mask)
    present = [int(i) for i in np.unique(mask) if i != 0]

    # legend under the cards: a swatch and a name per class, wrapped to the figure width
    fl, SW, GAP, ROWH = font(PT_SUB), 22, 34, PT_SUB + 22
    entries, x, rows = [], M, 1
    for cid in present:
        lab = _PARTS.get(FACE_PARSING_LABELS[cid], FACE_PARSING_LABELS[cid])
        w = SW + 12 + fl.getlength(lab)
        if x + w > FIG_W - M:
            x, rows = M, rows + 1
        entries.append((cid, lab, x, rows - 1))
        x += w + GAP

    c, y = layout([([(crop, 'Input', None), (over, 'SegFormer B2', f'{len(present)} of 19 classes')], 2)], ROWH * rows)
    y += 12
    for cid, lab, x, r in entries:
        b, g, r_ = FACE_PARSING_COLORS[cid]
        top = y + r * ROWH
        c.draw.rounded_rectangle([x, top + 2, x + SW, top + 2 + SW], 6, fill=(r_, g, b))
        c.draw.text((x + SW + 12, top), lab, font=fl, fill=TEXT)
    save(c, 'parsing', f'{len(present)} classes')


def _board(shape, cell_div=20):
    H, W = shape[:2]
    sq_ = max(14, W // cell_div)
    yy, xx = np.mgrid[0:H, 0:W]
    b = np.zeros((H, W, 3), np.uint8)
    b[:] = (150, 150, 150)
    b[((yy // sq_ + xx // sq_) % 2) == 0] = (198, 198, 198)
    return b


def segmentation(name='seg_face.jpg', out='segmentation'):
    if not has(name):
        return
    from uniface.parsing import XSeg

    crop, _, lm = sq(f'{SRC}/{name}', size=560, margin=0.6)
    m = XSeg(providers=CPU).parse(crop, landmarks=lm).astype(np.float32)
    if m.max() > 1.5:
        m /= 255.0
    a = m[..., None]
    tint = np.zeros_like(crop)
    tint[:] = (200, 220, 60)
    over = (crop * (1 - 0.45 * a) + tint * (0.45 * a)).astype(np.uint8)
    cut = (crop * a + _board(crop.shape) * (1 - a)).astype(np.uint8)
    sheet([(crop, 'Input', None), (over, 'XSeg mask', None), (cut, 'Cut out', None)], out)


def matting(src='matte_face.jpg', out='matting'):
    if not has(src):
        return
    from uniface.matting import MODNet

    crop, _, _ = sq(f'{SRC}/{src}', size=600, margin=1.7)
    m = MODNet(providers=CPU).predict(crop)
    if m.ndim == 3:
        m = m[..., 0]
    if m.max() > 1.5:
        m = m / 255.0
    a = m[..., None].astype(np.float32)
    cut = (crop * a + _board(crop.shape, 22) * (1 - a)).astype(np.uint8)
    comp = (crop * a + np.full_like(crop, (64, 177, 0)) * (1 - a)).astype(np.uint8)
    sheet([(crop, 'Input', None), (cut, 'MODNet alpha', None), (comp, 'Composite', None)], out)


# ----------------------------------------------------------------- pose / gaze
def pose_or_gaze(kind, srcs=None, out=None):
    trio = (
        srcs
        or {
            'headpose': ['pose_left.jpg', 'pose_center.jpg', 'pose_right.jpg'],
            'gaze': ['gaze_away.jpg', 'gaze_averted.jpg', 'gaze_right.jpg'],
        }[kind]
    )
    out = out or kind
    if not has(*trio):
        return
    from uniface.constants import GazeWeights, HeadPoseWeights
    from uniface.gaze import MobileGaze
    from uniface.headpose import HeadPose

    hp = HeadPose(model_name=HeadPoseWeights.RESNET34, providers=CPU) if kind == 'headpose' else None
    gz = MobileGaze(model_name=GazeWeights.RESNET18, providers=CPU) if kind == 'gaze' else None

    def deg(v):
        return '0°' if round(v) == 0 else f'{v:+.0f}°'.replace('-', MINUS)

    panels = []
    for n in trio:
        crop, b, lm = sq(f'{SRC}/{n}', size=600, margin=0.85 if kind == 'headpose' else 0.42)
        c = Canvas(crop.copy(), px=px_for(crop.shape[1], card_w(len(trio))))
        width = c.stroke(min(b[2] - b[0], b[3] - b[1]))
        if kind == 'headpose':
            # exactly as tools/headpose.py: estimate on the unpadded bbox crop
            x1, y1, x2, y2 = [int(v) for v in b]
            r = hp.estimate(crop[y1:y2, x1:x2])
            c.cube(b, r.pitch, r.yaw, r.roll, width=width)
            stats = [('Yaw', deg(r.yaw)), ('Pitch', deg(r.pitch)), ('Roll', deg(r.roll))]
        else:
            r = gz.estimate(facesub(crop, b))
            c.gaze(lm[:2], r.pitch, r.yaw, length=(b[2] - b[0]) * 0.7, width=width)
            stats = [('Yaw', deg(np.degrees(r.yaw))), ('Pitch', deg(np.degrees(r.pitch)))]
        panels.append((c.result(), stats, None))
    sheet(panels, out)


# ----------------------------------------------------------------- attribute strips
def demography():
    import glob

    names = [os.path.basename(x) for x in sorted(glob.glob(f'{SRC}/age_*.jpg'))]
    if len(names) < 3:
        print('  skip: need at least three age_*.jpg')
        return
    from uniface.attribute import FairFace

    ff = FairFace(providers=CPU)
    items = []
    for n in names:
        img = strip.load(f'{SRC}/{n}')
        f = strip.biggest(img)
        r = ff.predict(img, f)
        sex = (r.sex, VIOLET if r.sex == 'Female' else ACCENT)
        items.append((strip.tile(img, f, size=440), f'Age {str(r.age_group).replace("-", EN_DASH)}', sex))
    items.sort(key=lambda it: int(it[1].split()[1].split(EN_DASH)[0].rstrip('+')))
    sheet(items, 'demography', note='  '.join(f'{lab} {s}' for _, lab, (s, _) in items))


def emotion():
    order = [
        'emotion_happy.jpg',
        'emotion_surprise.jpg',
        'emotion_angry.jpg',
        'emotion_disgust.jpg',
        'emotion_fear.jpg',
        'emotion_sad.jpg',
        'emotion_contempt.jpg',
        'emotion_neutral.jpg',
    ]
    avail = [n for n in order if os.path.exists(f'{SRC}/{n}')]
    if not avail:
        print('  skip: no emotion_*.jpg')
        return
    from uniface.attribute import Emotion
    from uniface.constants import EmotionWeights

    em = Emotion(model_name=EmotionWeights.AFFECNET8)
    COL = {
        'Happy': MATCH,
        'Surprise': ACCENT,
        'Angry': REJECT,
        'Disgust': AMBER,
        'Fear': VIOLET,
        'Sad': (96, 165, 250),
        'Neutral': (165, 175, 190),
        'Contempt': (244, 143, 177),
    }
    items = []
    for n in avail:
        img = strip.load(f'{SRC}/{n}')
        f = strip.biggest(img)
        r = em.predict(img, f)
        lab = str(r).split("'")[1]
        items.append((strip.tile(img, f, size=440, margin=0.45), lab, (f'{r.confidence:.2f}', COL.get(lab, ACCENT))))
    sheet(items, 'emotion', cols=4)


def face_states(setname='state', out='face_states', open_src='emotion_happy.jpg', second_src=None):
    """All five heads per face.

    They are independent binary outputs, so one face can trigger several at once -- a masked face
    also reads eyes-closed. Positives are highlighted. Neither set has a dedicated eyes-open
    photograph, so `open_src` names one; pass a different file per set so the two figures do not
    share a subject. `second_src` does the same for the second tile, which is just another face:
    every tile prints all five probabilities, so none of them has to show a particular state.
    """
    from uniface.attribute import FaceAttribNet

    order = [
        open_src,
        second_src or f'{setname}_closed.jpg',
        f'{setname}_glasses.jpg',
        f'{setname}_sunglasses.jpg',
        f'{setname}_mask.jpg',
    ]
    spec = [n for n in order if os.path.exists(f'{SRC}/{n}')]
    if len(spec) < 2:
        print('  skip: not enough state_*.jpg sources')
        return
    fa = FaceAttribNet(providers=CPU)
    W, ROWH = card_w(len(spec)), PT_SUB + 24
    c = Canvas(Image.new('RGB', (FIG_W, M + W + CAPTION_GAP + 5 * ROWH + M - 20), CANVAS))
    for k, n in enumerate(spec):
        img = strip.load(f'{SRC}/{n}')
        f = strip.biggest(img)
        r = fa.predict(img, f)
        x = M + k * (W + G)
        paste_card(c.base, fit(strip.tile(img, f, size=440, margin=0.7), W), (x, M))
        rows = [
            ('Left eye open', r.left_eye_open, MATCH),
            ('Right eye open', r.right_eye_open, MATCH),
            ('Glasses', r.eyeglasses, ACCENT),
            ('Sunglasses', r.sunglasses, ACCENT),
            ('Mask', r.mask, ACCENT),
        ]
        y = M + W + CAPTION_GAP
        for name, val, col in rows:
            hot = val >= 0.5  # each head is an independent binary decision at 0.5
            c.draw.text(
                (x + 2, y), name, font=font(PT_SUB, 'Medium' if hot else 'Regular'), fill=TEXT if hot else MUTED
            )
            if hot:
                pill(c.draw, f'{val:.2f}', (x + W, y - 4), col, size=PT_SUB - 2)
            else:
                c.draw.text((x + W - 2, y), f'{val:.2f}', font=font(PT_SUB), fill=MUTED, anchor='ra')
            y += ROWH
        print(
            f'    {n:<24} eyes {r.left_eye_open:.2f}/{r.right_eye_open:.2f}  glasses {r.eyeglasses:.2f}  shades {r.sunglasses:.2f}  mask {r.mask:.2f}'
        )
    save(c, out)


def quality():
    """One photograph, its own faces ranked.

    Pooling faces from every source made the count unverifiable, since the reader never sees where
    they came from.
    """
    if not has('detect_group.jpg'):
        return
    from uniface.constants import EDifFIQAWeights
    from uniface.quality import EDifFIQA

    q = EDifFIQA(model_name=EDifFIQAWeights.L, providers=CPU)
    img = strip.load(f'{SRC}/detect_group.jpg', long=2000)
    faces = strip._det.detect(img)
    scored = []
    for f in faces:
        sc = float(getattr(q.predict(img, np.asarray(f.landmarks, dtype=np.float32)), 'score', 0))
        scored.append((sc, f))
    scored.sort(key=lambda r: r[0])
    if len(scored) < 4:
        print('  skip: fewer than four faces to rank')
        return

    def grade(sc):
        return ('Good', MATCH) if sc >= 0.6 else (('Fair', AMBER) if sc >= 0.35 else ('Poor', REJECT))

    # source panel, cropped to the band the faces occupy so no space goes to legs and floor
    b = np.array([f.bbox for _, f in scored])
    fh = float(np.median(b[:, 3] - b[:, 1]))
    x0 = max(0, int(b[:, 0].min() - fh * 0.8))
    x1_ = min(img.shape[1], int(b[:, 2].max() + fh * 0.8))
    y0 = max(0, int(b[:, 1].min() - fh * 1.1))
    y1_ = min(img.shape[0], int(b[:, 3].max() + fh * 1.6))
    src = Canvas(img[y0:y1_, x0:x1_].copy(), px=px_for(x1_ - x0, card_w(1)))
    for sc, f in scored:
        src.corner_box(np.array(f.bbox, dtype=np.float32) - [x0, y0, x0, y0], color=grade(sc)[1])

    picks = [scored[0], scored[len(scored) // 3], scored[2 * len(scored) // 3], scored[-1]]
    tiles = [(strip.tile(img, f, size=440, margin=0.45), grade(sc)[0], (f'{sc:.2f}', grade(sc)[1])) for sc, f in picks]
    c, _ = layout([([(src.result(), 'eDifFIQA (L)', f'{len(faces)} faces scored')], 1), (tiles, 4)])
    save(c, 'quality', f'{len(faces)} faces  {picks[0][0]:.3f} .. {picks[-1][0]:.3f}')


def anonymization():
    if not has('anon_group.jpg'):
        return
    from uniface.privacy import BlurFace

    img = strip.load(f'{SRC}/anon_group.jpg', long=1500)
    faces = strip._det.detect(img)
    methods = ['pixelate', 'gaussian', 'elliptical', 'blackout']
    panels = [(BlurFace(method=m).anonymize(img.copy(), faces), m.capitalize(), None) for m in methods]
    sheet(panels, 'anonymization', cols=2, note=f'{len(faces)} faces')


def verification(
    pat_a='verify_now_*.jpg',
    pat_b='verify_nowb_*.jpg',
    out='verification',
    pat_c='verify_nowc_*.jpg',
    name_a='Person A',
    name_b='Person B',
    name_c='Person C',
):
    """Same person across years, plus unrelated negatives.

    No twins -- an identical-twin pair scores above a genuine match, which reads as a bug rather
    than a demonstration.
    """
    import glob

    same = sorted(glob.glob(f'{SRC}/{pat_a}'))
    # a set can name its own negatives via pat_b; otherwise fall back to spare portraits
    others = sorted(glob.glob(f'{SRC}/{pat_b}'))
    if not others:
        others = [
            f'{SRC}/{n}'
            for n in ('parse_face.jpg', 'state_glasses.jpg', 'age_senior.jpg')
            if os.path.exists(f'{SRC}/{n}')
        ]
    if len(same) < 2 or not others:
        print(f'  skip: need two {pat_a} and one other portrait')
        return
    from uniface.constants import AdaFaceWeights
    from uniface.face_utils import compute_similarity, face_alignment
    from uniface.recognition import AdaFace

    rec = AdaFace(model_name=AdaFaceWeights.IR_101, providers=CPU)

    def one(path):
        img = strip.load(path)
        f = max(strip._det.detect(img), key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        a, _ = face_alignment(img, np.asarray(f.landmarks, dtype=np.float32))
        return rec.get_embedding(a), strip.tile(img, f, size=440)

    def yr(path):
        d = ''.join(ch for ch in os.path.basename(path) if ch.isdigit())[:4]
        return d or '?'

    S = [one(p) for p in same]
    OTH = [one(p) for p in others]
    # a second identity, when supplied, earns its own same-person row and becomes the most
    # interesting negative -- two different people rather than a stranger off the street
    second = sorted(glob.glob(f'{SRC}/{pat_c}'))
    rows = []
    rows.append(
        (
            S[0],
            f'{name_a}, {yr(same[0])}',
            S[1],
            f'{name_a}, {yr(same[1])}',
            f'{int(yr(same[1])) - int(yr(same[0]))} years apart',
            'same',
        )
    )
    if len(second) >= 2:
        C = [one(x) for x in second]
        rows.append(
            (
                C[0],
                f'{name_c}, {yr(second[0])}',
                C[1],
                f'{name_c}, {yr(second[1])}',
                f'{int(yr(second[1])) - int(yr(second[0]))} years apart',
                'same',
            )
        )
        rows.append((S[-1], name_a, C[0], name_c, 'Different people', 'diff'))
        rows.append((S[-1], name_a, OTH[0], name_b, 'Different people', 'diff'))
    else:
        if len(S) > 2:
            rows.append(
                (
                    S[1],
                    f'{name_a}, {yr(same[1])}',
                    S[2],
                    f'{name_a}, {yr(same[2])}',
                    f'{int(yr(same[2])) - int(yr(same[1]))} years apart',
                    'same',
                )
            )
        rows.append((S[-1], f'{name_a}, {yr(same[-1])}', OTH[0], name_b, 'Different people', 'diff'))
        if len(OTH) > 1:
            rows.append((OTH[0], name_b, OTH[1], name_c, 'Different people', 'diff'))

    # Two pairs per row, each in its own white panel: face, a two-headed arrow carrying the score, face. The panel
    # and the arrow say which two faces are compared, without the reader having to infer it from spacing.
    TH, PG, PAD, MID = 0.40, 40, 22, 176
    pw = (FIG_W - 2 * M - PG) // 2
    t = (pw - 2 * PAD - MID) // 2
    ph = PAD + t + CAPTION_H + PAD - 18
    nrows = (len(rows) + 1) // 2
    c = Canvas(Image.new('RGB', (FIG_W, M + nrows * ph + (nrows - 1) * G + M), CANVAS))
    white = Image.new('RGB', (pw, ph), (255, 255, 255))
    for i, ((ea, ta), na, (eb, tb), nb, note, exp) in enumerate(rows):
        r, k = divmod(i, 2)
        sc = float(compute_similarity(ea, eb))
        ok = sc >= TH
        wrong = (exp == 'same' and not ok) or (exp == 'diff' and ok)
        col = AMBER if wrong else (MATCH if ok else REJECT)
        x0, y0 = M + k * (pw + PG), M + r * (ph + G)
        paste_card(c.base, white, (x0, y0), radius=22)
        xa, xb, y = x0 + PAD, x0 + PAD + t + MID, y0 + PAD
        for tile, nm, x in ((ta, na, xa), (tb, nb, xb)):
            paste_card(c.base, fit(tile, t), (x, y), radius=14, shadow=0)
            caption(c, x, y + t + CAPTION_GAP - 4, t, nm)
        cx, cy = xa + t + MID / 2, y + t * 0.42
        c.arrow((xa + t + 12, cy), (xb - 12, cy), color=col, width=4, both=True)
        pill(c.draw, f'{sc:.2f}'.replace('-', MINUS), (cx, cy), col, size=PT_LABEL, anchor='center')
        verdict = 'Unexpected' if wrong else ('Match' if ok else 'No match')
        c.draw.text((cx, cy + 34), verdict, font=font(PT_SUB, 'Medium'), fill=tint(col)[1], anchor='ma')
        c.draw.text((cx, cy + 34 + PT_SUB + 8), note, font=font(PT_SUB - 4), fill=MUTED, anchor='ma')
        print(f'    {sc:+.3f} {"MATCH" if ok else "NO MATCH":<9} {note}')
    save(c, out)


# ----------------------------------------------------------------- anti-spoofing
def spoofing():
    """A live capture beside replays of it.

    MiniFASNet judges presentation, not identity, so the frames have to come from the same setup: a
    found photograph is out of domain by definition.
    """
    order = [
        ('spoof_live.jpg', 'Live capture'),
        ('spoof_print.jpg', 'Printed photo'),
        ('spoof_screen.jpg', 'Screen replay'),
    ]
    avail = [(n, lab) for n, lab in order if has(n)]
    if len(avail) < 2:
        print('  skip: need at least two spoof_*.jpg')
        return
    from uniface.spoofing import MiniFASNet

    sp = MiniFASNet(providers=CPU)
    panels = []
    for n, lab in avail:
        img = strip.load(f'{SRC}/{n}', long=900)
        f = strip.biggest(img)
        r = sp.predict(img, f.bbox)
        c = Canvas(img.copy(), px=px_for(img.shape[1], card_w(len(avail))))
        c.corner_box(f.bbox, color=MATCH if r.is_real else REJECT)
        verdict = 'Real' if r.is_real else 'Fake'
        panels.append((c.result(), lab, (f'{verdict}  {r.confidence:.2f}', MATCH if r.is_real else REJECT)))
        print(f'    {n:<20} {verdict:<5} {r.confidence:.4f}')
    sheet(panels, 'spoofing')


def extras():
    """Additional variants of components that benefit from a second example."""
    import glob

    if os.path.exists(f'{SRC}/seg_occluded.jpg'):
        segmentation('seg_occluded.jpg', 'segmentation_occluded')
    if os.path.exists(f'{SRC}/matte_hair.jpg'):
        matting('matte_hair.jpg', 'matting_alt')
    if os.path.exists(f'{SRC}/detect_crowd.jpg'):
        detection('detect_crowd.jpg', 'detection_alt', scores=False)
    if glob.glob(f'{SRC}/state_b_*.jpg'):
        face_states('state_b', 'face_states_alt', open_src='age_adult.jpg', second_src='mesh_face.jpg')
    if glob.glob(f'{SRC}/verify_einstein_*.jpg'):
        verification(
            'verify_einstein_*.jpg',
            'verify_curie*.jpg',
            'verification_alt',
            'verify_bohr_*.jpg',
            name_a='Einstein',
            name_b='Curie',
            name_c='Bohr',
        )


# ----------------------------------------------------------------- vector store
def vector_store():
    """How the FAISS store indexes faces and finds one again, with real embeddings and scores."""
    import tempfile

    from uniface import ArcFace, RetinaFace
    from uniface.face_utils import face_alignment
    from uniface.stores import FAISS

    known = {'Einstein': 'verify_einstein_1921.jpg', 'Bohr': 'verify_bohr_1910.jpg', 'Curie': 'verify_curie.jpg'}
    query = 'verify_einstein_1947.jpg'
    if not has(query, *known.values()):
        return
    detector, recognizer = RetinaFace(providers=CPU), ArcFace(providers=CPU)

    def embed(name):
        img = cv2.imread(f'{SRC}/{name}')
        f = detector.detect(img, max_num=1)[0]
        aligned, _ = face_alignment(img, f.landmarks)
        return strip.tile(img, f, size=440), aligned, recognizer.get_normalized_embedding(img, f.landmarks)

    faces, new = {who: embed(name) for who, name in known.items()}, embed(query)
    with tempfile.TemporaryDirectory() as tmp:
        store = FAISS(db_path=tmp)
        for who, (_, _, e) in faces.items():
            store.add(e, {'person_id': who})
        found, best = store.search(new[2])
    scores = [float(np.dot(new[2].ravel(), e.ravel())) for _, _, e in faces.values()]
    row = int(np.argmax(scores))
    print(f'    {found} {best:.4f}  all rows: {[round(v, 4) for v in scores]}')

    PAD, T, ROW, TH = 36, 124, 144, 0.4
    x_photo, x_face, x_emb, x_box = M + PAD, M + PAD + 200, M + PAD + 400, M + PAD + 838
    right = FIG_W - M - PAD
    x_vec, x_meta = x_box + 62, x_box + 350
    h_index, h_search = 168 + 3 * ROW - 20 + 178, 168 + 200 + 196
    c = Canvas(Image.new('RGB', (FIG_W, M + h_index + G + h_search + M), CANVAS))
    base = ImageDraw.Draw(c.base)

    def heads(y, columns):
        for x, head, sub in columns:
            text(c, x, y + 94, head, PT_SUB, 'Medium', TEXT)
            text(c, x, y + 126, sub)

    def flow(face, yc, call):
        photo, aligned, e = face
        for im, x in ((photo, x_photo), (aligned, x_face)):
            paste_card(c.base, fit(im, T), (x, round(yc - T / 2)), radius=14, shadow=0)
        heat(c, e, x_emb, yc, 5)
        for x0, x1 in ((x_photo + T, x_face), (x_face + T, x_emb), (x_emb + 320, x_box)):
            c.arrow((x0 + 12, yc), (x1 - 12, yc), color=GRAY, width=4)
        text(c, (x_emb + 320 + x_box) / 2, yc - 16, call, color=TEXT, anchor='mb')

    steps = [
        (x_photo, 'Photo', ''),
        (x_face, 'Aligned face', 'RetinaFace'),
        (x_emb, '512 numbers', 'ArcFace embedding'),
    ]

    # index: a vector and its metadata share a row number, and each side is saved to its own file
    y = M
    panel(c, y, h_index, 'Index', 'once for each known face')
    heads(y, [*steps, (x_box, 'Vector store', '')])
    text(c, x_box + 160, y + 94, 'in memory')
    text(c, x_vec, y + 126, 'FAISS index')
    text(c, x_meta, y + 126, 'metadata list')
    top, bottom = y + 164, y + 164 + 3 * ROW - 12
    box(c, x_box, top, right, bottom)
    base.line((x_meta - 18, top + 16, x_meta - 18, bottom - 16), fill=LINE, width=2)
    for i, (who, face) in enumerate(faces.items()):
        yc = top + 68 + i * ROW
        flow(face, yc, 'add()')
        text(c, x_box + 30, yc, str(i), PT_LABEL, 'Medium', anchor='mm')
        heat(c, face[2], x_vec, yc, 4)
        text(c, x_meta, yc, f'person_id: {who}', color=TEXT, anchor='lm')
    disk = bottom + 64
    box(c, x_box, disk, right, disk + 62)
    for x, name in ((x_vec + 128, 'faiss_index.bin'), ((x_meta - 18 + right) / 2, 'metadata.json')):
        c.arrow((x, bottom + 8), (x, disk - 8), color=GRAY, width=4, both=True)
        text(c, x, disk + 31, name, color=TEXT, anchor='mm')
    text(c, (x_vec + 128 + (x_meta - 18 + right) / 2) / 2, bottom + 32, 'save() / load()', anchor='mm')
    text(c, x_box - 24, disk + 31, 'On disk, in db_path', PT_SUB, 'Medium', TEXT, anchor='rm')
    text(c, x_photo, disk + 8, 'The row number links a vector to')
    text(c, x_photo, disk + 38, 'its metadata. Photos are not saved.')

    # search: the same steps, then one comparison with every row
    y += h_index + G
    panel(c, y, h_search, 'Search', 'for each new face')
    heads(y, [*steps, (x_box, 'Compare with every row', 'cosine similarity')])
    top = y + 164
    box(c, x_box, top, right, top + 196)
    flow(new, top + 98, 'search()')
    x0, x1 = x_vec + 150, right - 100
    for i, (s, (_, _, e)) in enumerate(zip(scores, faces.values(), strict=True)):
        yc, hit = top + 40 + i * 58, i == row
        text(c, x_box + 30, yc, str(i), PT_LABEL, 'Medium', TEXT if hit else MUTED, anchor='mm')
        heat(c, e, x_vec, yc, 2)
        base.rounded_rectangle((x0, yc - 8, x1, yc + 8), 8, fill=(232, 236, 240))
        end = x0 + (x1 - x0) * float(np.clip(s, 0.03, 0.6)) / 0.6
        base.rounded_rectangle((x0, yc - 8, end, yc + 8), 8, fill=MATCH if hit else GRAY)
        text(c, right - 24, yc, f'{s:.2f}'.replace('-', MINUS), color=TEXT if hit else MUTED, anchor='rm')
    x = x0 + (x1 - x0) * TH / 0.6
    base.line((x, top + 14, x, top + 182), fill=TEXT, width=2)

    decide = [
        ('Take the best row', f'row {row}, score {best:.2f}', TEXT),
        (f'Above the threshold, {TH}?', 'yes' if found else 'no', TEXT),
        ('Read its metadata', f'metadata[{row}]', TEXT),
        ('Return', f'{found["person_id"]}, {best:.2f}', tint(MATCH)[1]),
    ]
    gap, y = 64, top + 196 + 30
    w = (right - x_photo - 3 * gap) / 4
    for i, (head, value, color) in enumerate(decide):
        x = x_photo + i * (w + gap)
        box(c, x, y, x + w, y + 92)
        text(c, x + w / 2, y + 30, head, anchor='mm')
        text(c, x + w / 2, y + 63, value, PT_SUB, 'Medium', color, anchor='mm')
        if i:
            c.arrow((x - gap + 10, y + 46), (x - 10, y + 46), color=GRAY, width=4)
    text(c, x_photo, y + 108, 'At or below the threshold, search() returns None and the score.')
    save(c, 'vector_store')


# ----------------------------------------------------------------- diagrams for the explanation pages
def image_axes():
    """The pixel axes on a photo, with the nose tip as an example point."""
    if not has('emotion_surprise.jpg'):
        return
    from uniface.detection import RetinaFace

    img = cv2.imread(f'{SRC}/emotion_surprise.jpg')
    face = RetinaFace(providers=CPU).detect(img, max_num=1)[0]
    red, green, white = (226, 54, 78), (12, 150, 100), (255, 255, 255)
    H, W = img.shape[:2]
    x0, y0, w, over = 286, 158, 1040, 66  # photo corner and width, and how far the arrows go past the photo
    s = w / W
    h = round(H * s)
    card = h + over + 50 + y0 - M
    c = Canvas(Image.new('RGB', (FIG_W, card + 2 * M), CANVAS))
    panel(c, M, card)
    c.base.paste(fit(img, w), (x0, y0))

    def chip(x, y, label, color):
        f = font(PT_LABEL, 'Semibold')
        c.draw.rounded_rectangle((x, y - 24, x + c.draw.textlength(label, font=f) + 30, y + 24), 14, fill=color)
        c.draw.text((x + 15, y), label, font=f, fill=white, anchor='lm')

    def dashes(a, b):
        a, b = np.array(a), np.array(b)
        n = int(np.linalg.norm(b - a) // 14)
        for k in range(0, n, 2):
            c._line([tuple(a + (b - a) * k / n), tuple(a + (b - a) * min(k + 1, n) / n)], white, 4)

    x1, y1 = x0 + w + over, y0 + h + over
    c._line([(x0, y0), (x1 - 20, y0)], red, 7)
    c._line([(x0, y0), (x0, y1 - 20)], green, 7)
    c.draw.polygon([(x1, y0), (x1 - 26, y0 - 13), (x1 - 26, y0 + 13)], fill=red)
    c.draw.polygon([(x0, y1), (x0 - 13, y1 - 26), (x0 + 13, y1 - 26)], fill=green)
    text(c, x1 + 18, y0 - 3, 'x', 40, 'Semibold', red, 'lm')
    text(c, x0, y1 + 20, 'y', 40, 'Semibold', green, 'mm')
    for v in range(400, W + 1, 400):
        c._line([(x0 + v * s, y0 - 14), (x0 + v * s, y0)], red, 4)
        text(c, x0 + v * s, y0 - 24, str(v), PT_SUB + 2, anchor='ms')
    for v in range(400, H + 1, 400):
        c._line([(x0 - 14, y0 + v * s), (x0, y0 + v * s)], green, 4)
        text(c, x0 - 26, y0 + v * s, str(v), PT_SUB + 2, anchor='rm')
    c.points([(x0, y0)], color=TEXT, radius=12, ring=False)
    text(c, x0 - 22, y0 - 20, '(0, 0)', 34, 'Semibold', TEXT, 'rs')

    x, y = face.landmarks[2]
    px, py = x0 + x * s, y0 + y * s
    dashes((px, y0 + 6), (px, py))
    dashes((x0 + 6, py), (px, py))
    chip(px - 65, y0 + 52, f'x = {x:.0f}', red)
    chip(x0 + 34, py, f'y = {y:.0f}', green)
    c.points([(px, py)], color=BOX, radius=12)
    tag(c, x0 + face.bbox[2] * s + 34, py, f'nose tip ({x:.0f}, {y:.0f})')
    tag(c, x0 + w - 232, y0 + h - 36, f'{W} \N{MULTIPLICATION SIGN} {H} px')
    save(c, 'image_axes')


def bbox_format():
    """One face box twice: as two corners, and as one corner with the size."""
    if not has('emotion_surprise.jpg'):
        return
    from uniface.detection import RetinaFace

    img = cv2.imread(f'{SRC}/emotion_surprise.jpg')
    face = RetinaFace(providers=CPU).detect(img, max_num=1)[0]
    w, h, foot, white = card_w(2), 600, 124, (255, 255, 255)
    bx1, by1, bx2, by2 = map(float, face.bbox)
    s = h / ((by2 - by1) * 1.9)
    left, top = (bx1 + bx2) / 2 - w / 2 / s, (by1 + by2) / 2 - h / 2 / s
    photo = cv2.warpAffine(img, np.array([[s, 0, -left * s], [0, s, -top * s]]), (w, h), flags=cv2.INTER_CUBIC)
    c = Canvas(Image.new('RGB', (FIG_W, 2 * M + h + foot), CANVAS))
    for k, (name, order, values) in enumerate(
        (
            ('face.bbox_xyxy', '[x1, y1, x2, y2]', face.bbox_xyxy),
            ('face.bbox_xywh', '[x1, y1, width, height]', face.bbox_xywh),
        )
    ):
        x = M + k * (w + G)
        card = Image.new('RGB', (w, h + foot), white)
        card.paste(to_pil(photo), (0, 0))
        paste_card(c.base, card, (x, M), radius=22)
        x1, x2 = (x + (v - left) * s for v in (bx1, bx2))
        y1, y2 = (M + (v - top) * s for v in (by1, by2))
        c.draw.rectangle((x1, y1, x2, y2), outline=BOX, width=6)
        c.points([(x1, y1), (x2, y2)] if k == 0 else [(x1, y1)], color=BOX, radius=14)
        tag(c, x1 - 150, y1 - 44, '(x1, y1)')
        if k == 0:
            tag(c, x2 + 26, y2 + 30, '(x2, y2)')
        else:
            yw, xh = y2 + 34, x2 + 34
            c._line([(x1, yw), (x2, yw)], white, 5)
            c._line([(xh, y1), (xh, y2)], white, 5)
            for v in (x1, x2):
                c._line([(v, yw - 13), (v, yw + 13)], white, 5)
            for v in (y1, y2):
                c._line([(xh - 13, v), (xh + 13, v)], white, 5)
            tag(c, (x1 + x2) / 2 - 46, yw + 44, 'width')
            tag(c, xh + 26, (y1 + y2) / 2, 'height')
        text(c, x + w / 2, M + h + 40, name, 34, 'Semibold', TEXT, 'mm')
        numbers = ', '.join(f'{v:.0f}' for v in values)
        text(c, x + w / 2, M + h + 86, f'{order}  =  [{numbers}]', PT_LABEL, anchor='mm')
    save(c, 'bbox_format')


def alignment():
    """Two tilted faces fitted to the same five reference points."""
    from uniface import ArcFace, RetinaFace
    from uniface.face_utils import face_alignment, reference_alignment, transform_points_2d

    names = ['matte_face.jpg', 'seg_face.jpg']
    if not has(*names):
        return
    detector, recognizer = RetinaFace(providers=CPU), ArcFace(providers=CPU)
    PHOTO, FACE, HEAD, PAD = 360, 230, 150, 40
    x_photo, x_emb = M + PAD, FIG_W - M - PAD - 320
    x_ref = x_photo + PHOTO + 86
    x_face = x_ref + FACE + 86
    H = 2 * M + HEAD + 2 * (PHOTO + 36) + 4
    c = Canvas(Image.new('RGB', (FIG_W, H), CANVAS))
    panel(c, M, H - 2 * M)
    for x, head, sub in (
        (x_photo, '1. Find 5 points', 'from the detector'),
        (x_ref, '2. Match', 'one reference for all'),
        (x_face, '3. Straighten', '112 x 112 pixels'),
        (x_emb, '4. Embed', '512 numbers from ArcFace'),
    ):
        text(c, x, M + 34, head, PT_LABEL, 'Medium', TEXT)
        text(c, x, M + 72, sub)
    y_ref = M + HEAD + PHOTO + 18 - FACE / 2
    box(c, x_ref, y_ref, x_ref + FACE, y_ref + FACE)
    for i, (x, y) in enumerate(reference_alignment * FACE / 112):
        badge(c, x_ref + x, y_ref + y, i)
    for i, s in enumerate(('0, 1  eyes', '2  nose tip', '3, 4  mouth corners')):
        text(c, x_ref + FACE / 2, y_ref + FACE + 28 + i * 32, s, anchor='mm')

    def eye_line(p, x0, x1):
        """A line through both eyes from x0 to x1, and its angle."""
        (ax, ay), (bx, by) = p[:2]
        k = (by - ay) / (bx - ax)
        c._line([(x0, ay + k * (x0 - ax)), (x1, ay + k * (x1 - ax))], BOX, 3)
        return round(abs(np.degrees(np.arctan(k))))

    for r, name in enumerate(names):
        img = cv2.imread(f'{SRC}/{name}')
        points = detector.detect(img, max_num=1)[0].landmarks
        size = 448  # a multiple of 112, so the figure shows a sharper version of the same crop
        aligned, inverse = face_alignment(img, points, image_size=size)
        square = transform_points_2d(np.array([[0, 0], [size, 0], [size, size], [0, size]]), inverse)
        centre = square.mean(0)
        half = min(np.abs(square - centre).max() * 1.12, *centre, *(np.array(img.shape[1::-1]) - centre))
        x0, y0 = (centre - half).astype(int)
        crop, s = img[y0 : int(y0 + 2 * half), x0 : int(x0 + 2 * half)], PHOTO / (2 * half)
        y = M + HEAD + r * (PHOTO + 36)
        yc, y_face = y + PHOTO / 2, round(y + (PHOTO - FACE) / 2)
        photo = cv2.resize(crop, (PHOTO, PHOTO), interpolation=cv2.INTER_AREA)
        paste_card(c.base, photo, (x_photo, y), radius=16, shadow=0)
        paste_card(c.base, fit(aligned, FACE), (x_face, y_face), radius=16, shadow=0)
        corners = [tuple(q) for q in (square - [x0, y0]) * s + [x_photo, y]]
        c._line(corners + corners[:2], (0, 0, 0), 7, alpha=70)
        c._line(corners + corners[:2], (255, 255, 255), 3)
        p = (points - [x0, y0]) * s + [x_photo, y]
        tilt = eye_line(p, p[0][0] - 60, p[1][0] + 60)
        for i, (px, py) in enumerate(p):
            badge(c, px, py, i, 13)
        tag(c, x_photo + 12, y + 33, f'tilt {tilt}°')
        to_aligned = np.linalg.inv(np.vstack([inverse, [0, 0, 1]]))[:2]
        p = transform_points_2d(points, to_aligned) * FACE / size + [x_face, y_face]
        tilt = eye_line(p, x_face + 30, x_face + FACE - 30)
        c.points(p, color=BOX, radius=7)
        tag(c, x_face + 12, y_face + 33, f'tilt {tilt}°')
        heat(c, recognizer.get_normalized_embedding(img, points), x_emb, yc, 5)
        side = 40 if r == 0 else -40
        y_mid = y_ref + FACE / 2 - side * 1.3
        c.arrow((x_photo + PHOTO + 14, yc + side), (x_ref - 14, y_mid), color=GRAY, width=4)
        c.arrow((x_ref + FACE + 14, y_mid), (x_face - 14, yc + side), color=GRAY, width=4)
        c.arrow((x_face + FACE + 14, yc), (x_emb - 14, yc), color=GRAY, width=4)
    save(c, 'alignment')


def landmark_points():
    """The five alignment points beside the six of BlazeFace, and what each number means."""
    if not has('parse_face.jpg'):
        return
    from uniface.detection import BlazeFace, RetinaFace

    w = card_w(3)
    crop, _, _ = sq(f'{SRC}/parse_face.jpg', size=2 * w, margin=0.12)
    sets = [('5 points', 'most detectors', RetinaFace), ('6 points', 'BlazeFace', BlazeFace)]
    panels = []
    for label, note, detector in sets:
        cv = Canvas(fit(crop, w))
        for i, (x, y) in enumerate(detector(providers=CPU).detect(crop, max_num=1)[0].landmarks / 2):
            badge(cv, x, y, i)
        panels.append((cv.result(), label, note))
    c, _ = layout([(panels, 3)])
    x, col = M + 2 * (w + G), 212
    paste_card(c.base, Image.new('RGB', (w, w), (255, 255, 255)), (x, M))
    five = ['Left eye', 'Right eye', 'Nose tip', 'Left mouth corner', 'Right mouth corner', '']
    six = ['Left eye', 'Right eye', 'Nose tip', 'Mouth center', 'Left ear', 'Right ear']
    for k, head in enumerate(('5 points', 'BlazeFace')):
        text(c, x + 76 + k * col, M + 44, head, PT_SUB, 'Medium', TEXT, 'lm')
    base = ImageDraw.Draw(c.base)
    for i, pair in enumerate(zip(five, six, strict=True)):
        y, same = M + 106 + i * 64, pair[0] == pair[1]
        base.line((x + 24, y - 32, x + w - 24, y - 32), fill=LINE, width=2)
        badge(c, x + 42, y, i, 16)
        for k, name in enumerate(pair):
            text(
                c,
                x + 76 + k * col,
                y,
                name or EN_DASH,
                weight='Regular' if same else 'Medium',
                color=MUTED if same else TEXT,
                anchor='lm',
            )
    text(c, x + 2, M + w + CAPTION_GAP, 'What each number is', PT_LABEL, 'Medium', TEXT)
    save(c, 'landmark_points')


def landmark_groups():
    """The 106, 98 and 68-point layouts with one colour per part of the face and its index range."""
    if not has('parse_face.jpg'):
        return
    from uniface.constants import PIPNetWeights
    from uniface.landmark import Landmark106, PIPNet

    # per part: its colour, then for each layout the first and last index and where the first number is written
    parts = {
        'Face contour': (ACCENT, (0, 32, 0, -24), (0, 32, -20, 8), (0, 16, -20, 8)),
        'Left eyebrow': (AMBER, (43, 51, -22, -10), (33, 41, -14, -22), (17, 21, -14, -22)),
        'Right eyebrow': ((255, 122, 69), (97, 105, 0, -26), (42, 50, 4, -24), (22, 26, 4, -24)),
        'Left eye': (MATCH, (33, 42, 0, 24), (60, 67, -6, 24), (36, 41, -6, 24)),
        'Right eye': ((182, 240, 60), (87, 96, 0, 24), (68, 75, -4, 24), (42, 47, -4, 24)),
        'Nose': (VIOLET, (72, 86, 0, -24), (51, 59, -2, -24), (27, 35, -2, -24)),
        'Mouth': ((255, 105, 150), (52, 71, -24, 6), (76, 95, -24, 6), (48, 67, -24, 6)),
        'Pupils': ((255, 255, 255), None, (96, 97, 0, 0), None),
    }
    w, row = card_w(3), 38
    crop, b, _ = sq(f'{SRC}/parse_face.jpg', size=2 * w, margin=0.12)
    models = [
        ('106 points', 'Landmark106', Landmark106(providers=CPU)),
        ('98 points', 'PIPNet, WFLW', PIPNet(model_name=PIPNetWeights.WFLW_98, providers=CPU)),
        ('68 points', 'PIPNet, 300W', PIPNet(model_name=PIPNetWeights.DW300_CELEBA_68, providers=CPU)),
    ]
    photo = fit(crop, w)
    c, y0 = layout([([(photo, label, note) for label, note, _ in models], 3)], extra_h=len(parts) * row + 20)
    for k, (_, _, model) in enumerate(models):
        x = M + k * (w + G)
        pts = model.get_landmarks(crop, b) / 2 + [x, M]
        for i, (name, (color, *ranges)) in enumerate(parts.items()):
            y = y0 + 20 + i * row
            if ranges[k] is None:
                continue
            first, last, dx, dy = ranges[k]
            c.points(pts[first : last + 1], color=color, radius=4)
            c.draw.ellipse((x + 6, y - 8, x + 22, y + 8), fill=color, outline=(0, 0, 0, 60))
            text(c, x + 40, y, name, color=TEXT, anchor='lm')
            text(c, x + w - 2, y, f'{first}{EN_DASH}{last}', anchor='rm')
        for _, *ranges in parts.values():  # numbers last, so no dot covers them
            if ranges[k] and any(ranges[k][2:]):
                first, _, dx, dy = ranges[k]
                (px, py), white = pts[first], (255, 255, 255)
                c.draw.ellipse((px - 7, py - 7, px + 7, py + 7), outline=white, width=2)
                c.draw.text(
                    (px + dx, py + dy),
                    str(first),
                    font=font(21, 'Semibold'),
                    fill=white,
                    anchor='mm',
                    stroke_width=3,
                    stroke_fill=INK,
                )
    save(c, 'landmark_groups')


def mesh_depth():
    """The 468 points from the front, turned and from the side, coloured by z."""
    if not has('parse_face.jpg'):
        return
    from uniface.landmark import FaceMesh

    w = card_w(3)
    crop, b, lm = sq(f'{SRC}/parse_face.jpg', size=2 * w, margin=0.12)
    pts = FaceMesh(providers=CPU).predict(crop, bboxes=[b], keypoints=[lm])[0].landmarks / 2
    depth = (pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2])
    near, far = np.array([255, 190, 40]), np.array([70, 60, 190])
    middle = (pts.min(0) + pts.max(0)) / 2
    panels = []
    for label, note, turn in (('Front', 'x and y', 0), ('Turned', '45°', 45), ('Side', 'z and y', 90)):
        cv = Canvas(fit(crop, w) if turn == 0 else Image.new('RGB', (w, w), (255, 255, 255)))
        a = np.radians(turn)
        q = pts - middle
        x = q[:, 0] * np.cos(a) + q[:, 2] * np.sin(a) + (middle[0] if turn == 0 else w / 2)
        for i in np.argsort(-depth):  # far points first, near ones over them
            color = tuple(int(v) for v in near + (far - near) * depth[i])
            cv.points([(x[i], pts[i, 1])], color=color, radius=3.4, ring=turn == 0)
        if turn == 90:
            text(cv, 24, w - 72, 'camera')
            cv.arrow((112, w - 32), (24, w - 32), color=GRAY, width=4)
        panels.append((cv.result(), label, note))
    c, y = layout([(panels, 3)], extra_h=70)
    bar = near + (far - near) * np.linspace(0, 1, FIG_W - 2 * M)[:, None]
    c.base.paste(Image.fromarray(np.repeat(bar[None].astype(np.uint8), 14, 0)), (M, round(y) + 14))
    text(c, M + 2, y + 40, 'smaller z, closer to the camera')
    text(c, FIG_W - M - 2, y + 40, 'larger z, farther away', anchor='ra')
    save(c, 'mesh_depth')


def tracking():
    """ByteTrack on four frames: a covered face keeps its ID through a low-score box."""
    from uniface.detection import SCRFD
    from uniface.tracking import BYTETracker

    names = [f'track_{i}.jpg' for i in range(1, 5)]
    if not has(*names):
        return
    detector, tracker = SCRFD(confidence_threshold=0.1, providers=CPU), BYTETracker()
    frames = []
    for name in names:
        img = cv2.imread(f'{SRC}/{name}')
        dets = np.array([[*f.bbox, f.confidence] for f in detector.detect(img)])
        # tracks come back smoothed by the Kalman filter, so pair each with its nearest detection
        ids = {int(np.abs(dets[:, :4] - t[:4]).sum(1).argmin()): int(t[4]) for t in tracker.update(dets)}
        frames.append((img, dets, ids))
    img, dets, ids = frames[2]
    focus = next(i for j, i in ids.items() if dets[j, 4] < tracker.track_thresh)

    PAD, TILE, STEP, WHITE = 36, 100, 114, (255, 255, 255)
    left, right, gap = M + PAD, FIG_W - M - PAD, 20
    w = (right - left - 3 * gap) // 4
    x0, y0, x1, y1 = 170, 60, 880, 612  # the part of the frame around the face to follow
    h = round(w * (y1 - y0) / (x1 - x0))
    h_top, h_low = 104 + h + 74, 104 + 2 * 226 + 200
    c = Canvas(Image.new('RGB', (FIG_W, 2 * M + h_top + G + h_low), CANVAS))
    panel(c, M, h_top, f'Follow ID {focus}', 'four frames of one video, a hand covers this face in the third')
    for k, (img, dets, ids) in enumerate(frames):
        x, y = left + k * (w + gap), M + 104
        im = Canvas(img[y0:y1, x0:x1].copy(), px=px_for(x1 - x0, w))
        for j, i in sorted(ids.items(), key=lambda v: v[1] == focus):
            b = dets[j, :4] - [x0, y0, x0, y0]
            if b[0] < 0 or b[2] > im.size[0] or b[3] > im.size[1]:
                continue
            color = BOX if i == focus else WHITE
            im.corner_box(b, color=color, width=im.px * (2.6 if i == focus else 1.2))
            if i == focus:
                im.chip(f'ID {i}', (b[0], b[1] - im.px * 3), color=color, size=im.px * 11)
        score = next(dets[j, 4] for j, i in ids.items() if i == focus)
        if k == 2:  # tie this frame to the panel below
            box_ = (x - 6, y - 6, x + w + 5, y + h + 5)
            ImageDraw.Draw(c.base).rounded_rectangle(box_, 19, outline=BOX, width=5)
            tip = M + h_top + G - 14
            c.draw.polygon([(x + w / 2, tip), (x + w / 2 - 22, tip + 24), (x + w / 2 + 22, tip + 24)], fill=WHITE)
        paste_card(c.base, fit(im.result(), w), (x, y), radius=14, shadow=0)
        state = ('clear', 'partly covered', 'covered', 'clear again')[k]
        text(c, x + 2, y + h + 34, state, color=TEXT, anchor='lm')
        pill(c.draw, f'{score:.2f}', (x + w, y + h + 17), MATCH if score >= tracker.track_thresh else REJECT)

    y = M + h_top + G
    img, dets, ids = frames[2]
    panel(c, y, h_low, 'Inside the third frame', 'each box looks for its track, a face followed over time')
    order = np.argsort(-dets[:, 4])
    rounds = [
        ('1. Strong boxes first', 'score 0.5 or more', [j for j in order if dets[j, 4] >= tracker.track_thresh]),
        ('2. Then weak boxes', 'score 0.1 to 0.5', [j for j in order if dets[j, 4] < tracker.track_thresh]),
    ]
    x_tile = left + 330
    x_out = x_tile + 7 * STEP + 90
    for r, (head, sub, members) in enumerate(rounds):
        top = y + 104 + r * 226
        box(c, left, top, right, top + 206)
        text(c, left + 26, top + 70, head, PT_LABEL, 'Medium', TEXT)
        text(c, left + 26, top + 110, sub)
        for k, j in enumerate(members):
            b, x, i = dets[j, :4], x_tile + k * STEP, ids.get(int(j))
            centre, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]).max() * 0.62
            a, d = np.maximum(centre - half, 0).astype(int)
            face = cv2.resize(img[d : int(d + 2 * half), a : int(a + 2 * half)], (TILE, TILE))
            paste_card(c.base, face, (x, top + 20), radius=12, shadow=0)
            outline = BOX if i == focus else LINE
            ImageDraw.Draw(c.base).rounded_rectangle(
                (x - 3, top + 17, x + TILE + 2, top + 22 + TILE), 15, outline=outline, width=5
            )
            text(c, x + TILE / 2, top + TILE + 42, f'{dets[j, 4]:.2f}', anchor='mm')
            label, color = (f'ID {i}', TEXT) if i else ('no track', MUTED)
            text(c, x + TILE / 2, top + TILE + 74, label, PT_SUB, 'Medium', color, 'mm')
        c.arrow((x_tile + len(members) * STEP + 16, top + 102), (x_out - 20, top + 102), color=GRAY, width=4)
        matched = [ids[int(j)] for j in members if int(j) in ids]
        head, sub = (f'{len(matched)} tracks', 'keep their IDs') if r == 0 else (f'ID {matched[0]}', 'is not lost')
        text(c, x_out, top + 84, head, PT_LABEL, 'Medium', TEXT if r == 0 else tint(MATCH)[1], 'lm')
        text(c, x_out, top + 121, sub, anchor='lm')
    top = y + 104 + 2 * 226 + 14
    text(c, left, top + 10, 'When there is no match', PT_SUB, 'Medium', TEXT, 'lm')
    third = (right - left - 2 * 24) / 3
    for k, (head, sub) in enumerate(
        (
            ('Strong box', 'starts a new track'),
            ('Weak box', 'is dropped'),
            ('Track', f'is lost, can return for {tracker.buffer_size} frames'),
        )
    ):
        x = left + k * (third + 24)
        box(c, x, top + 38, x + third, top + 146)
        text(c, x + third / 2, top + 74, head, anchor='mm')
        text(c, x + third / 2, top + 108, sub, PT_SUB, 'Medium', TEXT, 'mm')
    save(c, 'tracking')


if __name__ == '__main__':
    print(f'building {OUT} from {SRC}')
    only = set(sys.argv[2:])  # optional figure-function names, to rebuild a few
    for fn in (
        detection,
        landmarks,
        mesh,
        parsing,
        segmentation,
        matting,
        lambda: pose_or_gaze('headpose'),
        lambda: pose_or_gaze('gaze'),
        demography,
        emotion,
        face_states,
        quality,
        spoofing,
        anonymization,
        verification,
        vector_store,
        image_axes,
        bbox_format,
        alignment,
        landmark_points,
        landmark_groups,
        mesh_depth,
        tracking,
        extras,
    ):
        if only and getattr(fn, '__name__', '') not in only:
            continue
        try:
            fn()
        except Exception as e:
            print(f'  FAILED {getattr(fn, "__name__", "lambda")}: {type(e).__name__}: {str(e)[:90]}')
    print(f'\n{len(os.listdir(OUT))} figures in {OUT}')
