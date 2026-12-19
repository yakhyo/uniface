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
from PIL import Image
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
        extras,
    ):
        if only and getattr(fn, '__name__', '') not in only:
            continue
        try:
            fn()
        except Exception as e:
            print(f'  FAILED {getattr(fn, "__name__", "lambda")}: {type(e).__name__}: {str(e)[:90]}')
    print(f'\n{len(os.listdir(OUT))} figures in {OUT}')
