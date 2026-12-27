# Copyright 2025-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""UniFace demo for Hugging Face Spaces.

Every photo task in TASKS is a model and a function. The function takes a BGR image and the detected faces, and
returns the image to show and one (caption, JSON values) pair per face.
"""

from datetime import date
from functools import cache, partial
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock

import cv2
import gradio as gr
import numpy as np

import uniface
from uniface import (
    SCRFD,
    ArcFace,
    BlurFace,
    EDifFIQA,
    FaceAttribNet,
    FaceMesh,
    FairFace,
    HeadPose,
    Landmark106,
    MiniFASNet,
    MobileGaze,
    MODNet,
    SegFormer,
    XSeg,
)
from uniface.constants import SCRFDWeights, SegFormerWeights
from uniface.draw import (
    FACE_PARSING_LABELS,
    draw_detections,
    draw_gaze,
    draw_head_pose,
    draw_landmarks,
    draw_mesh,
    draw_text_label,
    vis_parsing_maps,
)

ASSETS = Path(__file__).parent / 'assets'
LOGO = (ASSETS / 'logo.svg').read_text()  # its text is drawn in the color of the page's text
# A folder that outlives restarts, like a mounted bucket. Each day gets images/ for the uploaded photos and
# results/ for their results. Without it nothing is kept and the info box does not mention it
UPLOADS = os.environ.get('UNIFACE_UPLOADS')
PHOTOS_NOTE = """
<p>Uploaded photos may be kept for a while to check the results, then deleted. Examples are not saved.</p>
"""
ABOUT = f"""
<button type="button" aria-label="About this demo">i</button>
<div><section>
<strong>About this demo</strong>
<p>UniFace is an open-source Python library for face detection, recognition, landmarks, parsing, gaze and more. This demo
uses its smaller models to stay fast on a shared CPU.
<a href="https://yakhyo.github.io/uniface/models" target="_blank" rel="noopener">Larger, more accurate models</a> are
available in the library.</p>
{PHOTOS_NOTE if UPLOADS else ''}
<p><a href="https://yakhyo.github.io/uniface/" target="_blank" rel="noopener">UniFace docs</a> ·
<a href="https://github.com/yakhyo/uniface" target="_blank" rel="noopener">UniFace on GitHub</a></p>
</section></div>
"""
ORANGE = (12, 88, 234)  # BGR, the color of Gradio's selected tab
MATCH = 0.4  # similarity above this counts as the same person
CLOTH = FACE_PARSING_LABELS.index('cloth')

# The dark background of the docs page that embeds this app, and a darker grey for the line with the models
THEME = gr.themes.Default().set(body_background_fill_dark='#1b1b1f', block_info_text_color='*neutral_600')

# Gradio has no switch, so the Dark checkbox is drawn as one.
# The top row is hidden inside the docs page, which has its own logo, theme switch and note about photos.
# Without the caption rule, long gallery captions are cut off.
CSS = """
#top { align-items: center }
#dark .block { padding: 4px 0; border: 0; background: none }
#logo .html-container, #about .html-container { padding: 0; overflow: visible }
#logo h2 { display: flex; align-items: center; gap: 10px; margin: 0 }
#logo a { display: flex; color: inherit }
#logo h2 svg { width: auto; height: 42px }
#logo small { font-size: var(--text-lg); font-weight: 400; opacity: .7 }
#about { position: relative; flex: none; width: auto; min-width: 0 !important; overflow: visible !important }
#about button { display: block; position: relative; width: 18px; height: 18px; border: 1px solid currentColor; border-radius: 50%; font-size: 11px; line-height: 1;
    color: var(--block-info-text-color) }
#about button::after { content: ''; position: absolute; inset: -8px }  /* easier to tap */
#about button + div { display: none; position: absolute; z-index: 100; top: 100%; right: 0; padding-top: 8px }
#about:is(:hover, :focus-within) button + div { display: block }
#about section { width: min(290px, 80vw); padding: 12px 14px; border: 1px solid var(--border-color-primary); border-radius: 8px;
    background: var(--background-fill-primary); box-shadow: var(--shadow-drop-lg); font-size: var(--text-sm) }
#about p { margin: 8px 0 0 }
#about a { color: var(--link-text-color); text-decoration: underline }
#dark span { position: absolute; clip-path: inset(50%) }
#dark input { width: 40px; height: 22px; padding: 1px; border: 1px solid #a1a1aa80; border-radius: 11px; background: #a1a1aa30 }
#dark input::before { content: ''; display: block; width: 18px; height: 18px; border-radius: 50%;
    background: white url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2352525b' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M6.3 17.7l-1.4 1.4M19.1 4.9l-1.4 1.4'/%3E%3C/svg%3E") center / 11px no-repeat }
#dark input:checked::before { margin-left: 18px; background-color: black; background-size: 10px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white' stroke='white' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/%3E%3C/svg%3E") }
.in-docs #top { display: none }
@media (max-width: 800px) {
    fieldset { --checkbox-label-padding: 4px 8px; --checkbox-label-text-size: 13px; --checkbox-label-gap: 6px }
    .tab-container button { padding-inline: 4px !important; font-size: 13px !important }
    .photo { height: 260px !important }
}
html:has(body.dark) { color-scheme: dark }
.caption-label { max-width: 100% !important; white-space: normal !important }
"""

# The docs page that embeds this app sends its theme, so its switch replaces the one here
# The styles make room for the Hugging Face badge. They are here because Gradio changes rules for body inside @media in CSS
HEAD = """
<style>
@media (min-width: 801px) { body:has(#huggingface-space-header) #about { margin-right: 256px !important } }
@media (max-width: 800px) { body:has(#huggingface-space-header) #top { margin-top: 48px } }
</style>
<script>
window.addEventListener('message', ({ data }) => {
  if (!['dark', 'light'].includes(data?.unifaceTheme)) return
  document.body.classList.toggle('dark', data.unifaceTheme === 'dark')
  document.documentElement.classList.add('in-docs')
})
if (window.parent !== window) window.parent.postMessage('uniface-ready', '*')
</script>
"""

COMPARE = 'Compare two faces'
PARSING = 'Face parsing'
CUT_OUT = 'Remove background'
GALLERY = {
    'label': 'Faces',
    'columns': 2,
    'fit_columns': False,
    'object_fit': 'cover',
    'buttons': ['download', 'download_all', 'fullscreen'],  # no 'share', it posts the photo to Hugging Face
}


@cache
def model(cls, **options):
    return cls(**options)


def detector():
    return model(SCRFD, model_name=SCRFDWeights.SCRFD_2_5G_KPS)


def name_of(cls):
    """The name to show for a model, with its size when that is not the default one."""
    return {SCRFD: 'SCRFD 2.5G', SegFormer: 'SegFormer B1'}.get(cls, cls.__name__)


def region(image, bbox, sides=0.0, top=0.0):
    """Corners of a face box, grown by a share of its size and kept inside the image."""
    x1, y1, x2, y2 = bbox
    dx, dy, dtop = (x2 - x1) * sides, (y2 - y1) * sides, (y2 - y1) * top
    height, width = image.shape[:2]
    return max(int(x1 - dx), 0), max(int(y1 - dtop), 0), min(int(x2 + dx), width), min(int(y2 + dy), height)


def crop(image, bbox, sides=0.0, top=0.0):
    x1, y1, x2, y2 = region(image, bbox, sides, top)
    return image[y1:y2, x1:x2]


def find_faces(bgr):
    """Detected faces from left to right, without boxes that lie outside the image."""
    faces = [face for face in detector().detect(bgr) if crop(bgr, face.bbox).size]
    return sorted(faces, key=lambda face: face.bbox[0])


def with_boxes(bgr, faces):
    out = bgr.copy()
    draw_detections(image=out, faces=faces, vis_threshold=0)
    return out


def detection(bgr, faces):
    notes = [(f'{face.confidence:.0%}', {'landmarks': face.landmarks.round(1).tolist()}) for face in faces]
    return with_boxes(bgr, faces), notes


def landmarks(bgr, faces):
    out, notes = bgr.copy(), []
    for face in faces:
        points = model(Landmark106).get_landmarks(bgr, face.bbox)
        draw_landmarks(out, points)
        notes.append((f'{len(points)} points', {'landmarks': points.round(1).tolist()}))
    return out, notes


def face_mesh(bgr, faces):
    out, notes = bgr.copy(), []
    for mesh in model(FaceMesh).predict(bgr, faces):
        draw_mesh(out, mesh.landmarks)
        values = {'score': float(mesh.score), 'landmarks': mesh.landmarks.round(1).tolist()}
        notes.append((f'{len(mesh.landmarks)} points', values))
    return out, notes


def anti_spoofing(bgr, faces):
    notes = []
    for face in faces:
        result = model(MiniFASNet).predict(bgr, face.bbox)
        label = 'Real' if result.is_real else 'Fake'
        notes.append((f'{label}, {result.confidence:.0%}', {'label': label, 'score': float(result.confidence)}))
    return with_boxes(bgr, faces), notes


def photo_quality(bgr, faces):
    scores = [float(model(EDifFIQA).predict(bgr, face.landmarks).score) for face in faces]
    return with_boxes(bgr, faces), [(f'Quality {score:.2f}', {'quality': score}) for score in scores]


def age_and_gender(bgr, faces):
    notes = []
    for face in faces:
        model(FairFace).predict(bgr, face)
        notes.append((f'{face.sex}, {face.age_group}', {'gender': face.sex, 'age_group': face.age_group}))
    return with_boxes(bgr, faces), notes


def face_states(bgr, faces):
    notes = []
    for face in faces:
        state = model(FaceAttribNet).predict(bgr, face)
        found = [name for name in ('eyeglasses', 'sunglasses', 'mask') if getattr(state, name) > 0.5]
        if 'sunglasses' not in found:
            # One open eye is enough: in a side view the other one is hidden
            eyes_open = max(state.left_eye_open, state.right_eye_open) > 0.5
            found.insert(0, 'eyes open' if eyes_open else 'eyes closed')
        values = {name: float(value) for name, value in state.as_dict().items()}
        notes.append((', '.join(found).capitalize(), values))
    return with_boxes(bgr, faces), notes


def gaze(bgr, faces):
    out, notes = bgr.copy(), []
    for face in faces:
        result = model(MobileGaze).estimate(crop(bgr, face.bbox))
        draw_gaze(out, face.bbox, result.pitch, result.yaw, landmarks=face.landmarks, draw_angles=False)
        pitch, yaw = float(np.degrees(result.pitch)), float(np.degrees(result.yaw))
        notes.append((f'Pitch {round(pitch)}°, yaw {round(yaw)}°', {'pitch': pitch, 'yaw': yaw}))
    return out, notes


def head_pose(bgr, faces):
    out, notes = bgr.copy(), []
    for face in faces:
        pose = model(HeadPose).estimate(crop(bgr, face.bbox))
        angles = {name: float(getattr(pose, name)) for name in ('pitch', 'yaw', 'roll')}
        draw_head_pose(out, face.bbox, **angles, draw_angles=False)
        notes.append((', '.join(f'{name} {round(value)}°' for name, value in angles.items()).capitalize(), angles))
    return out, notes


def outline(mask, offset=(0, 0)):
    """Outer edge of each piece of a mask as a list of points. Pieces under 1% of the mask are noise and are left out."""
    edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
    edges = [edge for edge in edges if cv2.contourArea(edge) > mask.sum() * 0.01]
    return [cv2.approxPolyDP(edge, 0.002 * cv2.arcLength(edge, True), True)[:, 0].tolist() for edge in edges]


def face_parsing(bgr, faces):
    labels, notes = np.zeros(bgr.shape[:2], np.uint8), []
    for face in faces:
        x1, y1, x2, y2 = region(bgr, face.bbox, sides=0.6, top=0.7)  # wide enough for long hair
        mask = model(SegFormer, model_name=SegFormerWeights.B1).parse(bgr[y1:y2, x1:x2])
        mask[mask == CLOTH] = 0
        np.copyto(labels[y1:y2, x1:x2], mask.astype(np.uint8), where=mask > 0)
        polygons = {
            FACE_PARSING_LABELS[i]: outline((mask == i).astype(np.uint8), (x1, y1)) for i in np.unique(mask[mask > 0])
        }
        notes.append(('', {'polygons': polygons}))
    return np.where(labels[..., None] > 0, vis_parsing_maps(bgr, labels), bgr), notes


def occluded_face(bgr, faces):
    """Marks only the part of each face that nothing covers."""
    labels, notes = np.zeros(bgr.shape[:2], np.uint8), []
    for face in faces:
        mask = (model(XSeg).parse(bgr, landmarks=face.landmarks) > 0.5).astype(np.uint8)
        labels |= mask  # 1 is the skin label, so it gets the same color as in face parsing
        notes.append(('', {'polygons': {'face': outline(mask)}}))
    return np.where(labels[..., None] > 0, vis_parsing_maps(bgr, labels), bgr), notes


def remove_background(bgr):
    """The only task without faces. Returns the cut-out and the outline of the person."""
    alpha = (model(MODNet).predict(bgr) * 255).clip(0, 255).astype(np.uint8)
    return np.dstack((bgr, alpha)), {'person': outline((alpha > 127).astype(np.uint8))}


def anonymize(bgr, faces, method):
    return model(BlurFace, method=method).anonymize(bgr, faces), [('', {'method': method}) for _ in faces]


FIND_FACES = {
    'Detection': (SCRFD, detection),
    '106 landmarks': (Landmark106, landmarks),
    'Face mesh': (FaceMesh, face_mesh),
}
IDENTIFY = {'Anti-spoofing': (MiniFASNet, anti_spoofing), 'Photo quality': (EDifFIQA, photo_quality)}
ATTRIBUTES = {
    'Age and gender': (FairFace, age_and_gender),
    'Glasses, mask, eyes': (FaceAttribNet, face_states),
    'Gaze': (MobileGaze, gaze),
    'Head pose': (HeadPose, head_pose),
}
SEGMENT = {PARSING: (SegFormer, face_parsing), 'Occluded face': (XSeg, occluded_face)}
PRIVACY = {
    'Pixelate': (SCRFD, partial(anonymize, method='pixelate')),
    'Blur': (SCRFD, partial(anonymize, method='gaussian')),
    'Elliptical blur': (SCRFD, partial(anonymize, method='elliptical')),
    'Black out': (SCRFD, partial(anonymize, method='blackout')),
}
TASKS = FIND_FACES | IDENTIFY | ATTRIBUTES | SEGMENT | PRIVACY


def to_json(data):
    """Indented JSON with short decimals, and each box or point on one line."""
    data = json.loads(json.dumps(data), parse_float=lambda number: round(float(number), 3))
    return re.sub(r'\[\s+([^][{}]+?)\s+\]', lambda m: f'[{" ".join(m[1].split())}]', json.dumps(data, indent=2))


def digest(photo):
    """Name of a photo's files, made from its pixels, so the same photo is stored once."""
    return hashlib.sha256(photo.tobytes()).hexdigest()[:32]


# Example photos are never stored. They are read the way Gradio reads a photo, so the names match
READ = gr.Image(type='numpy', render=False).preprocess
SAMPLES = {digest(READ(gr.Image.data_model(path=str(path)))) for path in ASSETS.glob('*.jpg')} if UPLOADS else set()
POINTS = ('landmarks', 'polygons')  # not stored
WRITING = Lock()  # two tasks can finish for one photo at the same moment


def folder(kind):
    """Today's folder for 'images' or 'results'."""
    path = Path(UPLOADS, str(date.today()), kind)
    path.mkdir(parents=True, exist_ok=True)
    return path


def summary(task, data):
    """A result without its lists of points. Face parsing keeps the names of its regions."""
    faces = []
    for face in data.get('faces', []):
        regions = {'regions': list(face['polygons'])} if task == PARSING else {}
        faces.append({key: value for key, value in face.items() if key not in POINTS} | regions)
    result = {key: value for key, value in data.items() if key not in POINTS}
    return result | {'faces': faces} if 'faces' in data else result


def record(name, task, result, other=None):
    """Add one task's result to today's results file of a photo. Example photos are skipped."""
    if name in SAMPLES:
        return
    try:
        path = folder('results') / f'{name}.json'
        with WRITING:
            try:
                results = json.loads(path.read_text())
            except (FileNotFoundError, ValueError):  # no file yet, or one cut short by a restart
                results = {}
            if other:  # a comparison depends on the other photo, so one is kept for each
                result = results.get(task, {}) | {other: result}
            path.write_text(to_json(results | {task: result}))
    except (OSError, ValueError) as error:  # storage problems must not break the page
        print(f'Results of {name} were not saved: {error}')


def record_pair(photo_a, photo_b, verdict, similarity=None):
    """Write a comparison into the results of both photos, under the name of the other one."""
    if not UPLOADS:
        return
    a, b = digest(photo_a), digest(photo_b)
    if {a, b} & SAMPLES:  # an example pair replaces one photo at a time
        return
    for name, other, position in ((a, b, 'first'), (b, a, 'second')):
        result = {'model': name_of(ArcFace), 'photo': position, 'similarity': similarity, 'verdict': verdict}
        record(name, COMPARE, result, other)


def report(task, photo, data):
    """The JSON to show. A short form of it goes to the photo's results file."""
    if UPLOADS:
        record(digest(photo), task, summary(task, data))
    return to_json(data)


def run(task, photo):
    """Run one photo task. Returns the result image, the face gallery and the JSON."""
    if photo is None or task not in (*TASKS, CUT_OUT):
        return None, None, None

    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    cls, draw = TASKS.get(task, (MODNet, None))
    data = {'model': name_of(cls), 'image': {'width': bgr.shape[1], 'height': bgr.shape[0]}}
    if task == CUT_OUT:
        out, data['polygons'] = remove_background(bgr)
        return cv2.cvtColor(out, cv2.COLOR_BGRA2RGBA), [], report(task, photo, data)

    faces = find_faces(bgr)
    gallery, data['faces'] = [], []
    if not faces:
        gr.Info('No faces found. Try a photo where the faces are larger or better lit.')
        return photo, [], report(task, photo, data)

    out, notes = draw(bgr, faces)
    listed = task not in SEGMENT | PRIVACY  # their tabs show no gallery and no numbers on the faces
    for i, (face, (caption, values)) in enumerate(zip(faces, notes, strict=True), 1):
        if listed and len(faces) > 1:
            draw_text_label(out, str(i), int(face.bbox[0]), int(face.bbox[1]), bg_color=ORANGE)
            caption = f'Face {i}: {caption}'
        if listed:
            gallery.append((crop(photo, face.bbox, sides=0.2, top=0.2), caption))
        box = face.bbox.round().astype(int).tolist()
        data['faces'].append({'face': i, 'box': box, 'confidence': float(face.confidence), **values})
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), gallery, report(task, photo, data)


def compare(photo_a, photo_b):
    """Compare the largest face in each photo."""
    if photo_a is None or photo_b is None:
        return '', None

    crops, embeddings = [], []
    for name, photo in (('first', photo_a), ('second', photo_b)):
        bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
        faces = detector().detect(bgr, max_num=1)
        if not faces:
            verdict = f'No face found in the {name} photo.'
            record_pair(photo_a, photo_b, verdict)
            return verdict, None
        embeddings.append(model(ArcFace).get_normalized_embedding(bgr, faces[0].landmarks))
        crops.append(crop(photo, faces[0].bbox, sides=0.2, top=0.2))

    similarity = float(uniface.compute_similarity(*embeddings))
    verdict = 'Same person' if similarity > MATCH else 'Different people'
    record_pair(photo_a, photo_b, verdict, similarity)
    return f'### {verdict}\nSimilarity {similarity:.2f}. Above {MATCH} counts as the same person.', crops


def keep_photo(photo):
    """Store an uploaded photo."""
    if photo is None or (name := digest(photo)) in SAMPLES:
        return
    path = folder('images') / f'{name}.jpg'
    cv2.imwrite(str(path), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def keep_uploads(photo):
    """Covers files, the camera and pasted photos. Examples are not uploads, and `input` would also fire on removal."""
    if UPLOADS:
        photo.upload(keep_photo, photo, show_progress='hidden')


TO_RESULT = """() => { if (innerWidth <= 800)
    [...document.querySelectorAll('.result')].find((e) => e.offsetParent)?.scrollIntoView({behavior: 'smooth', block: 'center'}) }"""


def fill(opened, photo, sample):
    """Show the visitor's own photo in the view that opens, or an example when there is none."""
    opened(None, photo, photo, js='(photo) => window.myPhoto ?? photo', show_progress='hidden').then(
        lambda current: examples(sample)[0] if current is None else gr.skip(), photo, photo, show_progress='hidden'
    )


def examples(*names):
    return [str(ASSETS / f'{name}.jpg') for name in names]


def models_used(task):
    """The models behind an option, in the order they run."""
    cls = {COMPARE: ArcFace, CUT_OUT: MODNet}.get(task) or TASKS[task][0]
    used = [cls] if cls in (SCRFD, MODNet) else [SCRFD, cls]
    return f'{"Models" if len(used) > 1 else "Model"}: {" + ".join(map(name_of, used))}'


def choices(names):
    first = next(iter(names))
    task = gr.Radio(list(names), value=first, info=models_used(first), show_label=False, container=False)
    task.change(lambda choice: gr.update(info=models_used(choice)), task, task, show_progress='hidden')
    return task


def show_for(task, option, view, other):
    """Show view while the option is selected, and other for the rest of the options."""
    task.change(
        lambda choice: (gr.update(visible=choice == option), gr.update(visible=choice != option)),
        task,
        [view, other],
        show_progress='hidden',
    )


def photo_view(task, samples, own_samples=None, show_faces=True):
    """A photo on the left and its result on the right, updated when the photo or the task changes.

    own_samples is an (option, samples) pair for an option that needs different photos than the rest.
    """
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label='Photo', type='numpy', height=400, elem_classes='photo')
            photo.upload(None, photo, None, js='(photo) => { window.myPhoto = photo }')
            photo.upload(None, None, None, js=TO_RESULT)
            photo.clear(None, None, None, js='() => { window.myPhoto = null }')
            keep_uploads(photo)
            option, photos = own_samples or (None, None)
            with gr.Column(visible=task.value != option) as shared_view:
                gr.Examples(samples, photo, label='Examples').dataset.click(None, None, None, js=TO_RESULT)
            if option:
                with gr.Column(visible=task.value == option) as own_view:
                    gr.Examples(photos, photo, label='Examples').dataset.click(None, None, None, js=TO_RESULT)
                show_for(task, option, own_view, shared_view)
        with gr.Column():
            result = gr.Image(label='Result', height=400, elem_classes='result', buttons=['download', 'fullscreen'])
            with gr.Row(equal_height=True):
                faces = gr.Gallery(**GALLERY, height=264, visible=show_faces, min_width=240)
                data = gr.Code(
                    label='JSON',
                    language='json',
                    lines=13,
                    max_lines=13,
                    interactive=False,
                    show_line_numbers=False,
                    min_width=240,
                )
    gr.on([photo.change, task.change], run, [task, photo], [result, faces, data], trigger_mode='always_last')
    return photo


# Gradio's own copies of uploaded photos are deleted after an hour
with gr.Blocks(title='UniFace', fill_width=True, delete_cache=(3600, 3600)) as demo:
    with gr.Row(elem_id='top'):
        logo = f'<a href="https://github.com/yakhyo" target="_blank" rel="noopener" title="GitHub">{LOGO}</a>'
        gr.HTML(f'<h2>{logo} <small>{uniface.__version__}</small></h2>', elem_id='logo', apply_default_css=False)
        with gr.Column(scale=0, min_width=40, elem_id='dark'):
            dark = gr.Checkbox(label='Dark', container=False)
        gr.HTML(ABOUT, elem_id='about', apply_default_css=False)
        dark.input(None, dark, js="(on) => { document.body.classList.toggle('dark', on) }")
        demo.load(None, None, dark, js="() => document.body.classList.contains('dark')")

    with gr.Tab('Find faces') as find_tab:
        # Landmarks and mesh need one large face with nothing in front of it
        first_photo = photo_view(
            choices(FIND_FACES),
            examples('portrait', 'face', 'studio'),
            own_samples=('Detection', examples('group', 'crowd', 'portrait')),
        )
        # Open with a result instead of an empty page
        demo.load(lambda: examples('group')[0], None, first_photo)
        fill(find_tab.select, first_photo, 'group')

    with gr.Tab('Identify') as identify_tab:
        identify_task = choices([COMPARE, *IDENTIFY])
        with gr.Column() as compare_view:
            with gr.Row():
                first = gr.Image(label='First photo', type='numpy', height=310, min_width=140)
                second = gr.Image(label='Second photo', type='numpy', height=310, min_width=140)
                keep_uploads(first)
                keep_uploads(second)
                with gr.Column():
                    verdict = gr.Markdown()
                    pair = gr.Gallery(**GALLERY, height=230)
            gr.Examples(
                [
                    examples('einstein_1921', 'einstein_1947'),
                    examples('bohr_1910', 'bohr_1935'),
                    examples('bohr_1910', 'einstein_1921'),
                ],
                [first, second],
                label='Examples',
            )
            gr.on([first.change, second.change], compare, [first, second], [verdict, pair], trigger_mode='always_last')
        with gr.Column(visible=False) as check_view:
            check_photo = photo_view(identify_task, examples('live', 'print', 'screen', 'portrait', 'profile'))
        show_for(identify_task, COMPARE, compare_view, check_view)
        fill(identify_task.change, check_photo, 'live')
        identify_tab.select(
            lambda a, b: examples('einstein_1921', 'einstein_1947')
            if a is None and b is None
            else (gr.skip(), gr.skip()),
            [first, second],
            [first, second],
            show_progress='hidden',
        )

    with gr.Tab('Attributes') as attributes_tab:
        attributes_photo = photo_view(
            choices(ATTRIBUTES),
            examples('smile', 'senior', 'glasses', 'mask', 'eyes_closed', 'profile'),
            own_samples=('Gaze', examples('look_right', 'look_left', 'senior', 'profile')),
        )
        fill(attributes_tab.select, attributes_photo, 'smile')

    with gr.Tab('Segment') as segment_tab:
        segment_photo = photo_view(
            choices([*SEGMENT, CUT_OUT]),
            examples('face', 'hair', 'smile', 'adult'),
            own_samples=('Occluded face', examples('mask', 'hand', 'scarf', 'glasses')),
            show_faces=False,
        )
        fill(segment_tab.select, segment_photo, 'face')

    with gr.Tab('Privacy') as privacy_tab:
        privacy_photo = photo_view(choices(PRIVACY), examples('team', 'group', 'smile'), show_faces=False)
        fill(privacy_tab.select, privacy_photo, 'team')

if __name__ == '__main__':
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=[])
