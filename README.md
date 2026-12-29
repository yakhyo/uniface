<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-light.svg" width="360" alt="UniFace">
  </picture>
</p>

<p align="center"><b>A Unified Face Analysis Library for Python</b></p>

<p align="center">
  <b>English</b> · <a href="https://github.com/yakhyo/uniface/blob/main/README.zh-CN.md">简体中文</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.ko.md">한국어</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.uz.md">Oʻzbekcha</a>
</p>

<div align="center">

[![PyPI Version](https://img.shields.io/pypi/v/uniface.svg?label=Version)](https://pypi.org/project/uniface/)
[![Python Version](https://img.shields.io/badge/Python-3.11%E2%80%933.14-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Build Status](https://github.com/yakhyo/uniface/actions/workflows/ci.yml/badge.svg)](https://github.com/yakhyo/uniface/actions)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/uniface?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=Downloads)](https://pepy.tech/projects/uniface)
[![Kaggle Badge](https://img.shields.io/badge/Notebooks-Kaggle?label=Kaggle&color=blue)](https://www.kaggle.com/yakhyokhuja/code)
[![Hugging Face Spaces](https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Spaces-blue)](https://huggingface.co/spaces/yakhyo/uniface)

</div>

<p align="center">
  UniFace is a Python library for face detection, recognition,<br>
  tracking, landmarks, face mesh, parsing, gaze, attributes, anti-spoofing and more.
</p>

<p align="center">
  <a href="https://yakhyo.github.io/uniface/quickstart/"><img src="https://img.shields.io/badge/Get%20Started-1f6feb?style=for-the-badge&logoColor=white" alt="Get Started"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/models/"><img src="https://img.shields.io/badge/Model%20Zoo-30363d?style=for-the-badge&logoColor=white" alt="Model Zoo"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/notebooks/"><img src="https://img.shields.io/badge/Notebooks-30363d?style=for-the-badge&logo=jupyter&logoColor=white" alt="Notebooks"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/"><img src="https://img.shields.io/badge/Full%20Docs-30363d?style=for-the-badge&logoColor=white" alt="Full Docs"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.avif" width="100%" alt="UniFace running face detection, landmarks, face mesh, tracking, recognition, attributes, head pose, face parsing and anonymization on video">
  <br>
  <sub>UniFace results drawn frame by frame.</sub>
</p>

Choose one runtime for your environment.

```bash
pip install "uniface[cpu]"          # CPU and Apple Silicon
```

```bash
pip install "uniface[gpu]"          # NVIDIA CUDA
```

### A first script

Save a photo as `photo.jpg` in your working directory. `FaceAnalyzer` uses RetinaFace to detect faces
and EdgeFace to extract embeddings by default. This example adds FairFace for attribute predictions.

```python
import cv2
from uniface import FaceAnalyzer, FairFace

image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")

analyzer = FaceAnalyzer(predictors=[FairFace()])
faces = analyzer.analyze(image)
for face in faces:
    shape = face.embedding.shape if face.embedding is not None else None
    print(face.bbox, face.sex, face.age_group, shape)
```

Each detection includes `bbox`, `confidence` and `landmarks`. If no faces are detected, `faces` is empty.
The default embedding has shape `(512,)`. It can be `None` when recognition is disabled, the detector lacks
alignment landmarks, or extraction fails. A failed predictor can also leave its fields unset.

<details>
<summary><b>What UniFace can do</b></summary>

<br>

| Task | Models |
| --- | --- |
| Face Detection | RetinaFace, SCRFD, CenterFace, YOLOv5-Face, YOLOv8-Face, BlazeFace |
| Face Recognition | AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace |
| Face Tracking | BYTETracker, persistent IDs across video frames |
| Facial Landmarks | 2d106det (106), PIPNet (98 / 68), Face Mesh (468 / 478, 3D) |
| Face Parsing | BiSeNet, SegFormer (19 classes), XSeg masking |
| Portrait Matting | MODNet, PP-Matting (v1 HRNet-W18, v2 STDC1), RVM for video, trimap-free |
| Gaze Estimation | MobileGaze (ResNet-18 / 34 / 50, MobileNetV2, MobileOne-S0) |
| Head Pose | 6D rotation representation, pitch / yaw / roll |
| Demographics | AgeGender, FairFace (age group, sex, race) |
| Emotion | AffectNet-7 and AffectNet-8, HSEmotion (no PyTorch) |
| Face States | FaceAttribNet: eyes, glasses, sunglasses, mask |
| Face Quality | eDifFIQA (T / S / M / L) |
| Anti-Spoofing | MiniFASNet liveness |
| Anonymization | 5 ways to obscure detected faces |
| Vector Store | FAISS-backed embedding search |

Runs on CPU, Apple Silicon and CUDA. Weights download on first use.

</details>

<br>

### Find and measure faces

<p>
<b>Face Detection</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/detection/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/detection.jpg" width="100%">
</p>

<p>
<b>Facial Landmarks</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/landmarks.jpg" width="100%">
</p>

<p>
<b>Face Mesh</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/#face-mesh-468-or-478-points-3d">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_mesh.jpg" width="100%">
</p>

<p>
<b>Face Quality</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/quality/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/quality.jpg" width="100%">
</p>

### Cut faces out

<p>
<b>Face Parsing</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/parsing.jpg" width="100%">
</p>

<p>
<b>Face Segmentation</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/#xseg">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation_occluded.jpg" width="100%">
</p>

<p>
<b>Portrait Matting</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/matting/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting_alt.jpg" width="100%">
</p>

### Estimate head pose and gaze

<p>
<b>Head Pose</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/headpose/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/headpose.jpg" width="100%">
</p>

<p>
<b>Gaze Estimation</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/gaze/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/gaze.jpg" width="100%">
</p>

### Estimate facial attributes

<p>
<b>Age and Sex</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/demography.jpg" width="100%">
</p>

<p>
<b>Emotion</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#emotion">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/emotion.jpg" width="100%">
</p>

<p>
<b>Face States</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#faceattribnet">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states_alt.jpg" width="100%">
</p>

### Check for signs of a replay

<p>
<b>Anti-Spoofing</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/spoofing/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/spoofing.jpg" width="100%">
</p>

### Match a face, or hide one

<p>
<b>Face Recognition</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/recognition/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/verification.jpg" width="100%">
</p>

<p>
<b>Face Anonymization</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/privacy/">docs</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/anonymization.jpg" width="100%">
</p>

### Contributors

<a href="https://github.com/yakhyo/uniface/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=yakhyo/uniface" alt="UniFace contributors" height="40">
</a>

<br>

---

<div align="center">

[Docs](https://yakhyo.github.io/uniface/) &nbsp;·&nbsp;
[Model Zoo](https://yakhyo.github.io/uniface/models/) &nbsp;·&nbsp;
[Changelog](https://github.com/yakhyo/uniface/blob/main/CHANGELOG.md) &nbsp;·&nbsp;
[Contributing](https://github.com/yakhyo/uniface/blob/main/CONTRIBUTING.md) &nbsp;·&nbsp;
[Issues](https://github.com/yakhyo/uniface/issues)

<sub>
UniFace is <a href="https://github.com/yakhyo/uniface/blob/main/LICENSE">MIT</a>. Some pretrained weights are not, so check their
<a href="https://yakhyo.github.io/uniface/license-attribution/">licences</a> before shipping commercially.<br>
Not affiliated with <a href="https://uniface.com/">Uniface</a> by Rocket Software.
</sub>

</div>
