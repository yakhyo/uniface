<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-light.svg" width="360" alt="UniFace">
  </picture>
</p>

<p align="center"><b>Python uchun yagona yuz tahlili kutubxonasi</b></p>

<p align="center">
  <a href="https://github.com/yakhyo/uniface/blob/main/README.md">English</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.zh-CN.md">简体中文</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.ko.md">한국어</a> · <b>Oʻzbekcha</b>
</p>

<p align="center"><sub>Bu sahifa <a href="https://github.com/yakhyo/uniface/blob/main/README.md">inglizcha README</a> faylining oʻzbekcha tarjimasidir. Havolalardagi hujjatlar asosan ingliz tilida. Tarjimani yangilashda inglizcha nusxa bilan mosligini saqlang.</sub></p>

<div align="center">

[![PyPI Version](https://img.shields.io/pypi/v/uniface.svg?label=Version)](https://pypi.org/project/uniface/)
[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Build Status](https://github.com/yakhyo/uniface/actions/workflows/ci.yml/badge.svg)](https://github.com/yakhyo/uniface/actions)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/uniface?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=Downloads)](https://pepy.tech/projects/uniface)
[![Kaggle Badge](https://img.shields.io/badge/Notebooklar-Kaggle?label=Kaggle&color=blue)](https://www.kaggle.com/yakhyokhuja/code)
[![Hugging Face Spaces](https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Spaces-blue)](https://huggingface.co/spaces/yakhyo/uniface)

</div>

<p align="center">
  UniFace ishlab chiqarish muhitida foydalanishga tayyor, yengil Python kutubxonasi. U yuzlarni aniqlash, tanib olish,<br>
  kuzatish, tayanch nuqtalar, yuz toʻri, yuz qismlarini segmentlash, nigoh, atributlar, soxta yuzni aniqlash va boshqalarni qoʻllab-quvvatlaydi.
</p>

<p align="center">
  <a href="https://yakhyo.github.io/uniface/quickstart/"><img src="https://img.shields.io/badge/Boshlash-1f6feb?style=for-the-badge&logoColor=white" alt="Boshlash"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/models/"><img src="https://img.shields.io/badge/Modellar%20to%CA%BBplami-30363d?style=for-the-badge&logoColor=white" alt="Modellar toʻplami"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/notebooks/"><img src="https://img.shields.io/badge/Notebooklar-30363d?style=for-the-badge&logo=jupyter&logoColor=white" alt="Notebooklar"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/"><img src="https://img.shields.io/badge/To%CA%BBliq%20hujjatlar-30363d?style=for-the-badge&logoColor=white" alt="Toʻliq hujjatlar"></a>
</p>

<p align="center">
  <picture>
    <source srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.avif" type="image/avif">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.webp" width="100%" alt="UniFace videoda yuzni aniqlash, nuqtalar, yuz to'ri, kuzatish, tanish, atributlar, bosh holati, yuzni qismlarga ajratish va anonimlashtirishni bajarmoqda">
  </picture>
  <br>
  <sub>O'n beshta vazifadan to'qqiztasi, bitta kutubxonada. Videodagi barcha belgilar UniFace tomonidan kadrma-kadr chizilgan.</sub>
</p>

```bash
pip install "uniface[cpu]"          # CPU va Apple Silicon
pip install "uniface[gpu]"          # NVIDIA CUDA
pip install --pre "uniface[cpu]"    # eng soʻnggi dastlabki reliz
```

### Birinchi skript

`FaceAnalyzer` bitta chaqiruvda yuzni aniqlash, tekislash va tanib olishni bajaradi. Atribut modellarini alohida qoʻshish kerak.

```python
import cv2
from uniface import FaceAnalyzer, FairFace

analyzer = FaceAnalyzer(predictors=[FairFace()])

for face in analyzer.analyze(cv2.imread("photo.jpg")):
    print(face.bbox, face.sex, face.age_group, face.embedding.shape)
```

`bbox`, `confidence` va `landmarks` har doim toʻldiriladi, `embedding` esa tanib olish modeli ishlaganda (standart holat) toʻldiriladi. Yosh, jins, irq, hissiyot
va yuz holatlari tegishli bashorat modelini uzatmaguningizcha `None` boʻlib qoladi.

<details>
<summary><b>Barcha oʻn beshta vazifa va ularni bajaradigan modellar</b></summary>

<br>

| Vazifa | Modellar |
| --- | --- |
| Yuzni aniqlash | RetinaFace, SCRFD, CenterFace, YOLOv5-Face, YOLOv8-Face, BlazeFace |
| Yuzni tanib olish | AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace |
| Yuzni kuzatish | BYTETracker, video kadrlari orasida saqlanadigan ID lar |
| Yuz tayanch nuqtalari | 2d106det (106), PIPNet (98 / 68), Face Mesh (468 / 478, 3D) |
| Yuz qismlarini segmentlash | BiSeNet, SegFormer (19 ta sinf), XSeg yordamida niqob yaratish |
| Odam tasvirini fondan ajratish | MODNet, PP-Matting (v1 HRNet-W18, v2 STDC1), trimap talab qilmaydi |
| Nigoh yoʻnalishini baholash | MobileGaze (ResNet-18 / 34 / 50, MobileNetV2, MobileOne-S0) |
| Bosh holati | 6D aylanish ifodasi, pitch / yaw / roll |
| Demografik atributlar | AgeGender, FairFace (yosh guruhi, jins, irq) |
| Hissiyot | AffectNet-7 va AffectNet-8 |
| Yuz holatlari | FaceAttribNet: koʻz holati, koʻzoynak, quyosh koʻzoynagi, niqob |
| Yuz tasviri sifati | eDifFIQA (T / S / M / L) |
| Soxta yuzlardan himoya | MiniFASNet yordamida tiriklikni tekshirish |
| Anonimlashtirish | 5 xil xiralashtirish usuli |
| Vektorlar ombori | FAISS asosida embedding vektorlarini qidirish |

CPU, Apple Silicon va CUDA da ishlaydi. Model vaznlari birinchi foydalanishda yuklab olinadi.

</details>

<br>

### Yuzlarni topish va xususiyatlarini oʻlchash

<p>
<b>Yuzni aniqlash</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/detection/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/detection.jpg" width="100%">
</p>

<p>
<b>Yuz tayanch nuqtalari</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/landmarks.jpg" width="100%">
</p>

<p>
<b>Yuz toʻri</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/#face-mesh-468-or-478-points-3d">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_mesh.jpg" width="100%">
</p>

<p>
<b>Yuz tasviri sifati</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/quality/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/quality.jpg" width="100%">
</p>

### Yuz va odam tasvirini ajratib olish

<p>
<b>Yuz qismlarini segmentlash</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/parsing.jpg" width="100%">
</p>

<p>
<b>Yuzni segmentlash</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/#xseg">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation_occluded.jpg" width="100%">
</p>

<p>
<b>Odam tasvirini fondan ajratish</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/matting/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting_alt.jpg" width="100%">
</p>

### Bosh va nigoh yoʻnalishini baholash

<p>
<b>Bosh holati</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/headpose/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/headpose.jpg" width="100%">
</p>

<p>
<b>Nigoh yoʻnalishini baholash</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/gaze/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/gaze.jpg" width="100%">
</p>

### Yuz atributlarini tahlil qilish

<p>
<b>Yosh va jins</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/demography.jpg" width="100%">
</p>

<p>
<b>Hissiyot</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#emotion">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/emotion.jpg" width="100%">
</p>

<p>
<b>Yuz holatlari</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#faceattribnet">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states_alt.jpg" width="100%">
</p>

### Haqiqiy yuzni qayta namoyish etilgan tasvirdan farqlash

<p>
<b>Soxta yuzlardan himoya</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/spoofing/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/spoofing.jpg" width="100%">
</p>

### Yuzlarni solishtirish yoki anonimlashtirish

<p>
<b>Yuzni tanib olish</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/recognition/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/verification.jpg" width="100%">
</p>

<p>
<b>Yuzni anonimlashtirish</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/privacy/">hujjatlar</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/anonymization.jpg" width="100%">
</p>

<br>

---

<div align="center">

[Hujjatlar](https://yakhyo.github.io/uniface/) &nbsp;·&nbsp;
[Modellar toʻplami](https://yakhyo.github.io/uniface/models/) &nbsp;·&nbsp;
[Oʻzgarishlar](https://github.com/yakhyo/uniface/blob/main/CHANGELOG.md) &nbsp;·&nbsp;
[Hissa qoʻshish](https://github.com/yakhyo/uniface/blob/main/CONTRIBUTING.md) &nbsp;·&nbsp;
[Muammolar](https://github.com/yakhyo/uniface/issues)

<sub>
UniFace <a href="https://github.com/yakhyo/uniface/blob/main/LICENSE">MIT</a> litsenziyasi asosida tarqatiladi; ayrim oldindan oʻqitilgan model vaznlari boshqa litsenziyalarga ega. Tijoriy tarqatishdan oldin
<a href="https://yakhyo.github.io/uniface/license-attribution/">litsenziyalarni</a> tekshiring.<br>
Loyiha Rocket Software kompaniyasining <a href="https://uniface.com/">Uniface</a> mahsulotiga aloqador emas.
</sub>

</div>
