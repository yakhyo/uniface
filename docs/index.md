---
layout: home
title: 'UniFace: face detection, recognition and analysis in Python'
titleTemplate: false
description: Python library for face detection, recognition, landmarks, parsing, attributes, gaze, head pose, tracking and anonymization on ONNX Runtime.

hero:
  # The wordmark logo is drawn by theme/HeroInfo.vue.
  tagline: A Unified Face Analysis Library for Python
  actions:
    - theme: brand
      text: Get Started
      link: /quickstart
    - theme: alt
      text: View on GitHub
      link: https://github.com/yakhyo/uniface

groups:
  - title: Find faces
    details: Locate every face, its landmarks, and a stable ID across video frames.
    image: /assets/home/detection.webp
    alt: Detection boxes and confidence scores on nine people around a meeting table
    links:
      - { text: Detection, link: /modules/detection }
      - { text: Landmarks, link: /modules/landmarks }
      - { text: Tracking, link: /modules/tracking }
  - title: Identify
    details: Embed a face, check that it is live and sharp, and search many identities.
    image: /assets/home/recognition.webp
    alt: One of three friends matched to an enrolled photo, the other two marked unknown
    links:
      - { text: Recognition, link: /modules/recognition }
      - { text: Anti-spoofing, link: /modules/spoofing }
      - { text: Face quality, link: /modules/quality }
      - { text: Vector store, link: /modules/stores }
  - title: Read the face
    details: Age, gender, race, emotion and face states, plus gaze and head pose.
    image: /assets/home/attributes.webp
    alt: Emotion, gender and age range shown under two smiling faces
    links:
      - { text: Attributes, link: /modules/attributes }
      - { text: Gaze, link: /modules/gaze }
      - { text: Head pose, link: /modules/headpose }
  - title: Segment
    details: Label 19 facial regions, mask the face, or cut out the portrait.
    image: /assets/home/parsing.webp
    alt: Hair, brows, eyes, nose and lips colored by face parsing
    links:
      - { text: Face parsing, link: /modules/parsing }
      - { text: Matting, link: /modules/matting }
  - title: Protect
    details: Anonymize faces with five blur methods, from Gaussian to pixelate.
    image: /assets/home/privacy.webp
    alt: Pixelated faces on people walking down a city street
    links:
      - { text: Privacy, link: /modules/privacy }
---

<div class="home-section home-code">
<div class="home-code-text">

## From a photo to every face in it

`FaceAnalyzer` runs detection, alignment and recognition in one call. Pass attribute models as `predictors=` and their fields appear on every face. Each model downloads on first use and is checked against its SHA256.

[Read the quickstart](/quickstart)

</div>

```python
import cv2
from uniface import FaceAnalyzer, FairFace

analyzer = FaceAnalyzer(predictors=[FairFace()])

for face in analyzer.analyze(cv2.imread("photo.jpg")):
    print(face.bbox, face.sex, face.age_group)
```

</div>

<div class="home-section">

## Thirteen tasks in one package

<FeatureGroups />

</div>
