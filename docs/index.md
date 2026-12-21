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
    details: Detect faces, locate landmarks and track detections across video frames.
    image: /assets/home/detection.webp
    alt: Detection boxes and confidence scores on nine people around a meeting table
    links:
      - { text: Detection, link: /modules/detection.html }
      - { text: Landmarks, link: /modules/landmarks.html }
      - { text: Tracking, link: /modules/tracking.html }
  - title: Identify
    details: Extract embeddings, estimate image quality, check for spoofing and search a face index.
    image: /assets/home/recognition.webp
    alt: One of three friends matched to an enrolled photo, the other two marked unknown
    links:
      - { text: Recognition, link: /modules/recognition.html }
      - { text: Anti-spoofing, link: /modules/spoofing.html }
      - { text: Face quality, link: /modules/quality.html }
      - { text: Vector store, link: /modules/stores.html }
  - title: Estimate attributes
    details: Age, gender, race, emotion and face states, plus gaze and head pose.
    image: /assets/home/attributes.webp
    alt: Emotion, gender and age range shown under two smiling faces
    links:
      - { text: Attributes, link: /modules/attributes.html }
      - { text: Gaze, link: /modules/gaze.html }
      - { text: Head pose, link: /modules/headpose.html }
  - title: Segment
    details: Assign one of 19 labels to each pixel, mask the face, or cut out the portrait.
    image: /assets/home/parsing.webp
    alt: Hair, brows, eyes, nose and lips colored by face parsing
    links:
      - { text: Face parsing, link: /modules/parsing.html }
      - { text: Matting, link: /modules/matting.html }
  - title: Protect
    details: Obscure detected faces with blur, pixelation or a solid color.
    image: /assets/home/privacy.webp
    alt: Pixelated faces on people walking down a city street
    links:
      - { text: Privacy, link: /modules/privacy.html }
---

<div class="home-section home-code">
<div class="home-code-text">

## Analyze a photo

Save a photo as `photo.jpg`. By default, `FaceAnalyzer` detects faces and extracts embeddings.
Pass `FairFace()` in `predictors` to estimate additional attributes. If prediction fails, those fields may remain `None`.
UniFace downloads missing weights on first use and verifies their SHA-256 checksums.

[Read the quickstart](/quickstart)

</div>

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

</div>

<div class="home-section">

## What UniFace can do

<FeatureGroups />

</div>
