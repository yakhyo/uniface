# Overview

Use individual models directly or combine detection, recognition and attribute prediction with `FaceAnalyzer`.

## Architecture

UniFace follows a modular architecture where each face analysis task is handled by a dedicated module:

<div class="pipeline" role="group" aria-label="UniFace architecture">
  <div class="pipeline-row">
    <div class="pipeline-node"><strong>Input</strong>Image or video frame</div>
  </div>
  <div class="pipeline-row split pipeline-arrows" aria-hidden="true"><span>↓</span><span>↓</span></div>
  <div class="pipeline-row split">
    <div class="pipeline-node"><strong>Detection</strong>RetinaFace · SCRFD · CenterFace · YOLOv5Face · YOLOv8Face · BlazeFace</div>
    <div class="pipeline-node pipeline-side"><strong>Whole frame</strong>Matting</div>
  </div>
  <div class="pipeline-row split pipeline-arrows" aria-hidden="true"><span>↓</span></div>
  <div class="pipeline-row">
    <div class="pipeline-node"><strong>Per detected face</strong>
      <div class="pipeline-chips"><span>Recognition</span><span>Landmarks</span><span>Attributes</span><span>Gaze</span><span>Head Pose</span><span>Parsing</span><span>Anti-Spoofing</span><span>Quality</span><span>Privacy</span><span>Tracking (BYTETracker)</span></div>
    </div>
  </div>
  <div class="pipeline-row outputs pipeline-arrows" aria-hidden="true"><span>↓</span><span>↓</span></div>
  <div class="pipeline-row outputs">
    <div class="pipeline-node"><strong>Face objects</strong>bbox, landmarks, embedding, attributes, track ID</div>
    <div class="pipeline-node"><strong>FAISS vector store</strong>Recognition embeddings, for search</div>
  </div>
</div>

---

## Design Principles

### 1. Cross-Platform Inference

UniFace uses ONNX Runtime for most models. It requests CoreML and CUDA when available, in that order,
then CPU. Some models [use the CPU on macOS](execution-providers.md#apple-silicon). [Emotion](../installation.md#emotion-and-pytorch) loads a TorchScript model.
See [execution providers](execution-providers.md) for configuration.

### 2. Minimal Dependencies

Core dependencies are kept minimal:

```
numpy         # Array operations
opencv-python # Image processing
scipy         # Scientific computing
requests      # Model download
tqdm          # Progress bars
```

ONNX Runtime is installed separately via the `uniface[cpu]` or `uniface[gpu]` extra (see [Installation](../installation.md)).

### 3. Simple API

Direct class instantiation:

```python
from uniface.detection import CenterFace, RetinaFace, SCRFD

detector = RetinaFace()
# or
detector = SCRFD()
# or
detector = CenterFace()
```

### 4. Type Safety

The detector interface uses this return type.

```python
import numpy as np
from uniface import Face

def detect(self, image: np.ndarray) -> list[Face]:
    ...
```

---

## Module Structure

```
uniface/
├── detection/      # Face detection (BlazeFace, CenterFace, RetinaFace, SCRFD, YOLOv5Face, YOLOv8Face)
├── recognition/    # Face recognition (AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace)
├── tracking/       # Multi-object tracking (BYTETracker)
├── landmark/       # Dense landmarks (Landmark106 = 106 pts, PIPNet = 98 / 68 pts, FaceMesh = 468 / 478 pts)
├── attribute/      # Age, gender, emotion, race, face states
├── parsing/        # Face semantic segmentation
├── matting/        # Portrait matting (MODNet, PP-Matting, RVM)
├── gaze/           # Gaze estimation
├── headpose/       # Head pose estimation
├── spoofing/       # Anti-spoofing (MiniFASNet)
├── quality/        # Face image quality assessment (eDifFIQA)
├── privacy/        # Face anonymization
├── stores/         # Vector stores (FAISS)
├── analyzer.py     # FaceAnalyzer
├── face_utils.py   # Face alignment and similarity
├── types.py        # Dataclasses (Face, GazeResult, HeadPoseResult, etc.)
├── constants.py    # Model weights and URLs
├── model_store.py  # Model download and caching
├── onnx_utils.py   # ONNX Runtime utilities
└── draw.py         # Drawing utilities
```

---

## Workflow

A typical face analysis workflow:

```python
import cv2
from uniface.attribute import AgeGender
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

# 1. Initialize models
detector = RetinaFace()
recognizer = ArcFace()
age_gender = AgeGender()

# 2. Load image
image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")

# 3. Detect faces
faces = detector.detect(image)

# 4. Analyze each face
for face in faces:
    # Recognition embedding
    embedding = recognizer.get_normalized_embedding(image, face.landmarks)

    # Attributes
    attrs = age_gender.predict(image, face)

    print(f"Face: {attrs.sex}, {attrs.age} years")
```

---

## FaceAnalyzer

Use `image` from the preceding example. `FaceAnalyzer` runs the detector, recognizer and predictors together.

```python
from uniface.analyzer import FaceAnalyzer
from uniface.attribute import AgeGender, FairFace
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

detector = RetinaFace()
recognizer = ArcFace()
age_gender = AgeGender()
fairface = FairFace()

analyzer = FaceAnalyzer(
    detector=detector,
    recognizer=recognizer,
    predictors=[age_gender, fairface],
)

faces = analyzer.analyze(image)
for face in faces:
    print(f"Age: {face.age}, Gender: {face.sex}")
    print("Embedding shape:", face.embedding.shape if face.embedding is not None else None)
```

`AgeGender` and `FairFace` both set `gender`. Predictors run in list order. When both succeed,
`AgeGender` supplies the age in years and `FairFace` writes the final gender label.

---

## Model Lifecycle

1. UniFace looks for the weights in [the model cache](model-cache-offline.md).
2. If the file is missing or fails SHA-256 verification, UniFace downloads it from GitHub Releases
   and tries the [Hugging Face mirror](https://huggingface.co/yakhyo/uniface-weights) if necessary.
3. UniFace loads the verified file with ONNX Runtime or, for Emotion, PyTorch.

To use a different cache, set the directory before creating any models.
This example places the cache under your home directory.

```python
from pathlib import Path
from uniface import RetinaFace, get_cache_dir, set_cache_dir

set_cache_dir(str(Path.home() / "uniface-models"))
print(get_cache_dir())
detector = RetinaFace()
```

---

## Next Steps

- [Inputs & Outputs](inputs-outputs.md) - Understand data types
- [Execution Providers](execution-providers.md) - Hardware acceleration
- [Detection Module](../modules/detection.md) - Start with face detection
- [Image Pipeline Recipe](../recipes/image-pipeline.md) - Complete workflow
