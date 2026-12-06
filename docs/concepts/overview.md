# Overview

UniFace is designed as a modular, production-ready face analysis library. This page explains the architecture and design principles.

---

## Architecture

UniFace follows a modular architecture where each face analysis task is handled by a dedicated module:

```mermaid
graph TB
    subgraph Input
        IMG[Image/Frame]
    end

    subgraph Detection
        DET[RetinaFace / SCRFD / CenterFace / YOLOv5Face / YOLOv8Face / BlazeFace]
    end

    subgraph Analysis
        REC[Recognition]
        LMK[Landmarks]
        ATTR[Attributes]
        GAZE[Gaze]
        HPOSE[Head Pose]
        PARSE[Parsing]
        SPOOF[Anti-Spoofing]
        QUAL[Quality]
        MATT[Matting]
        PRIV[Privacy]
    end

    subgraph Tracking
        TRK[BYTETracker]
    end

    subgraph Stores
        IDX[FAISS Vector Store]
    end

    subgraph Output
        FACE[Face Objects]
    end

    IMG --> DET
    IMG --> MATT
    DET --> REC
    DET --> LMK
    DET --> ATTR
    DET --> GAZE
    DET --> HPOSE
    DET --> PARSE
    DET --> SPOOF
    DET --> QUAL
    DET --> PRIV
    DET --> TRK
    REC --> IDX
    REC --> FACE
    LMK --> FACE
    ATTR --> FACE
    TRK --> FACE
```

---

## Design Principles

### 1. Cross-Platform Inference

UniFace gives you consistent, hardware-accelerated face analysis across macOS, Linux, and Windows from a single API. The optimal hardware backend is selected automatically; models run on ONNX Runtime, and the Emotion model also needs PyTorch.

- **Cross-platform**: Same models work on macOS, Linux, Windows
- **Hardware acceleration**: Automatic selection of optimal provider
- **Production-ready**: No Python-only dependencies for inference

### 2. Minimal Dependencies

Core dependencies are kept minimal:

```
numpy         # Array operations
opencv-python # Image processing
scikit-image  # Geometric transforms (face alignment)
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

Full type hints throughout:

```python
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
├── matting/        # Portrait matting (MODNet, PP-Matting, RobustVideoMatting)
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

For convenience, `FaceAnalyzer` combines multiple modules:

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
    print(f"Embedding: {face.embedding.shape}")
```

`AgeGender` and `FairFace` both set `gender`. Predictors run in list order, so the last one wins:
here the age comes from `AgeGender` and the gender from `FairFace`.

---

## Model Lifecycle

1. **First use**: Model is downloaded from GitHub Releases, with a [Hugging Face mirror](https://huggingface.co/yakhyo/uniface-weights) as an automatic fallback when GitHub is unreachable
2. **Cached**: Stored in `~/.uniface/models/` (configurable via `set_cache_dir()` or `UNIFACE_CACHE_DIR`)
3. **Verified**: SHA-256 checksum validation
4. **Loaded**: ONNX Runtime session created
5. **Inference**: Hardware-accelerated execution

```python
from uniface.detection import RetinaFace

# Models auto-download on first use
detector = RetinaFace()  # Downloads if not cached

# Optionally configure cache location
from uniface.model_store import get_cache_dir, set_cache_dir
set_cache_dir('/data/models')
print(get_cache_dir())  # /data/models

# Or manually pre-download
from uniface.model_store import verify_model_weights
from uniface.constants import RetinaFaceWeights

path = verify_model_weights(RetinaFaceWeights.MNET_V2)
```

---

## Next Steps

- [Inputs & Outputs](inputs-outputs.md) - Understand data types
- [Execution Providers](execution-providers.md) - Hardware acceleration
- [Detection Module](../modules/detection.md) - Start with face detection
- [Image Pipeline Recipe](../recipes/image-pipeline.md) - Complete workflow
