# Detection

UniFace detectors return bounding boxes, scores and keypoints for each detected face.
Pass a BGR image array as `image` in the examples below.

<DemoVideo name="detection" label="Face detection on video, with corner boxes and 5-point landmarks" />

---

## Available Models

| Detector | Python default | Keypoints |
| --- | --- | --- |
| [RetinaFace](#retinaface) | `MNET_V2` | 5 |
| [SCRFD](#scrfd) | `SCRFD_10G_KPS` | 5 |
| [CenterFace](#centerface) | `DEFAULT` | 5 |
| [YOLOv5-Face](#yolov5-face) | `YOLOV5S` | 5 |
| [YOLOv8-Face](#yolov8-face) | `YOLOV8N` | 5 |
| [BlazeFace](#blazeface) | `DEFAULT` | 6 |

See the [Model Zoo](../models.md#face-detection-models) for file sizes and WIDER FACE results.
Evaluation scales vary, so check the protocol before comparing scores.

::: warning BlazeFace landmarks are not alignment landmarks
Every other detector returns the 5-point alignment template — left eye, right eye,
nose, left mouth corner, right mouth corner — which
[recognition](recognition.md), [quality](quality.md), and XSeg
[parsing](parsing.md) all consume.

BlazeFace returns **6** MediaPipe keypoints whose fourth point is a mouth
*center*, not corners, so they cannot be fitted to that template. It leaves
`supports_alignment = False`, and `FaceAnalyzer` disables recognition
and logs a warning.

```python
detector.supports_alignment  # False for BlazeFace, True for every other detector
detector.supports_landmarks  # True for every built-in detector
```

`supports_landmarks` answers the earlier question: does the detector fill
`Face.landmarks` at all? Every built-in detector does. Both flags are opt-in on
`BaseDetector`, so a custom boxes-only detector reports `False` for both without
declaring anything — see [Custom Models](../recipes/custom-models.md).
:::

---

## RetinaFace

Single-shot face detector with multi-scale feature pyramid.

### Basic Usage

```python
from uniface.detection import RetinaFace

detector = RetinaFace()
faces = detector.detect(image)

for face in faces:
    print(f"Confidence: {face.confidence:.2f}")
    print(f"BBox: {face.bbox}")
    print(f"Landmarks: {face.landmarks.shape}")  # (5, 2)
```

### Model Variants

```python
from uniface.detection import RetinaFace
from uniface.constants import RetinaFaceWeights

# Lightweight (mobile/edge)
detector = RetinaFace(model_name=RetinaFaceWeights.MNET_025)

# Python default
detector = RetinaFace(model_name=RetinaFaceWeights.MNET_V2)

detector = RetinaFace(model_name=RetinaFaceWeights.RESNET34)
```

See [weights and evaluation results](../models.md#retinaface-family).

### Configuration

```python
detector = RetinaFace(
    model_name=RetinaFaceWeights.MNET_V2,
    confidence_threshold=0.5,  # Min confidence
    nms_threshold=0.4,         # NMS IoU threshold
    input_size=(640, 640),     # Input resolution
    dynamic_size=False,        # Use the configured input size
    providers=None,            # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## SCRFD

SCRFD returns boxes and five keypoints. On macOS, it uses the CPU provider.

### Basic Usage

```python
from uniface.detection import SCRFD

detector = SCRFD()
faces = detector.detect(image)
```

### Model Variants

```python
from uniface.detection import SCRFD
from uniface.constants import SCRFDWeights

# 500M variant
detector = SCRFD(model_name=SCRFDWeights.SCRFD_500M_KPS)

detector = SCRFD(model_name=SCRFDWeights.SCRFD_2_5G_KPS)

# Python default
detector = SCRFD(model_name=SCRFDWeights.SCRFD_10G_KPS)
```

See [weights and evaluation results](../models.md#scrfd-family).

<figure>
  <img src="@figures/detection_alt.jpg" alt="SCRFD on a crowd">
  <figcaption>SCRFD_10G_KPS on a 1500×1086 image with 29 detections</figcaption>
</figure>

On the [crowd photo](https://github.com/yakhyo/uniface/blob/main/assets/source/detect_crowd.jpg), resized to
a 1500-pixel long side as in the [demo builder](https://github.com/yakhyo/uniface/blob/main/tools/demo/build_demos.py),
`SCRFD_10G_KPS` returned 29 boxes at both 640×640 and 1280×1280 with the default cutoff of 0.5.
At 1280×1280, lowering the cutoff to 0.35 added one box with a score of 0.40 (0.42 on the full-size photo).
That box falls on a hat, not a face, so 0.5 is the better cutoff for this photo.
See the [demo settings](https://github.com/yakhyo/uniface/blob/main/assets/demo/README.md).
Counts alone cannot tell you how many faces the detector missed.

### Configuration

```python
detector = SCRFD(
    model_name=SCRFDWeights.SCRFD_10G_KPS,
    confidence_threshold=0.5,
    nms_threshold=0.4,
    input_size=(640, 640),
    providers=None,  # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## CenterFace

Anchor-free detection that treats faces as center points (MobileNetV2 + FPN), with joint 5-point landmark prediction.

Paper: [CenterFace: Joint Face Detection and Alignment Using Face as Point](https://arxiv.org/abs/1911.03599)

### Basic Usage

```python
from uniface.detection import CenterFace

detector = CenterFace()
faces = detector.detect(image)
```

See [weights and evaluation results](../models.md#centerface).

### Configuration

```python
from uniface.constants import CenterFaceWeights

detector = CenterFace(
    model_name=CenterFaceWeights.DEFAULT,
    confidence_threshold=0.35,
    nms_threshold=0.3,
    input_size=(640, 640),  # upper bound (width, height): larger images are scaled down; None = native size
    providers=None,         # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## YOLOv5-Face

YOLO-based detection optimized for faces.

### Basic Usage

```python
from uniface.detection import YOLOv5Face

detector = YOLOv5Face()
faces = detector.detect(image)
```

### Model Variants

```python
from uniface.detection import YOLOv5Face
from uniface.constants import YOLOv5FaceWeights

detector = YOLOv5Face(model_name=YOLOv5FaceWeights.YOLOV5N)

# Python default
detector = YOLOv5Face(model_name=YOLOv5FaceWeights.YOLOV5S)

detector = YOLOv5Face(model_name=YOLOv5FaceWeights.YOLOV5M)
```

See [weights and evaluation results](../models.md#yolov5-face-family).

::: info Fixed Input Size
[`YOLOv5Face`](https://github.com/yakhyo/uniface/blob/main/uniface/detection/yolov5.py) accepts only `input_size=640`. UniFace letterboxes images to 640×640.
:::

### Configuration

```python
detector = YOLOv5Face(
    model_name=YOLOv5FaceWeights.YOLOV5S,
    confidence_threshold=0.6,
    nms_threshold=0.5,
    nms_mode='numpy',  # or 'torchvision' with torchvision installed
    providers=None,    # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## YOLOv8-Face

Anchor-free detection with DFL (Distribution Focal Loss) for bounding box regression.

### Basic Usage

```python
from uniface.detection import YOLOv8Face

detector = YOLOv8Face()
faces = detector.detect(image)
```

### Model Variants

```python
from uniface.detection import YOLOv8Face
from uniface.constants import YOLOv8FaceWeights

detector = YOLOv8Face(model_name=YOLOv8FaceWeights.YOLOV8_LITE_S)

# Python default
detector = YOLOv8Face(model_name=YOLOv8FaceWeights.YOLOV8N)
```

See [weights and evaluation results](../models.md#yolov8-face-family).

::: info Fixed Input Size
[`YOLOv8Face`](https://github.com/yakhyo/uniface/blob/main/uniface/detection/yolov8.py) accepts only `input_size=640`. UniFace letterboxes images to 640×640.
:::

### Configuration

```python
detector = YOLOv8Face(
    model_name=YOLOv8FaceWeights.YOLOV8N,
    confidence_threshold=0.5,
    nms_threshold=0.45,
    nms_mode='numpy',  # or 'torchvision' with torchvision installed
    providers=None,    # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## BlazeFace

Pair [BlazeFace](../models.md#blazeface) with [FaceMesh](landmarks.md#face-mesh-468-or-478-points-3d) for dense landmarks.

BlazeFace is MediaPipe's [short-range model](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector),
optimized for front-facing phone camera images. It found no faces in the repository's
[group](https://github.com/yakhyo/uniface/blob/main/assets/source/detect_group.jpg) and [crowd](https://github.com/yakhyo/uniface/blob/main/assets/source/detect_crowd.jpg) photos,
where SCRFD found 7 and 29. Use another detector for small or distant faces.

### Basic Usage

```python
from uniface.detection import BlazeFace

detector = BlazeFace()
faces = detector.detect(image)

for face in faces:
    print(f"Confidence: {face.confidence:.2f}")
    print(f"Keypoints: {face.landmarks.shape}")  # (6, 2), not (5, 2)
```

### Keypoint Layout

```python
# [right_eye, left_eye, nose_tip, mouth_center, right_ear, left_ear]
# Named from the subject's perspective, so rows 0/1 are the viewer-left
# and viewer-right eye — the same geometric order the 5-point template uses.
```

### Configuration

```python
detector = BlazeFace(
    confidence_threshold=0.5,
    nms_threshold=0.3,   # MediaPipe blends overlapping boxes rather than dropping them
    providers=None,      # Auto-detect, or ['CPUExecutionProvider']
)
```

---

## Available Detectors

Import the detector class you need:

```python
from uniface.detection import BlazeFace, CenterFace, RetinaFace, SCRFD, YOLOv5Face, YOLOv8Face

detector = RetinaFace()
# or
detector = SCRFD()
# or
detector = CenterFace()
# or
detector = YOLOv5Face()
# or
detector = YOLOv8Face()
# or
detector = BlazeFace()   # 6 keypoints; supports_alignment is False
```

---

## Output Format

All detectors return `list[Face]`:

```python
for face in faces:
    # Bounding box [x1, y1, x2, y2]
    bbox = face.bbox

    # Detection confidence (0-1)
    confidence = face.confidence

    # Landmarks (K, 2)
    landmarks = face.landmarks
    # K == 5 for every detector except BlazeFace:
    #   [left_eye, right_eye, nose, left_mouth, right_mouth]
    # BlazeFace returns K == 6 in MediaPipe's own order; see the warning above.
```

---

## Visualization

Use `image` and `faces` from one of the detection examples.

```python
import cv2
from uniface.draw import draw_detections

draw_detections(
    image=image,
    faces=faces,
    vis_threshold=0.6,
)

cv2.imwrite("result.jpg", image)
```

<figure>
  <img src="@figures/detection.jpg" alt="Face Detection">
  <figcaption>SCRFD detection with corner-style bounding boxes and 5-point landmarks</figcaption>
</figure>

---

## Performance Comparison

Run this command from a checkout with a local video file. The FPS overlay includes detection and drawing.
Video decoding and writing fall outside the [timed section](https://github.com/yakhyo/uniface/blob/main/tools/detect.py#L103-L116).
Image mode reports the detection count and output path.

```bash
python tools/detect.py --source video.mp4 --detector scrfd --model scrfd_10g_kps
```

## See Also

- [Recognition Module](recognition.md) - Extract embeddings from detected faces
- [Landmarks Module](landmarks.md) - Get 106 / 98 / 68-point dense landmarks
- [Image Pipeline Recipe](../recipes/image-pipeline.md) - Complete detection workflow
- [Concepts: Thresholds](../concepts/thresholds-calibration.md) - Tuning detection parameters
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
