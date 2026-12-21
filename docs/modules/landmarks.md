# Landmarks

Landmark models estimate the positions of facial features within a detected box.

<DemoVideo name="landmarks" label="Facial landmarks following a face on video" />

---

## Available Models

Use `Landmark106` for 106 points, `PIPNet` for 98 or 68, or `FaceMesh` for 468 or 478 3D points.
See [landmark weights](../models.md#facial-landmark-models). The examples take a BGR `image`.
Where a snippet uses `face`, run it for a detection from `faces`.

<figure>
  <img src="@figures/landmarks.jpg" alt="106-Point Landmarks">
  <figcaption>106-point (2d106det), 98-point and 68-point (PIPNet) on the same face</figcaption>
</figure>

::: info 5-Point Landmarks
RetinaFace, SCRFD, CenterFace, YOLOv5-Face and YOLOv8-Face return five alignment points.
[BlazeFace](detection.md#blazeface) returns six MediaPipe keypoints.
:::

---

## 106-Point Landmarks

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.landmark import Landmark106

detector = RetinaFace()
landmarker = Landmark106()

# Detect face
faces = detector.detect(image)

# Get detailed landmarks
if faces:
    landmarks = landmarker.get_landmarks(image, faces[0].bbox)
    print(f"Landmarks shape: {landmarks.shape}")  # (106, 2)
```

### Landmark Groups

| Range | Group | Points |
|-------|-------|--------|
| 0-32 | Face contour | 33 |
| 33-42 | Left eye | 10 |
| 43-51 | Left eyebrow | 9 |
| 52-71 | Mouth | 20 |
| 72-86 | Nose | 15 |
| 87-96 | Right eye | 10 |
| 97-105 | Right eyebrow | 9 |

Left and right are as seen in the image, so the left eye is the one on the left side of the picture.
The contour indices do not run along the jawline in order: point 0 is the chin, and the two sides are
numbered separately. See [Draw with Connections](#draw-with-connections) for the drawing order.

### Extract Specific Features

```python
landmarks = landmarker.get_landmarks(image, face.bbox)

# Face contour
contour = landmarks[0:33]

# Left eye and eyebrow (left side of the image)
left_eye = landmarks[33:43]
left_eyebrow = landmarks[43:52]

# Mouth
mouth = landmarks[52:72]

# Nose (point 86 is the tip)
nose = landmarks[72:87]

# Right eye and eyebrow
right_eye = landmarks[87:97]
right_eyebrow = landmarks[97:106]
```

---

## PIPNet (98 / 68 points)

Both [PIPNet variants](../models.md#pipnet-98-68-points) use a ResNet-18 backbone and 256×256 inputs.

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.landmark import PIPNet

detector = RetinaFace()
landmarker = PIPNet()  # Default: 98 points (WFLW)

faces = detector.detect(image)
if faces:
    landmarks = landmarker.get_landmarks(image, faces[0].bbox)
    print(f"Landmarks shape: {landmarks.shape}")  # (98, 2)
```

### 68-Point Variant (300W+CelebA, GSSL)

```python
from uniface.constants import PIPNetWeights
from uniface.landmark import PIPNet

landmarker = PIPNet(model_name=PIPNetWeights.DW300_CELEBA_68)
landmarks = landmarker.get_landmarks(image, face.bbox)
print(landmarks.shape)  # (68, 2)
```

### Notes

- The number of landmarks is read from the ONNX output and the matching meanface
  table is selected automatically — there is no `num_lms=` argument.
- PIPNet uses an asymmetric crop around the bbox (+10% left / right / bottom,
  −10% top) and ImageNet normalization. This is handled internally.
- Output landmarks are in original-image pixel coordinates as `float32`.

---

## Face Mesh (468 or 478 points, 3D)

<DemoVideo name="face-mesh" label="Dense face mesh following a face on video" />

Google MediaPipe's dense mesh. Unlike the other landmarkers it returns **3D** points
and a face-presence score, and it processes every face in an image in a single batched
inference call.

### Basic Usage

Pass the detected faces to `predict`. The first two landmarks give the eye positions for rotation
correction. Without them, the crop stays axis-aligned. An empty detection list returns an empty list.

```python
from uniface import SCRFD, FaceMesh

detector, mesher = SCRFD(), FaceMesh()

faces = detector.detect(image)
results = mesher.predict(image, faces)   # one batched call for all faces

for result in results:
    print(result.landmarks.shape)  # (468, 3), including relative depth
    print(result.points_2d.shape)  # (468, 2)
    print(result.score)            # face presence
```

Without a detector, pass boxes directly:

```python
results = mesher.predict(image, bboxes=[[x1, y1, x2, y2]])
```

### Iris landmarks

`V2_478` is MediaPipe's Face Landmarker: the same 468 mesh points in the same order,
plus ten iris points. Everything else — the detector, the ROI, the drawing edges — is
unchanged, so switching is a one-word change.

Following MediaPipe, the result stays a flat array and region membership lives in
named constants:

```python
from uniface import SCRFD, FaceMesh
from uniface.constants import FaceMeshWeights
from uniface.landmark import IRIS_LEFT, IRIS_RIGHT, NUM_MESH_LANDMARKS

mesher = FaceMesh(model_name=FaceMeshWeights.V2_478)
for result in mesher.predict(image, SCRFD().detect(image)):
    mesh = result.landmarks[:NUM_MESH_LANDMARKS]  # (468, 3)
    left_iris = result.landmarks[IRIS_LEFT]       # (5, 3)
    right_iris = result.landmarks[IRIS_RIGHT]     # (5, 3)
    left_center = left_iris[0, :2]
```

Left refers to the left side of the image. Each iris starts with its center point.

### Drop-in Use

`FaceMesh` implements the same interface as `Landmark106` and `PIPNet`, so it can be
swapped into existing code that expects 2D points:

```python
landmarks = mesher.get_landmarks(image, face.bbox)   # (478, 2) for the V2_478 mesher above
```

### Using BlazeFace {#mediapipe-parity}

[BlazeFace](detection.md#blazeface) provides both eye positions for rotation correction.

```python
from uniface import BlazeFace, FaceMesh

detector, mesher = BlazeFace(), FaceMesh()
results = mesher.predict(image, detector.detect(image))
```

### Visualization

```python
from uniface.draw import draw_mesh

for result in results:
    draw_mesh(image, result.landmarks, mode="full")
```

<figure>
  <img src="@figures/face_mesh.jpg" alt="Face mesh">
  <figcaption>468 beside 478 points, as landmarks above and as the full tessellation below. The 478 variant adds the iris points, in red</figcaption>
</figure>

`mode="partial"` is the default and draws contours and points. `mode="points"` draws points alone.
`mode="full"` draws all 2556 edges for every face and is the slowest, so use `partial` or `points` for video.

### Notes

The crop uses a square region around the box. Adjust `margin` if the mesh clips.
See [FaceMesh.predict](https://github.com/yakhyo/uniface/blob/main/uniface/landmark/facemesh.py)
for the crop and rotation logic.

---

## 5-Point Landmarks (Detection)

All detection models except BlazeFace provide 5-point landmarks. BlazeFace returns 6
MediaPipe keypoints instead, so its `supports_alignment` is `False`; see
[Detection](detection.md#blazeface).

```python
from uniface.detection import RetinaFace

detector = RetinaFace()
faces = detector.detect(image)

if faces:
    landmarks_5 = faces[0].landmarks
    print(f"Shape: {landmarks_5.shape}")  # (5, 2)

    left_eye = landmarks_5[0]
    right_eye = landmarks_5[1]
    nose = landmarks_5[2]
    left_mouth = landmarks_5[3]
    right_mouth = landmarks_5[4]
```

---

## Visualization

### Draw 106 Landmarks

```python
import cv2

def draw_landmarks(image, landmarks, color=(0, 255, 0), radius=2):
    """Draw landmarks on image."""
    for x, y in landmarks.astype(int):
        cv2.circle(image, (x, y), radius, color, -1)
    return image

# Use the 106-point layout for the drawing and eye examples below.
from uniface import Landmark106

landmarks = Landmark106().get_landmarks(image, face.bbox)
image_with_landmarks = draw_landmarks(image.copy(), landmarks)
cv2.imwrite("landmarks.jpg", image_with_landmarks)
```

### Draw with Connections

```python
import cv2
import numpy as np

# Contour points from one temple, down through the chin (point 0), up to the other temple
CONTOUR = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0,
           24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27, 26, 25, 17]

def draw_landmarks_with_connections(image, landmarks):
    """Draw the 106 landmarks with the face contour, eye and mouth outlines."""
    points = landmarks.astype(np.int32)

    # Face contour
    cv2.polylines(image, [points[CONTOUR]], False, (255, 255, 0), 1)

    # Outline of each eye (33-42, 87-96) and the mouth (52-71)
    for start, end in ((33, 43), (87, 97), (52, 72)):
        cv2.polylines(image, [cv2.convexHull(points[start:end])], True, (0, 255, 0), 1)

    # Draw points
    for x, y in points:
        cv2.circle(image, (int(x), int(y)), 2, (0, 255, 255), -1)

    return image
```

---

## Use Cases

### Face Alignment

```python
from uniface.face_utils import face_alignment

# Align face using 5-point landmarks
for face in faces:
    if face.landmarks is not None and face.landmarks.shape == (5, 2):
        aligned, _ = face_alignment(image, face.landmarks)
# Returns: (112x112 aligned face, inverse transform matrix)
```

### Eye Aspect Ratio (Blink Detection)

Use `landmarks` from the 106-point drawing example above.

```python
import numpy as np

def eye_aspect_ratio(eye_landmarks):
    """Calculate eye aspect ratio for blink detection."""
    # Vertical distances
    v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])

    # Horizontal distance
    h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])

    if h == 0:
        raise ValueError("Eye corners must be distinct")
    ear = (v1 + v2) / (2.0 * h)
    return ear

# Usage with 106-point landmarks: corner, two upper-lid points, corner, two lower-lid points
left_eye = landmarks[[35, 41, 42, 39, 37, 36]]
right_eye = landmarks[[89, 95, 96, 93, 91, 90]]
ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2

print(f"Eye aspect ratio: {ear:.3f}")
```

This example uses `Landmark106` indices. To detect blinks, compare the ratio across consecutive
frames and validate the cutoff against labeled footage.

### Head Pose Estimation

Use [HeadPose](headpose.md) to estimate pitch, yaw and roll from a face crop.

---

## Available Landmarkers

```python
from uniface.constants import FaceMeshWeights, PIPNetWeights
from uniface.landmark import FaceMesh, Landmark106, PIPNet

# Default: 106-point InsightFace model
landmarker = Landmark106()

# 98-point PIPNet (WFLW)
landmarker = PIPNet()

# 68-point PIPNet (300W+CelebA)
landmarker = PIPNet(model_name=PIPNetWeights.DW300_CELEBA_68)

# 468-point dense 3D mesh (MediaPipe Face Mesh)
landmarker = FaceMesh()

# 478-point dense 3D mesh with irises (MediaPipe Face Landmarker)
landmarker = FaceMesh(model_name=FaceMeshWeights.V2_478)
```

---

## See Also

- [Detection Module](detection.md) - Face detection with 5-point landmarks
- [Attributes Module](attributes.md) - Age, gender, emotion
- [Gaze Module](gaze.md) - Gaze estimation
- [Concepts: Coordinate Systems](../concepts/coordinate-systems.md) - Landmark formats
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
