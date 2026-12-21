# Coordinate Systems

This page explains the coordinate formats used in UniFace.

---

## Image Coordinates

All coordinates use **pixel-based, top-left origin**:

```
(0, 0) ────────────────► x (width)
   │
   │    Image
   │
   ▼
   y (height)
```

---

## Bounding Box Format

Bounding boxes use `[x1, y1, x2, y2]` format (top-left and bottom-right corners):

```
(x1, y1) ─────────────────┐
    │                     │
    │      Face           │
    │                     │
    └─────────────────────┘ (x2, y2)
```

### Accessing Coordinates

```python
if not faces:
    raise ValueError("No faces detected.")
face = faces[0]

# Direct access
x1, y1, x2, y2 = face.bbox

# As properties
bbox_xyxy = face.bbox_xyxy  # [x1, y1, x2, y2]
bbox_xywh = face.bbox_xywh  # [x1, y1, width, height]
```

### Conversion

```python
import numpy as np

# xyxy → xywh
def xyxy_to_xywh(bbox):
    x1, y1, x2, y2 = bbox
    return np.array([x1, y1, x2 - x1, y2 - y1])

# xywh → xyxy
def xywh_to_xyxy(bbox):
    x, y, w, h = bbox
    return np.array([x, y, x + w, y + h])
```

---

## Landmarks

### 5-Point Landmarks (Detection)

All built-in detectors except BlazeFace return these five points. Left and right below refer to image coordinates.

```python
landmarks = face.landmarks  # Shape: (5, 2)
```

| Index | Point |
|-------|-------|
| 0 | Left Eye |
| 1 | Right Eye |
| 2 | Nose Tip |
| 3 | Left Mouth Corner |
| 4 | Right Mouth Corner |

```
      0 ●           ● 1

            ● 2

        3 ●     ● 4
```

This ordering is the *alignment template* (`uniface.face_utils.reference_alignment`)
that recognition, quality scoring, and XSeg parsing all require.

::: warning BlazeFace uses a different layout
`BlazeFace` returns 6 keypoints — right eye, left eye, nose tip, mouth **center**,
right ear tragion, left ear tragion — named from the subject's perspective, so rows
0/1 are still the viewer-left and viewer-right eye. With no mouth corners they
cannot be fitted to the template above, which is why `BlazeFace.supports_alignment`
is `False`.
:::

### 106-Point Landmarks

Returned by `Landmark106`:

```python
from uniface.landmark import Landmark106

landmarker = Landmark106()
landmarks = landmarker.get_landmarks(image, face.bbox)
# Shape: (106, 2)
```

**Landmark Groups:**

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

### 98 / 68-Point Landmarks (PIPNet)

Returned by `PIPNet`. The variant determines the layout:

```python
from uniface.constants import PIPNetWeights
from uniface.landmark import PIPNet

# 98-point WFLW layout (default)
landmarks = PIPNet().get_landmarks(image, face.bbox)
# Shape: (98, 2)

# 68-point 300W layout
landmarks = PIPNet(model_name=PIPNetWeights.DW300_CELEBA_68).get_landmarks(image, face.bbox)
# Shape: (68, 2)
```

The 98-point output follows the standard [WFLW](https://wywu.github.io/projects/LAB/WFLW.html) layout
(33 face-contour points, eyebrow/eye/nose/mouth groups). The 68-point output follows the standard
[300W / iBUG](https://ibug.doc.ic.ac.uk/resources/300-W/) layout. Coordinates are in original-image
pixel space, identical in convention to `Landmark106`.

### 468-Point Landmarks (Face Mesh)

The default model returns 468 points. [`V2_478`](../modules/landmarks.md#iris-landmarks) adds ten iris points.

`FaceMesh` is the only model in UniFace that returns **three** coordinates per point:

```python
from uniface import FaceMesh

results = FaceMesh().predict(image, faces)
for result in results:
    print(result.landmarks.shape)  # (468, 3)
```

| Axis | Meaning |
|------|---------|
| `x`, `y` | Original-image pixel coordinates, same convention as every other landmarker |
| `z` | **Relative** depth, on the same pixel scale as `x`/`y`. Smaller is closer to the camera |

`z` has no absolute origin — it is only meaningful *within* one face, for comparing which
features sit nearer the camera. It is not a distance measurement and is not comparable
between faces or between images. Use `result.points_2d` to drop it.

---

## Face Crop

To crop a face from an image:

```python
def crop_face(image, bbox, margin=0):
    """Crop face with optional margin."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)

    dx, dy = int((x2 - x1) * margin), int((y2 - y1) * margin)
    x1, y1 = max(0, x1 - dx), max(0, y1 - dy)
    x2, y2 = min(w, x2 + dx), min(h, y2 + dy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("The crop does not overlap the image.")
    return image[y1:y2, x1:x2]

# Usage
face_crop = crop_face(image, face.bbox, margin=0.1)
```

---

## Gaze Angles

Gaze estimation returns pitch and yaw in **radians**:

```python
result = gaze_estimator.estimate(face_crop)

# Angles in radians
pitch = result.pitch  # Vertical: + = up, - = down
yaw = result.yaw      # Horizontal: + = the subject's right (image left), - = the subject's left

# Convert to degrees
import numpy as np
pitch_deg = np.degrees(pitch)
yaw_deg = np.degrees(yaw)
```

**Angle Reference:**

```
          pitch = +90° (up)
               │
               │
yaw = +90° ────┼──── yaw = -90°
(image left)   │      (image right)
               │
          pitch = -90° (down)
```

---

## Face Alignment

Face alignment uses 5-point landmarks to normalize face orientation:

```python
from uniface.face_utils import face_alignment

# Align face to standard template
aligned_face, _ = face_alignment(image, face.landmarks)
# Output: (112x112 aligned face image, inverse transform matrix)
```

The transform maps the five landmarks to the reference positions used by the recognizer.

---

## Next Steps

- [Inputs & Outputs](inputs-outputs.md) - Data types reference
- [Recognition Module](../modules/recognition.md) - Face recognition details
