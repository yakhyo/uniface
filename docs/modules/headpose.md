# Head Pose Estimation

Head pose estimation predicts the 3D orientation of a person's head (pitch, yaw, and roll angles).

<DemoVideo name="headpose" label="Head pose on video, a cube on the face and a 3D head turned to the same angles" />

---

## Available Models

`HeadPose()` uses ResNet-18 by default. See the [AFLW2000 results](../models.md#headpose-family)
for mean absolute errors in degrees.

---

## Basic Usage

```python
import cv2
from uniface.detection import RetinaFace
from uniface.headpose import HeadPose

detector = RetinaFace()
head_pose = HeadPose()

image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")
faces = detector.detect(image)

for face in faces:
    # Crop face
    x1, y1, x2, y2 = map(int, face.bbox)
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        continue
    face_crop = image[y1:y2, x1:x2]
    # Estimate head pose
    result = head_pose.estimate(face_crop)
    print(f"Pitch: {result.pitch:.1f}°, Yaw: {result.yaw:.1f}°, Roll: {result.roll:.1f}°")
```

---

## Model Variants

```python
from uniface.headpose import HeadPose
from uniface.constants import HeadPoseWeights

# Default (ResNet18)
hp = HeadPose()

# Lightweight for mobile/edge
hp = HeadPose(model_name=HeadPoseWeights.MOBILENET_V3_SMALL)

# ResNet50
hp = HeadPose(model_name=HeadPoseWeights.RESNET50)
```

---

## Output Format

```python
result = head_pose.estimate(face_crop)

# HeadPoseResult dataclass
result.pitch  # Rotation around X-axis in degrees
result.yaw    # Rotation around Y-axis in degrees
result.roll   # Rotation around Z-axis in degrees
```

### Angle Convention

<figure>
  <img src="@figures/headpose_angles.jpg" alt="A 3D head with a round arrow for pitch, yaw and roll, and small heads turned to the plus and minus side of each">
  <figcaption>The three head pose angles, in degrees. Left and right mean the sides of the image.</figcaption>
</figure>

- **Pitch**: Rotation around X-axis (positive = looking up)
- **Yaw**: Rotation around Y-axis (positive = turned to the subject's own right, which is the left side of the image)
- **Roll**: Rotation around Z-axis (positive = tilting clockwise as seen in the image)

---

## Visualization

### 3D Cube (default)

The default visualization draws a wireframe cube oriented to match the head pose.

```python
from uniface.draw import draw_head_pose

faces = detector.detect(image)

for face in faces:
    x1, y1, x2, y2 = map(int, face.bbox)
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        continue
    face_crop = image[y1:y2, x1:x2]
    result = head_pose.estimate(face_crop)

    # Draw cube on image (default)
    draw_head_pose(image, face.bbox, result.pitch, result.yaw, result.roll)

cv2.imwrite("headpose_output.jpg", image)
```

<figure>
  <img src="@figures/headpose.jpg" alt="Head Pose Estimation">
  <figcaption>3D head pose visualization with pitch, yaw, and roll angles</figcaption>
</figure>

### Axis Visualization

```python
from uniface.draw import draw_head_pose

# X/Y/Z coordinate axes
draw_head_pose(image, face.bbox, result.pitch, result.yaw, result.roll, draw_type='axis')
```

### Low-Level Drawing Functions

```python
from uniface.draw import draw_head_pose_cube, draw_head_pose_axis

# Draw cube directly
draw_head_pose_cube(image, [100, 100, 250, 280], pitch=-5.0, yaw=10.0, roll=2.0)

# Draw axes directly
draw_head_pose_axis(image, [100, 100, 250, 280], pitch=-5.0, yaw=10.0, roll=2.0)
```

---

## Real-Time Head Pose Tracking

```python
import cv2
from uniface.detection import RetinaFace
from uniface.headpose import HeadPose
from uniface.draw import draw_head_pose

detector = RetinaFace()
head_pose = HeadPose()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect(frame)

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        face_crop = frame[y1:y2, x1:x2]
        result = head_pose.estimate(face_crop)
        draw_head_pose(frame, face.bbox, result.pitch, result.yaw, result.roll)

    cv2.imshow("Head Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Use Cases

### Filtering by head angle

For a valid `face_crop`, the following example keeps poses within 20° of zero on all three axes.
This is an illustrative cutoff. A head angle alone does not establish attention or drowsiness.

```python
result = head_pose.estimate(face_crop)
angles = (result.pitch, result.yaw, result.roll)
if all(abs(angle) < 20 for angle in angles):
    print("Within 20 degrees on each axis")
```

---

## Available Estimators

```python
from uniface.headpose import HeadPose

hp = HeadPose()
```

---

## Next Steps

- [Gaze Estimation](gaze.md) - Eye gaze direction
- [Anti-Spoofing](spoofing.md) - Face liveness detection
- [Video Recipe](../recipes/video-webcam.md) - Real-time processing
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
