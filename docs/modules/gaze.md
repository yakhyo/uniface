# Gaze Estimation

Gaze estimation predicts where a person is looking (pitch and yaw angles).

<DemoVideo name="gaze" label="Gaze direction estimated on video, an arrow from each eye" />

---

## Available Models

`MobileGaze()` uses ResNet-34 by default. See [MobileGaze results](../models.md#mobilegaze-family)
for the published errors in degrees. The API returns radians.

---

## Basic Usage

```python
import cv2
import numpy as np
from uniface.detection import RetinaFace
from uniface.gaze import MobileGaze

detector = RetinaFace()
gaze_estimator = MobileGaze()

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
    # Estimate gaze
    result = gaze_estimator.estimate(face_crop)

    # Convert to degrees
    pitch_deg = np.degrees(result.pitch)
    yaw_deg = np.degrees(result.yaw)

    print(f"Pitch: {pitch_deg:.1f}°, Yaw: {yaw_deg:.1f}°")
```

---

## Model Variants

```python
from uniface.gaze import MobileGaze
from uniface.constants import GazeWeights

# Default (ResNet34)
gaze = MobileGaze()

# Lightweight for mobile/edge
gaze = MobileGaze(model_name=GazeWeights.MOBILEONE_S0)

# ResNet50
gaze = MobileGaze(model_name=GazeWeights.RESNET50)
```

---

## Output Format

```python
result = gaze_estimator.estimate(face_crop)

# GazeResult dataclass
result.pitch  # Vertical angle in radians
result.yaw    # Horizontal angle in radians
```

### Angle Convention

<figure>
  <img src="@figures/gaze_angles.jpg" alt="A 3D head with an arrow from the eye and the pitch and yaw angles, and eyes looking to the plus and minus side of each">
  <figcaption>The two gaze angles. Only the eyes move, and left and right mean the sides of the image.</figcaption>
</figure>

- **Pitch**: Vertical gaze angle
  - Positive = looking up
  - Negative = looking down

- **Yaw**: Horizontal gaze angle
  - Positive = looking to the subject's own right, which is the left side of the image
  - Negative = looking to the subject's own left, which is the right side of the image

---

## Visualization

```python
from uniface.draw import draw_gaze

# Detect faces
faces = detector.detect(image)

for face in faces:
    x1, y1, x2, y2 = map(int, face.bbox)
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        continue
    face_crop = image[y1:y2, x1:x2]
    result = gaze_estimator.estimate(face_crop)

    # Draw gaze arrow on image
    draw_gaze(image, face.bbox, result.pitch, result.yaw, landmarks=face.landmarks)

cv2.imwrite("gaze_output.jpg", image)
```

<figure>
  <img src="@figures/gaze.jpg" alt="Gaze Estimation">
  <figcaption>Gaze direction arrows with pitch/yaw angle labels</figcaption>
</figure>

### Custom Visualization

```python
import cv2
import numpy as np

def draw_gaze_custom(image, bbox, pitch, yaw, length=100, color=(0, 255, 0)):
    """Draw custom gaze arrow."""
    x1, y1, x2, y2 = map(int, bbox)

    # Face center
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    # Calculate endpoint
    dx = -length * np.sin(yaw) * np.cos(pitch)
    dy = -length * np.sin(pitch)

    # Draw arrow
    end_x = int(cx + dx)
    end_y = int(cy + dy)

    cv2.arrowedLine(image, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)

    return image
```

---

## Real-Time Gaze Tracking

```python
import cv2
import numpy as np
from uniface.detection import RetinaFace
from uniface.gaze import MobileGaze
from uniface.draw import draw_gaze

detector = RetinaFace()
gaze_estimator = MobileGaze()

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
        result = gaze_estimator.estimate(face_crop)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw gaze
        draw_gaze(frame, face.bbox, result.pitch, result.yaw, landmarks=face.landmarks)

        # Display angles
        pitch_deg = np.degrees(result.pitch)
        yaw_deg = np.degrees(result.yaw)
        label = f"P:{pitch_deg:.0f} Y:{yaw_deg:.0f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Gaze Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Use Cases

### Gaze Direction Classification

Use a valid `face_crop` from the detection loop above. This example converts radians to degrees
and labels directions from the subject's perspective. The 20° cutoff is illustrative.

```python
import numpy as np

def classify_gaze_direction(result, threshold=20):
    """Classify gaze into directions."""
    pitch_deg = np.degrees(result.pitch)
    yaw_deg = np.degrees(result.yaw)

    directions = []

    if pitch_deg > threshold:
        directions.append("up")
    elif pitch_deg < -threshold:
        directions.append("down")

    if yaw_deg > threshold:
        directions.append("right")
    elif yaw_deg < -threshold:
        directions.append("left")

    if not directions:
        return "center"

    return " ".join(directions)

# Usage
result = gaze_estimator.estimate(face_crop)
direction = classify_gaze_direction(result)
print(f"Looking: {direction}")
```

---

## Available Estimators

```python
from uniface.gaze import MobileGaze

gaze = MobileGaze()
```

---

## Next Steps

- [Head Pose Estimation](headpose.md) - 3D head orientation
- [Anti-Spoofing](spoofing.md) - Face liveness detection
- [Privacy](privacy.md) - Face anonymization
- [Video Recipe](../recipes/video-webcam.md) - Real-time processing
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
