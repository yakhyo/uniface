# Anti-Spoofing

MiniFASNet predicts whether a detected face appears live or spoofed.

<figure>
  <img src="@figures/spoofing.jpg" alt="Anti-spoofing on a live capture and two replays">
  <figcaption>MiniFASNet: the same setup captured live, then re-presented as a printed photo and on a tablet screen</figcaption>
</figure>

The [demo](https://github.com/yakhyo/uniface/blob/main/tools/demo/build_demos.py) illustrates three captures.
It does not establish detection rates for any attack type.

---

## Available Models

`MiniFASNet()` defaults to `V2`. See the [crop scales](../models.md#minifasnet-family).
The examples use a BGR `image` and a bounding box for each detected `face`.

---

## Basic Usage

```python
import cv2
from uniface.detection import RetinaFace
from uniface.spoofing import MiniFASNet

detector = RetinaFace()
spoofer = MiniFASNet()

image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")
faces = detector.detect(image)

for face in faces:
    result = spoofer.predict(image, face.bbox)

    label = "Real" if result.is_real else "Fake"
    print(f"{label}: {result.confidence:.1%}")
```

---

## Output Format

```python
result = spoofer.predict(image, face.bbox)

# SpoofingResult dataclass
result.is_real     # True = real, False = fake
result.confidence  # 0.0 to 1.0, probability of the predicted label (real or fake), not P(real)
```

---

## Model Variants

```python
from uniface.spoofing import MiniFASNet
from uniface.constants import MiniFASNetWeights

# Default (V2)
spoofer = MiniFASNet()

# V1SE variant
spoofer = MiniFASNet(model_name=MiniFASNetWeights.V1SE)
```

## Confidence Thresholds

`is_real` is true only when the probability of the real class exceeds 0.5. Otherwise the model
predicts a spoof. For a live prediction, `confidence` is the real-class probability. For a spoof
prediction, it is the sum of both spoof probabilities.
Check the label before applying an extra cutoff. See the
[worked example](../concepts/thresholds-calibration.md#anti-spoofing-thresholds).

---

## Visualization

```python
import cv2

def draw_spoofing_result(image, face, result):
    """Draw spoofing result on image."""
    x1, y1, x2, y2 = map(int, face.bbox)

    # Color based on result
    color = (0, 255, 0) if result.is_real else (0, 0, 255)
    label = "Real" if result.is_real else "Fake"

    # Draw bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    # Draw label
    text = f"{label}: {result.confidence:.1%}"
    cv2.putText(image, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return image

# Usage
for face in faces:
    result = spoofer.predict(image, face.bbox)
    image = draw_spoofing_result(image, face, result)

cv2.imwrite("spoofing_result.jpg", image)
```

---

## Real-Time Liveness Detection

```python
import cv2
from uniface.detection import RetinaFace
from uniface.spoofing import MiniFASNet

detector = RetinaFace()
spoofer = MiniFASNet()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect(frame)

    for face in faces:
        result = spoofer.predict(frame, face.bbox)

        # Draw result
        x1, y1, x2, y2 = map(int, face.bbox)
        color = (0, 255, 0) if result.is_real else (0, 0, 255)
        label = f"{'Real' if result.is_real else 'Fake'}: {result.confidence:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Liveness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Evaluating predictions

Collect labeled live and replay samples from the camera setup you plan to use.
Report how often the model accepts a replay and how often it rejects a live sample.
Keep identity matching separate from the liveness decision.

---

## Available Spoofers

```python
from uniface.spoofing import MiniFASNet

spoofer = MiniFASNet()
```

---

## Next Steps

- [Privacy](privacy.md) - Face anonymization
- [Detection](detection.md) - Face detection
- [Recognition](recognition.md) - Face recognition
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
