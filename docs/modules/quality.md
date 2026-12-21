# Face Image Quality Assessment

[eDifFIQA](https://github.com/yakhyo/face-image-quality-assessment) assigns a scalar quality score to
an aligned face crop. Use the score to rank crops from the same model before recognition.

<figure>
  <img src="@figures/quality.jpg" alt="Face quality ranking">
  <figcaption>eDifFIQA(L): faces from one photograph, ranked worst to best</figcaption>
</figure>

---

## Available Models

`EDifFIQA()` defaults to `EDifFIQAWeights.T`. See the
[Model Zoo](../models.md#ediffiqa-family) for the four backbones and file sizes.

---

## Basic Usage

```python
import cv2
from uniface.detection import SCRFD
from uniface.quality import EDifFIQA

detector = SCRFD(confidence_threshold=0.3)
quality = EDifFIQA()

image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")
faces = detector.detect(image)

for face in faces:
    result = quality.predict(image, face.landmarks)
    print(f"Quality: {result.score:.4f}")
```

`predict` aligns the face using the 5-point landmarks and runs inference. To skip alignment (pre-aligned 112x112 crop), call `score_aligned` instead:

```python
result = quality.score_aligned(aligned_face)
```

The example uses a detection cutoff of 0.3. Lowering SCRFD's default of 0.5 passes more candidates
to the quality model and can also admit false detections.

---

## Output Format

```python
result = quality.predict(image, face.landmarks)

# QualityResult dataclass
result.score   # float, higher = better
```

Higher scores indicate higher predicted quality. The score is not a calibrated probability.
To select a cutoff, measure how filtering affects recognition and the number of rejected images
on held-out data.

---

## Model Variants

```python
from uniface.quality import EDifFIQA
from uniface.constants import EDifFIQAWeights

# Default (T)
quality = EDifFIQA()

# Other backbones
quality = EDifFIQA(model_name=EDifFIQAWeights.S)
quality = EDifFIQA(model_name=EDifFIQAWeights.M)
quality = EDifFIQA(model_name=EDifFIQAWeights.L)
```

---

## Visualization

```python
from uniface.draw import draw_quality_score

for face in faces:
    result = quality.predict(image, face.landmarks)
    draw_quality_score(image, face.bbox, result.score)

cv2.imwrite("quality_output.jpg", image)
```

The default drawing thresholds use red for `score < 0.3`, orange for `0.3 <= score < 0.6` and green
for `score >= 0.6`. Set `low_threshold` and `high_threshold` to change the colors.
These defaults affect visualization only.

---

## Use Cases

### Filter Low-Quality Faces Before Recognition

```python
from uniface.detection import SCRFD
from uniface.quality import EDifFIQA
from uniface.recognition import ArcFace

detector = SCRFD(confidence_threshold=0.3)
quality = EDifFIQA()
recognizer = ArcFace()

MIN_QUALITY = 0.5  # tune on your data

for face in detector.detect(image):
    score = quality.predict(image, face.landmarks).score
    if score < MIN_QUALITY:
        continue
    face.embedding = recognizer.get_normalized_embedding(image, face.landmarks)
```

### Rank Faces in a Video

Using the models above, pass an iterable of BGR images as `frames`. The loop considers all detections in the clip.

```python
best = (None, -1.0)  # (frame_idx, score)

for idx, frame in enumerate(frames):
    for face in detector.detect(frame):
        score = quality.predict(frame, face.landmarks).score
        if score > best[1]:
            best = (idx, score)

if best[0] is not None:
    print(f"Best frame: {best[0]} (quality {best[1]:.4f})")
```

### Best-of-N Enrollment

Pick the highest-scoring face from a short capture for face enrollment:

```python
def best_face_from_capture(frames, detector, quality):
    """Return the (frame, face) with the highest quality across frames."""
    best = (None, None, -1.0)
    for frame in frames:
        for face in detector.detect(frame):
            score = quality.predict(frame, face.landmarks).score
            if score > best[2]:
                best = (frame, face, score)
    return best  # (frame, face, score)
```

---

## Real-Time Webcam

```python
import cv2
from uniface.detection import SCRFD
from uniface.quality import EDifFIQA
from uniface.draw import draw_quality_score

detector = SCRFD(confidence_threshold=0.3)
quality = EDifFIQA()

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    for face in detector.detect(frame):
        result = quality.predict(frame, face.landmarks)
        draw_quality_score(frame, face.bbox, result.score)

    cv2.imshow("Face Quality", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Reference

- Paper: ["eDifFIQA: Towards Efficient Face Image Quality Assessment based on Denoising Diffusion Probabilistic Models"](https://ieeexplore.ieee.org/document/10468647) (Babnik et al., IEEE T-BIOM 2024)
- Code: [yakhyo/face-image-quality-assessment](https://github.com/yakhyo/face-image-quality-assessment) — PyTorch inference, ONNX export, and ONNX Runtime inference. ONNX weights for UniFace are mirrored here.

---

## Next Steps

- [Recognition](recognition.md) - Run recognition only on high-quality faces
- [Anti-Spoofing](spoofing.md) - Liveness check
- [Detection](detection.md) - Face detection
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
