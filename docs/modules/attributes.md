# Attributes

Facial attribute analysis for age, gender, race, emotion, and face state detection (eye openness, glasses, mask).

<DemoVideo name="attributes" label="Emotion, age and gender predicted on video" />

---

## Available Models

[Attribute models](../models.md#attribute-analysis-models) return predictions from predefined label sets.
An age estimate, race category, gender label or expression classification can be wrong.
These examples use a BGR `image`. For snippets that take a `face`, use a detection from that image.

---

## AgeGender

AgeGender estimates age in years and predicts a binary gender label.

### Basic Usage

```python
from uniface.attribute import AgeGender
from uniface.detection import RetinaFace

detector = RetinaFace()
age_gender = AgeGender()

faces = detector.detect(image)

for face in faces:
    result = age_gender.predict(image, face)
    print(f"Gender: {result.sex}")  # "Female" or "Male"
    print(f"Age: {result.age} years")
    # face.gender and face.age are also set automatically
```

### Output

```python
# DemographyResult fields
result.gender     # 0=Female, 1=Male
result.sex        # "Female" or "Male" (property)
result.age        # int, age in years
result.age_group  # None (not provided by this model)
result.race       # None (not provided by this model)
```

---

## FairFace

<figure>
  <img src="@figures/demography.jpg" alt="Predicted age group and sex">
  <figcaption>FairFace: predicted age group and sex, ordered youngest to oldest</figcaption>
</figure>

FairFace predicts a gender label, an age group and a race category.

### Basic Usage

```python
from uniface.attribute import FairFace
from uniface.detection import RetinaFace

detector = RetinaFace()
fairface = FairFace()

faces = detector.detect(image)

for face in faces:
    result = fairface.predict(image, face)
    print(f"Gender: {result.sex}")
    print(f"Age Group: {result.age_group}")
    print(f"Race: {result.race}")
    # face.gender, face.age_group, face.race are also set automatically
```

### Output

```python
# DemographyResult fields
result.gender     # 0=Female, 1=Male
result.sex        # "Female" or "Male"
result.age        # None (not provided by this model)
result.age_group  # "20-29", "30-39", etc.
result.race       # Race/ethnicity label
```

### Race Categories

| Label |
|-------|
| White |
| Black |
| Latino Hispanic |
| East Asian |
| Southeast Asian |
| Indian |
| Middle Eastern |

### Age Groups

| Group |
|-------|
| 0-2 |
| 3-9 |
| 10-19 |
| 20-29 |
| 30-39 |
| 40-49 |
| 50-59 |
| 60-69 |
| 70+ |

---

## Emotion

<figure>
  <img src="@figures/emotion.jpg" alt="Emotion classes">
  <figcaption>AffectNet-8: one subject per predicted class</figcaption>
</figure>

`Emotion` classifies facial expressions. Install a version of
[PyTorch with TorchScript support](../installation.md#emotion-and-pytorch) first.

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.attribute import Emotion
from uniface.constants import EmotionWeights

detector = RetinaFace()
emotion = Emotion(model_name=EmotionWeights.AFFECNET7)

faces = detector.detect(image)

for face in faces:
    result = emotion.predict(image, face)
    print(f"Emotion: {result.emotion}")
    print(f"Confidence: {result.confidence:.2%}")
```

### Emotion Classes

**7-Class (AFFECNET7)**

| Label |
|-------|
| Neutral |
| Happy |
| Sad |
| Surprise |
| Fear |
| Disgust |
| Angry |

**8-Class (AFFECNET8)**

| Label |
|-------|
| Neutral |
| Happy |
| Sad |
| Surprise |
| Fear |
| Disgust |
| Angry |
| Contempt |

### Model Variants

```python
from uniface.attribute import Emotion
from uniface.constants import EmotionWeights

# 7-class emotion
emotion = Emotion(model_name=EmotionWeights.AFFECNET7)

# 8-class emotion
emotion = Emotion(model_name=EmotionWeights.AFFECNET8)
```

---

## HSEmotion

`HSEmotion` runs on ONNX Runtime, so it needs no PyTorch. It takes the same input as `Emotion` and returns the same
labels. It is somewhat less accurate; see the [comparison](../models.md#emotion-detection).

```python
from uniface.attribute import HSEmotion
from uniface.constants import HSEmotionWeights

# 7 classes
emotion = HSEmotion()

# 8 classes, adds contempt
emotion = HSEmotion(model_name=HSEmotionWeights.B0_8)

result = emotion.predict(image, face)
print(result.emotion, f"{result.confidence:.2%}")
```

---

## FaceAttribNet

Pass an image and a detected face to predict eye openness for each eye, eyeglasses, a face mask and sunglasses. Based on Qualcomm's [Facial-Attribute-Detection](https://github.com/qualcomm/ai-hub-models/tree/main/src/qai_hub_models/models/face_attrib_net) model.

<figure>
  <img src="@figures/face_states.jpg" alt="Face Attribute Detection">
  <figcaption>Face state prediction: a probability per attribute, with probabilities of 0.5 or higher highlighted</figcaption>
</figure>

::: warning Multi-label output
The five values come from independent binary heads: they do not sum to 1 and
several can be high at once (a face can wear both sunglasses and a mask).
Apply the cutoff to each attribute separately.
:::

### Basic Usage

```python
from uniface.attribute import FaceAttribNet
from uniface.detection import RetinaFace

detector = RetinaFace()
face_attrib = FaceAttribNet()

faces = detector.detect(image)

for face in faces:
    result = face_attrib.predict(image, face)
    print(result.as_dict())              # probabilities by attribute
    print(result.labels(threshold=0.5))  # e.g. ['left_eye_open', 'right_eye_open', 'eyeglasses']
    # face.left_eye_open, face.right_eye_open, face.eyeglasses,
    # face.mask, face.sunglasses are also set automatically
```

### Output

```python
# FaceStateResult fields (all probabilities in [0, 1])
result.left_eye_open   # Probability the left eye is open
result.right_eye_open  # Probability the right eye is open
result.eyeglasses      # Probability eyeglasses are present
result.mask            # Probability a face mask is present
result.sunglasses      # Probability sunglasses are present

result.as_dict()            # name -> probability mapping
result.labels(0.5)          # names of attributes above the threshold
```

<figure>
  <img src="@figures/face_states_alt.jpg" alt="Five face states across five subjects">
  <figcaption>In the sunglasses example, the model predicts sunglasses above the cutoff and both eye-open scores below it</figcaption>
</figure>

The [demo renderer](https://github.com/yakhyo/uniface/blob/main/tools/demo/build_demos.py#L474)
highlights values at or above 0.5. [`result.labels()`](https://github.com/yakhyo/uniface/blob/main/uniface/types.py)
uses a strict `>` comparison, so it excludes values exactly equal to the cutoff.
Both `eyeglasses` and `mask` can appear in the same result.

---

## Available Attribute Models

```python
from uniface.attribute import AgeGender, Emotion, FaceAttribNet, FairFace

age_gender = AgeGender()
fairface = FairFace()
emotion = Emotion()  # requires the optional `torch` dependency
face_attrib = FaceAttribNet()
```

---

## Combining Models

### Full Attribute Analysis

```python
from uniface.attribute import AgeGender, FairFace
from uniface.detection import RetinaFace

detector = RetinaFace()
age_gender = AgeGender()
fairface = FairFace()

faces = detector.detect(image)

for face in faces:
    # Estimate age from AgeGender
    ag_result = age_gender.predict(image, face)

    # Get race from FairFace
    ff_result = fairface.predict(image, face)

    print(f"Gender: {ag_result.sex}")
    print(f"Estimated age: {ag_result.age}")
    print(f"Age Group: {ff_result.age_group}")
    print(f"Race: {ff_result.race}")
```

### Using FaceAnalyzer

```python
from uniface.analyzer import FaceAnalyzer
from uniface.attribute import AgeGender
from uniface.detection import RetinaFace

analyzer = FaceAnalyzer(
    detector=RetinaFace(),
    predictors=[AgeGender()],
)

faces = analyzer.analyze(image)

for face in faces:
    print(f"Age: {face.age}, Gender: {face.sex}")
```

---

## Visualization

```python
import cv2

def draw_attributes(image, face, result):
    """Draw attributes on image."""
    x1, y1, x2, y2 = map(int, face.bbox)

    # Draw bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Build label
    label = f"{result.sex}"
    if result.age is not None:
        label += f", {result.age}y"
    if result.age_group:
        label += f", {result.age_group}"
    if result.race:
        label += f", {result.race}"

    # Draw label
    cv2.putText(
        image, label, (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
    )

    return image

# Usage
for face in faces:
    result = age_gender.predict(image, face)
    image = draw_attributes(image, face, result)

cv2.imwrite("attributes.jpg", image)
```

---

## Accuracy Notes

The [FairFace study](https://arxiv.org/abs/1908.04913) compares classification performance across
groups on the authors' evaluation datasets. Measure errors on representative data before relying on
these predictions. For `FaceAttribNet`, evaluate each output separately.

---

## Next Steps

- [Parsing](parsing.md) - Face semantic segmentation
- [Gaze](gaze.md) - Gaze estimation
- [Image Pipeline Recipe](../recipes/image-pipeline.md) - Complete workflow
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
