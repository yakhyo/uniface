# Custom Models

Add your own ONNX models to UniFace.

These are implementation templates. Supply a model file, preprocessing and output decoding for your model.
The `...` and `NotImplementedError` lines mark the parts to implement. The detector and predictor
templates assume a single input tensor. The final example imports your classes from `my_module.py`.

---

## Overview

UniFace is designed to be extensible. You can add custom ONNX models by:

1. Creating a class that inherits from the appropriate base class
2. Implementing required methods
3. Using the ONNX Runtime utilities provided by UniFace

---

## Add Custom Detection Model

```python
from uniface.detection.base import BaseDetector
from uniface.onnx_utils import create_onnx_session
from uniface.types import Face
import numpy as np

class MyDetector(BaseDetector):
    # Both flags default to False, so a boxes-only detector declares neither.

    # Opt in if your detector fills Face.landmarks.
    supports_landmarks = True

    # Set this only for the five alignment landmarks
    # (left eye, right eye, nose, left mouth corner, right mouth corner).
    # With supports_alignment=False, FaceAnalyzer skips recognition.
    supports_alignment = True

    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        super().__init__(confidence_threshold=confidence_threshold)
        self.session = create_onnx_session(model_path)
        self.threshold = confidence_threshold

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        # Your preprocessing logic
        # e.g., resize, normalize, transpose
        raise NotImplementedError

    def postprocess(self, outputs, shape) -> list[Face]:
        # Your postprocessing logic
        # e.g., decode boxes, apply NMS, create Face objects
        raise NotImplementedError

    def detect(self, image: np.ndarray) -> list[Face]:
        # 1. Preprocess image
        input_tensor = self.preprocess(image)

        # 2. Run inference
        name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {name: input_tensor})

        # 3. Postprocess outputs to Face objects
        return self.postprocess(outputs, image.shape)
```

---

## Add Custom Recognition Model

```python
from uniface.recognition.base import BaseRecognizer, PreprocessConfig

class MyRecognizer(BaseRecognizer):
    def __init__(self, model_path: str, providers=None):
        preprocessing = PreprocessConfig(input_mean=127.5, input_std=127.5, input_size=(112, 112))
        super().__init__(model_path=model_path, preprocessing=preprocessing, providers=providers)

    # Optional: override preprocess() if your model expects custom normalization.
```

---

## Add Custom Per-Face Predictor

`FaceAnalyzer` runs any `BaseAttribute` subclass on each detected face via the
`predictors=` list. Implement `predict(image, face)` to read what you need from
the `Face` (bbox, landmarks), run inference, and write results back:

```python
from uniface.attribute import BaseAttribute

class MyPredictor(BaseAttribute):
    def __init__(self):
        self._initialize_model()

    def _initialize_model(self):
        ...  # load your model, e.g. self.session = onnxruntime.InferenceSession(path)

    def preprocess(self, image, *args):
        ...  # crop and normalize

    def postprocess(self, prediction):
        ...  # raw output to a result object

    def predict(self, image, face):
        blob = self.preprocess(image, face.bbox)
        prediction = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0]
        result = self.postprocess(prediction)
        face.age = result.age  # enrich the Face in-place
        return result
```

```python
from uniface import FaceAnalyzer

analyzer = FaceAnalyzer(predictors=[MyPredictor()])
faces = analyzer.analyze(image)
```

[`FaceAnalyzer`](https://github.com/yakhyo/uniface/blob/main/uniface/analyzer.py) logs a warning if a
predictor raises an exception and continues with the remaining predictors. Fields that the predictor
did not assign retain their previous values.

---

## Usage

```python
from my_module import MyDetector, MyRecognizer

# Use custom models
detector = MyDetector("path/to/detection_model.onnx")
recognizer = MyRecognizer("path/to/recognition_model.onnx")

# Use like built-in models
faces = detector.detect(image)
for face in faces:
    embedding = recognizer.get_normalized_embedding(image, face.landmarks)
```

---

## See Also

- [Detection Module](../modules/detection.md) - Built-in detection models
- [Recognition Module](../modules/recognition.md) - Built-in recognition models
- [Concepts: Overview](../concepts/overview.md) - Architecture overview
