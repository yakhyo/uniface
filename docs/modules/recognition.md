# Recognition

Face recognition extracts embeddings for identity verification and face search.

<DemoVideo name="recognition" label="Face recognition on video, matching faces against a reference photo" />

---

## Available Models

Choose a recognizer and use the same weights for enrollment and queries.
See the [Model Zoo](../models.md#face-recognition-models) for all variants and their reported results.
The examples use a BGR `image`. When a snippet uses `landmarks`, pass the five points from one face
detected in that image. The configuration snippets show alternative constructors.

## AdaFace

The [AdaFace paper](https://arxiv.org/abs/2204.00964) describes how image quality affects the training margin.

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.recognition import AdaFace

detector = RetinaFace()
recognizer = AdaFace()

# Detect face
faces = detector.detect(image)

# Extract embedding
if faces:
    embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
    print(f"Embedding shape: {embedding.shape}")  # (512,)
```

### Model Variants

```python
from uniface.recognition import AdaFace
from uniface.constants import AdaFaceWeights

# Lightweight (default)
recognizer = AdaFace(model_name=AdaFaceWeights.IR_18)

recognizer = AdaFace(model_name=AdaFaceWeights.IR_101)

# Force CPU execution
recognizer = AdaFace(providers=['CPUExecutionProvider'])
```

See [AdaFace weights and evaluation results](../models.md#adaface).

---

## ArcFace

The [ArcFace paper](https://arxiv.org/abs/1801.07698) describes the additive angular margin loss.

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

detector = RetinaFace()
recognizer = ArcFace()

# Detect face
faces = detector.detect(image)

# Extract embedding
if faces:
    embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
    print(f"Embedding shape: {embedding.shape}")  # (512,)
```

### Model Variants

```python
from uniface.recognition import ArcFace
from uniface.constants import ArcFaceWeights

# Lightweight (default)
recognizer = ArcFace(model_name=ArcFaceWeights.MNET)

recognizer = ArcFace(model_name=ArcFaceWeights.RESNET)

# Force CPU execution
recognizer = ArcFace(providers=['CPUExecutionProvider'])
```

See [ArcFace weights and evaluation results](../models.md#arcface).

---

## AuraFace

AuraFace uses a ResNet100 encoder from [fal](https://huggingface.co/fal/AuraFace-v1).

### Basic Usage

```python
from uniface.recognition import AuraFace

recognizer = AuraFace()
embedding = recognizer.get_normalized_embedding(image, landmarks)
```

See [AuraFace weights and evaluation results](../models.md#auraface).

::: info Threshold
The [AuraFace ONNX project](https://github.com/yakhyo/auraface-onnx#python-api) uses a cosine
similarity threshold of `0.3` and reports 99.0% accuracy on 1,000 LFW test pairs. UniFace's
`FAISS.search` defaults to `0.4`. Calibrate the threshold on your own data.
:::

---

## EdgeFace

`EdgeFace()` loads the XXS variant. Check the [model card and repository terms](../license-attribution.md#unclear-terms).

### Basic Usage

```python
from uniface.detection import RetinaFace
from uniface.recognition import EdgeFace

detector = RetinaFace()
recognizer = EdgeFace()

# Detect face
faces = detector.detect(image)

# Extract embedding
if faces:
    embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
    print(f"Embedding shape: {embedding.shape}")  # (512,)
```

### Model Variants

```python
from uniface.recognition import EdgeFace
from uniface.constants import EdgeFaceWeights

# Ultra-compact (default)
recognizer = EdgeFace(model_name=EdgeFaceWeights.XXS)

# Compact with LoRA
recognizer = EdgeFace(model_name=EdgeFaceWeights.XS_GAMMA_06)

# Small with LoRA
recognizer = EdgeFace(model_name=EdgeFaceWeights.S_GAMMA_05)

# Full-size
recognizer = EdgeFace(model_name=EdgeFaceWeights.BASE)

# Force CPU execution
recognizer = EdgeFace(providers=['CPUExecutionProvider'])
```

See [EdgeFace weights and evaluation results](../models.md#edgeface).

---

## HyperFace

[Idiap's HyperFace encoder](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) was trained on synthetic identities.

### Basic Usage

```python
from uniface.recognition import HyperFace

recognizer = HyperFace()
embedding = recognizer.get_normalized_embedding(image, landmarks)
```

See [HyperFace weights and evaluation results](../models.md#hyperface).

::: info Threshold
The [HyperFace ONNX project](https://github.com/yakhyo/hyperface-onnx#python-api) uses a cosine
similarity threshold of `0.3` and reports 98.4% accuracy on 1,000 LFW test pairs. UniFace's
`FAISS.search` defaults to `0.4`. Calibrate the threshold on your own data.
:::

---

## MobileFace

Lightweight face recognition models with MobileNet backbones.

### Basic Usage

```python
from uniface.recognition import MobileFace

recognizer = MobileFace()
embedding = recognizer.get_normalized_embedding(image, landmarks)
```

### Model Variants

```python
from uniface.recognition import MobileFace
from uniface.constants import MobileFaceWeights

recognizer = MobileFace(model_name=MobileFaceWeights.MNET_025)

# Python default
recognizer = MobileFace(model_name=MobileFaceWeights.MNET_V2)

recognizer = MobileFace(model_name=MobileFaceWeights.MNET_V3_LARGE)
```

See [MobileFace weights and evaluation results](../models.md#mobileface).

---

## SphereFace

Choose between [Sphere20 and Sphere36](../models.md#sphereface). The default is Sphere20.

### Basic Usage

```python
from uniface.recognition import SphereFace
from uniface.constants import SphereFaceWeights

recognizer = SphereFace(model_name=SphereFaceWeights.SPHERE20)
embedding = recognizer.get_normalized_embedding(image, landmarks)
```

See [SphereFace weights and evaluation results](../models.md#sphereface).

---

## Face Comparison

### Compute Similarity

Use two images and the corresponding sets of five landmarks with the same recognizer.

```python
from uniface.face_utils import compute_similarity
import numpy as np

# Extract embeddings
emb1 = recognizer.get_normalized_embedding(image1, landmarks1)
emb2 = recognizer.get_normalized_embedding(image2, landmarks2)

# Method 1: Using utility function
similarity = compute_similarity(emb1, emb2)

# Method 2: Direct computation (embeddings are L2-normalized 1-D vectors)
similarity = np.dot(emb1, emb2)

print(f"Similarity: {similarity:.4f}")
```

<figure>
  <img src="@figures/verification.jpg" alt="Face Verification">
  <figcaption>Pairwise face verification with cosine similarity scores</figcaption>
</figure>

### Threshold Guidelines

`compute_similarity` returns a score. `FAISS.search` and the search tools accept scores strictly
above 0.4 by default. `tools/recognize.py` uses a strict cutoff of 0.35.
See [threshold calibration](../concepts/thresholds-calibration.md#recognition-thresholds)
for a worked example with same-person and different-person pairs.

<figure>
  <img src="@figures/verification_alt.jpg" alt="Verification across long time gaps">
  <figcaption>AdaFace IR-101 on archival portraits. Genuine pairs 26 and 25 years apart score 0.58 and 0.68. Different-person pairs score 0.02 and −0.05</figcaption>
</figure>

The 26-year pair scored 0.58. Four pairs cannot establish an error rate or isolate the effects of age
and scan quality. See the [demo inputs and settings](https://github.com/yakhyo/uniface/blob/main/assets/demo/README.md).

---

## Face Alignment

Recognition models require aligned faces.

<figure>
  <img src="@figures/alignment.jpg" alt="Two tilted faces are fitted to the same five reference points and come out straight">
  <figcaption>The white square on each photo is the part that is cut out. <code>face_alignment</code> does steps 2 and 3.</figcaption>
</figure>

UniFace handles this internally:

```python
# Alignment is done automatically
embedding = recognizer.get_normalized_embedding(image, landmarks)

# Or manually align
from uniface.face_utils import face_alignment

aligned_face, _ = face_alignment(image, landmarks)
# Returns: (112x112 aligned face, inverse transform matrix)
```

---

## Building a Face Database

Provide a dictionary `person_images` mapping string IDs to image paths. The loop skips unreadable images
and enrolls a person only when the detector finds exactly one face.

```python
import cv2
import numpy as np
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

detector = RetinaFace()
recognizer = ArcFace()

# Build database
database = {}
for person_id, image_path in person_images.items():
    image = cv2.imread(image_path)
    if image is None:
        continue
    faces = detector.detect(image)

    if len(faces) == 1:
        embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
        database[person_id] = embedding

# Save for later use
np.savez('face_database.npz', **database)

# Load database
data = np.load('face_database.npz')
database = {key: data[key] for key in data.files}
```

---

## Face Search

Use the database and recognizer above with `query_image` and its five `landmarks`.

```python
def search_face(query_embedding, database, threshold=0.4):
    """Find best match in database."""
    best_match = None
    best_similarity = -1

    for person_id, db_embedding in database.items():
        similarity = np.dot(query_embedding, db_embedding)

        if similarity > best_similarity and similarity > threshold:
            best_similarity = similarity
            best_match = person_id

    return best_match, best_similarity

# Usage
query_embedding = recognizer.get_normalized_embedding(query_image, landmarks)
match, similarity = search_face(query_embedding, database)

if match is not None:
    print(f"Found: {match} (similarity: {similarity:.4f})")
else:
    print("No match found")
```

---

## Available Recognizers

```python
from uniface.recognition import ArcFace, AdaFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace

recognizer = ArcFace()
# or
recognizer = AdaFace()
# or
recognizer = EdgeFace()
```

---

## See Also

- [Detection Module](detection.md) - Detect faces first
- [Face Search Recipe](../recipes/face-search.md) - Complete search system
- [Thresholds](../concepts/thresholds-calibration.md) - Calibration guide
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
