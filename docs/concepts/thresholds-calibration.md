# Thresholds & Calibration

A detection score ranks candidate faces. Cosine similarity compares two embeddings. A liveness score describes a
model prediction. Choose a threshold for the decision you need to make.

## Detection Thresholds

### Confidence Threshold

[RetinaFace](https://github.com/yakhyo/uniface/blob/main/uniface/detection/retinaface.py) keeps scores
strictly above `confidence_threshold`. [SCRFD](https://github.com/yakhyo/uniface/blob/main/uniface/detection/scrfd.py)
also keeps scores equal to the threshold. Both default to `0.5`.
Lower the threshold to retain more candidates, then inspect both missed faces and false detections on your images.

```python
from uniface import RetinaFace

detector = RetinaFace(confidence_threshold=0.5)
```

### NMS Threshold

Non-Maximum Suppression removes overlapping detections:

```python
# Default
detector = RetinaFace(nms_threshold=0.4)

# Stricter (fewer overlapping boxes)
detector = RetinaFace(nms_threshold=0.3)

# Looser (for crowded scenes)
detector = RetinaFace(nms_threshold=0.5)
```

---

### Input Size

`RetinaFace` defaults to `input_size=(640, 640)`. Compare sizes on the same images and hardware.
For an example with measured results, see [SCRFD on a crowd](../modules/detection.md#scrfd).

```python
from uniface import RetinaFace

detector = RetinaFace(input_size=(640, 640))
```

## Recognition Thresholds

### Similarity Threshold

`compute_similarity` returns a cosine similarity score. The caller decides what counts as a match.

| Operation | Default rule |
| --- | --- |
| [`FAISS.search`](../modules/stores.md), [`search.py`](https://github.com/yakhyo/uniface/blob/main/tools/search.py) and [`faiss_search.py run`](https://github.com/yakhyo/uniface/blob/main/tools/faiss_search.py) | Accept when `score > 0.4` |
| [`recognize.py`](https://github.com/yakhyo/uniface/blob/main/tools/recognize.py) | Accept when `score > 0.35` |

Equality counts as a rejection. For example, a score of `0.4` fails a strict `> 0.4` comparison and passes
`> 0.35`. Neither rule establishes a false accept rate. Measure that rate with your model and data.

### Calibration for Your Dataset

Prepare two lists of image path pairs, one for the same person and one for different people.
Use a detector that returns five alignment landmarks and the recognizer you plan to deploy.
This example skips a pair if either image is unreadable
or contains anything other than one detected face. Review the skipped counts before interpreting the result.

Supply at least one candidate threshold. The function selects the candidate with the highest fraction of correctly classified pairs.
Each pair has equal weight, so the mix of pairs affects the choice. Ties favor the first candidate.

```python
import cv2
from uniface import compute_similarity


def calibrate_threshold(same_pairs, diff_pairs, recognizer, detector, thresholds):
    def score_pairs(pairs, label):
        scores = []
        skipped = 0
        for first, second in pairs:
            embeddings = []
            for path in (first, second):
                image = cv2.imread(str(path))
                if image is None:
                    break
                faces = detector.detect(image)
                if len(faces) != 1:
                    break
                embeddings.append(recognizer.get_normalized_embedding(image, faces[0].landmarks))
            if len(embeddings) == 2:
                scores.append(float(compute_similarity(*embeddings, normalized=True)))
            else:
                skipped += 1
        print(f"{label} pairs scored: {len(scores)}, skipped: {skipped}")
        return scores

    same = score_pairs(same_pairs, "Same-person")
    different = score_pairs(diff_pairs, "Different-person")
    if not same or not different:
        raise ValueError("Provide at least one usable pair of each type.")

    def accuracy(threshold):
        accepted = sum(score > threshold for score in same)
        rejected = sum(score <= threshold for score in different)
        return (accepted + rejected) / (len(same) + len(different))

    best = max(thresholds, key=accuracy)
    return best, accuracy(best)
```

For example, with a repository checkout, run this after the function above. The pairs come from the
[verification demo](https://github.com/yakhyo/uniface/blob/main/tools/demo/build_demos.py).
This small example demonstrates the calculation. Use a separate held-out set to estimate performance.

```python
from pathlib import Path
from uniface import EdgeFace, RetinaFace

photos = Path("assets/source")
same_pairs = [(photos / "verify_bohr_1910.jpg", photos / "verify_bohr_1935.jpg")]
diff_pairs = [(photos / "verify_bohr_1910.jpg", photos / "verify_curie.jpg")]
threshold, accuracy = calibrate_threshold(
    same_pairs, diff_pairs, EdgeFace(), RetinaFace(), thresholds=[0.35, 0.4]
)
print(threshold, accuracy)
```

On held-out pairs, report the fraction of different-person pairs accepted and the fraction of
same-person pairs rejected. Report excluded pairs separately.

---

## Anti-Spoofing Thresholds

[MiniFASNet](../modules/spoofing.md) sets `is_real=True` only when `P(real) > 0.5`.
The two spoof classes count together. `confidence` is `P(real)` for a real prediction and
`1 - P(real)` for a spoof prediction. A high confidence can therefore indicate a spoof.

The [regression test](https://github.com/yakhyo/uniface/blob/main/tests/test_spoofing.py)
uses logits `[0, 0.25, 0]`. The real class has the highest individual score, yet its probability is
about 0.39, so the result is `is_real=False` with confidence about 0.61.

To apply an additional cutoff to a detected `face` in `image`, check the label first.
Here `0.7` is an example chosen by the caller.

```python
from uniface import MiniFASNet

result = MiniFASNet().predict(image, face.bbox)
if result.is_real and result.confidence > 0.7:
    print("Real prediction above the example cutoff")
else:
    print("Below cutoff or predicted spoof")
```

---

## Attribute Model Confidence

### Emotion

Given an `Emotion` instance named `emotion_predictor` and a detected `face`, this example uses
an illustrative cutoff of 0.6. The model itself returns the top class and its probability.

```python
result = emotion_predictor.predict(image, face)

# Filter low-confidence predictions
if result.confidence > 0.6:
    print(f"Emotion: {result.emotion}")
else:
    print("Uncertain emotion")
```

---

## Visualization Threshold

For drawing detections, filter by confidence:

```python
from uniface.draw import draw_detections

# Only draw high-confidence detections (confidence ≥ vis_threshold)
draw_detections(
    image=image,
    faces=faces,
    vis_threshold=0.7,
)
```

---

## Summary

| Parameter | Default | Applies to |
| --- | --- | --- |
| `confidence_threshold` | 0.5 | Candidate detections in RetinaFace and SCRFD |
| `nms_threshold` | 0.4 | Overlap suppression in RetinaFace and SCRFD |
| `FAISS.search(threshold=...)` | 0.4 | Similarity must exceed the threshold |
| `MiniFASNet` decision | `P(real) > 0.5` | Binary prediction before any caller-defined cutoff |

## Next Steps

- [Detection Module](../modules/detection.md) - Detection model options
- [Recognition Module](../modules/recognition.md) - Recognition model options
