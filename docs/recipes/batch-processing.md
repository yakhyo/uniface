# Batch Processing

The first example reads JPEG files from `input_images/` and writes annotated copies to
`output_images/`. It skips unreadable files. Choose a separate output folder to preserve the originals.

## Basic Batch Processing

```python
import cv2
from pathlib import Path
from uniface.detection import RetinaFace
from uniface.draw import draw_detections

detector = RetinaFace()

def process_directory(input_dir, output_dir):
    """Process all images in a directory."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for image_path in input_path.glob("*.jpg"):
        print(f"Processing {image_path.name}...")

        image = cv2.imread(str(image_path))
        if image is None:
            continue
        faces = detector.detect(image)

        print(f"  Found {len(faces)} face(s)")

        draw_detections(image=image, faces=faces)
        if not cv2.imwrite(str(output_path / image_path.name), image):
            raise OSError(f"Could not save {image_path.name}")

# Usage
process_directory("input_images/", "output_images/")
```

---

## With Progress Bar

Import `tqdm` from `tqdm` and replace the loop header inside `process_directory` with
`for image_path in tqdm(list(input_path.glob("*.jpg")), desc="Processing"):`.

## Extract Embeddings

Put one portrait per file in `faces/`. Only images with exactly one detection contribute a vector.

```python
from pathlib import Path

import cv2
import numpy as np
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

detector = RetinaFace()
recognizer = ArcFace()

embeddings = {}
for image_path in Path("faces/").glob("*.jpg"):
    image = cv2.imread(str(image_path))
    if image is None:
        continue
    faces = detector.detect(image)

    if len(faces) == 1:
        embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
        embeddings[image_path.stem] = embedding

# Save embeddings
np.savez("embeddings.npz", **embeddings)
```

---

## See Also

- [Video & Webcam](video-webcam.md) - Real-time processing
- [Face Search](face-search.md) - Search through embeddings
- [Image Pipeline](image-pipeline.md) - Full analysis pipeline
- [Detection Module](../modules/detection.md) - Detection options
