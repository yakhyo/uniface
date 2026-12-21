# Model Cache & Offline Use

UniFace automatically downloads and caches models. This page explains how model management works.

---

## Automatic Download

Models are downloaded on first use:

```python
from uniface.detection import RetinaFace

# First run: downloads model to cache
detector = RetinaFace()

# Subsequent runs: loads from cache
detector = RetinaFace()
```

Weights come from GitHub Releases, with a [Hugging Face mirror](https://huggingface.co/yakhyo/uniface-weights)
as an automatic fallback when GitHub is unreachable. There is nothing to configure, and no
Hugging Face token is needed.

---

## Cache Location

Default cache directory:

```
~/.uniface/models/
```

**Example structure:**

```
~/.uniface/models/
├── retinaface_mnet_v2.onnx
├── arcface_mnet.onnx
├── 2d_106.onnx
├── gaze_resnet34.onnx
├── parsing_resnet18.onnx
└── ...
```

---

## Custom Cache Directory

Use the programmatic API to change the cache location at runtime:

```python
from uniface.model_store import get_cache_dir, set_cache_dir

# Set a custom cache directory
set_cache_dir('/data/models')

# Verify the current path
print(get_cache_dir())  # /data/models

# All subsequent model loads use the new directory
from uniface.detection import RetinaFace
detector = RetinaFace()  # Downloads to /data/models/
```

Or set the `UNIFACE_CACHE_DIR` environment variable (see [Environment Variables](#environment-variables) below).

---

## Pre-Download Models

Download models before deployment using the concurrent downloader:

```python
from uniface.model_store import download_models
from uniface.constants import (
    RetinaFaceWeights,
    ArcFaceWeights,
    AgeGenderWeights,
)

# Download multiple models concurrently (defaults to min(CPU count, 8) threads)
paths = download_models([
    RetinaFaceWeights.MNET_V2,
    ArcFaceWeights.MNET,
    AgeGenderWeights.DEFAULT,
])

for model, path in paths.items():
    print(f"{model.value} -> {path}")
```

Or download one at a time:

```python
from uniface.model_store import verify_model_weights
from uniface.constants import RetinaFaceWeights

path = verify_model_weights(RetinaFaceWeights.MNET_V2)
print(f"Downloaded: {path}")
```

Or use the CLI tool from a clone of the repository (`tools/` is not part of the pip package):

```bash
python tools/download_model.py --model-type retinaface
```

With no arguments, the tool downloads the entire registry. The 71 files in [UniFace 4.6.2](https://github.com/yakhyo/uniface/blob/ef0f6f61e7ac2c464f788346ed37444c9263c56a/uniface/constants.py) total about 3.89 GB (3.62 GiB).
`python tools/download_model.py --help` lists the family names.

---

## Offline Use

For air-gapped or offline environments:

### 1. Pre-download models

On a connected machine:

```python
from uniface.model_store import verify_model_weights
from uniface.constants import RetinaFaceWeights

path = verify_model_weights(RetinaFaceWeights.MNET_V2)
print(f"Copy from: {path}")
```

### 2. Copy to target machine

```bash
# Copy the entire cache directory
ssh user@offline-machine 'mkdir -p ~/.uniface'
scp -r ~/.uniface/models user@offline-machine:~/.uniface/
```

### 3. Point to the cache (if non-default location)

```python
from uniface.model_store import set_cache_dir

# Only needed if the models are not at ~/.uniface/models/
set_cache_dir('/path/to/copied/models')
```

### 4. Use normally

```python
# Models load from local cache
from uniface.detection import RetinaFace
detector = RetinaFace()  # No network required
```

---

## Model Verification

Models are verified with SHA-256 checksums:

```python
from uniface.constants import MODEL_REGISTRY, RetinaFaceWeights

# Check expected checksum
expected = MODEL_REGISTRY[RetinaFaceWeights.MNET_V2].sha256
print(f"Expected SHA256: {expected}")
```

[The downloader](https://github.com/yakhyo/uniface/blob/main/uniface/model_store.py) removes cached files
that fail verification and retries the download. If GitHub fails, including a checksum mismatch, it tries the
Hugging Face mirror with the same expected hash. If both sources fail, it raises `ConnectionError`.

## Available Models

See the [Model Zoo](../models.md) for file sizes and default weights.

## Clear Cache

Inspect the configured directory first. The example below prints the path of the default
RetinaFace file without deleting it.

```python
from pathlib import Path
from uniface import get_cache_dir
from uniface.constants import RetinaFaceWeights

cache = Path(get_cache_dir())
print(cache / f"{RetinaFaceWeights.MNET_V2.value}.onnx")
```

To clear a single model, delete its file. To clear the whole cache, delete the directory that
`get_cache_dir()` returns, after checking that it holds only UniFace weights. That path follows
`UNIFACE_CACHE_DIR`, so it also finds a custom cache. Keep a copy if you plan to work offline.

UniFace downloads missing weights the next time you use the model.

---

## Environment Variables

There are three equivalent ways to configure the cache directory:

**1. Programmatic API (recommended)**

```python
from uniface.model_store import get_cache_dir, set_cache_dir

set_cache_dir('/path/to/custom/cache')
print(get_cache_dir())  # /path/to/custom/cache
```

**2. Direct environment variable (Python)**

```python
import os
os.environ['UNIFACE_CACHE_DIR'] = '/path/to/custom/cache'

from uniface.detection import RetinaFace
detector = RetinaFace()  # Uses custom cache
```

**3. Shell environment variable**

```bash
export UNIFACE_CACHE_DIR=/path/to/custom/cache
```

All three methods set the same `UNIFACE_CACHE_DIR` environment variable under the hood. `get_cache_dir()` expands `~`. A relative path stays relative.

---

## Next Steps

- [Thresholds & Calibration](thresholds-calibration.md) - Tune model parameters
- [Detection Module](../modules/detection.md) - Detection model details
