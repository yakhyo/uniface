# Installation

Choose a runtime package for your environment and check that the expected providers are available.

---

## Requirements

- [Python 3.11–3.14](https://github.com/yakhyo/uniface/blob/main/pyproject.toml)
- **Operating Systems**: macOS, Linux, Windows

---

## Why Two Extras?

Choose one extra in a clean environment. `cpu` installs `onnxruntime` and `gpu` installs
`onnxruntime-gpu`. Both packages provide the `onnxruntime` module.
[UniFace's package metadata](https://github.com/yakhyo/uniface/blob/main/pyproject.toml)
defines separate dependency lists. Do not combine the two commands.

## Quick Install

::: code-group
```bash [CPU / Apple Silicon]
pip install "uniface[cpu]"
```
```bash [NVIDIA GPU (CUDA)]
pip install "uniface[gpu]"
```
:::

---

## Platform-Specific Installation

### macOS (Apple Silicon)

Install `uniface[cpu]`. UniFace requests CoreML when ONNX Runtime lists it.
SCRFD uses the CPU on macOS. See [provider selection](concepts/execution-providers.md).

### Linux/Windows with NVIDIA GPU

```bash
pip install "uniface[gpu]"
```

Match the ONNX Runtime build to the installed driver, CUDA and cuDNN versions.
Check the [CUDA compatibility and installation tables](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
for your release. From version 1.27, the default `onnxruntime-gpu` package on PyPI is built with CUDA 13.0
and needs CUDA 13.x and cuDNN 9.x. The separate CUDA 12 packages for those releases need CUDA 12.8 or newer.
Run `nvidia-smi` to check that the NVIDIA driver sees the GPU.

Verify GPU installation:

```python
import onnxruntime as ort
print("Available providers:", ort.get_available_providers())
# Should include: 'CUDAExecutionProvider'
```

---

### CPU-Only (All Platforms)

```bash
pip install "uniface[cpu]"
```

To force CPU execution, pass `providers=["CPUExecutionProvider"]` when creating an ONNX model.

---

## Install from Source

For development or the latest features:

```bash
git clone https://github.com/yakhyo/uniface.git
cd uniface

pip install -e ".[cpu]"   # CPU / Apple Silicon
```

For NVIDIA CUDA, replace `cpu` with `gpu` in the install command. For CPU development, use the following command.

```bash
pip install -e ".[cpu,dev]"
```

---

## FAISS Vector Store

Install FAISS to use the [vector store](modules/stores.md).

```bash
pip install faiss-cpu
```

[UniFace's store](https://github.com/yakhyo/uniface/tree/main/uniface/stores) creates a FAISS
`IndexFlatIP`. Selecting a CUDA execution provider for ONNX models does not change that index.

## Emotion and PyTorch

[HSEmotion](modules/attributes.md#hsemotion) predicts the same expressions with ONNX Runtime and does not need PyTorch.

[Emotion](https://github.com/yakhyo/uniface/blob/main/uniface/attribute/emotion.py#L95) loads TorchScript
weights with [`torch.jit.load`](https://docs.pytorch.org/docs/2.8/generated/torch.jit.load.html).
Check that your PyTorch build provides this function.

```bash
python -c "import torch; print(torch.__version__, callable(getattr(torch.jit, 'load', None)))"
```

The [demo](https://github.com/yakhyo/uniface/blob/main/tools/demo/build_demos.py) ran with `torch==2.8.0`
on macOS with Python 3.13.5. In the same environment, `torch==2.16.0` lacked this function.
`torch==2.8.0` has no wheel for Python 3.14. On Python 3.11 to 3.13, run `pip install "torch==2.8.0"`
to reproduce the tested setup. If you also need torchvision, install the matching pair with
`pip install "torch==2.8.0" "torchvision==0.23.0"`, so pip does not upgrade torch.
PyTorch 2.15 still provides `torch.jit.load`, but it
[warns](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/jit/_serialization.py#L168-L180)
that the function is not supported on Python 3.14 and later.

## Dependencies

UniFace has minimal core dependencies:

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations |
| `opencv-python` | Image processing |
| `scipy` | ByteTrack assignment and Kalman filtering |
| `requests` | Model download |
| `tqdm` | Progress bars |

**Runtime extras (install exactly one):**

| Extra | Package | Use case |
|-------|---------|---------|
| `uniface[cpu]` | `onnxruntime` | CPU inference, Apple Silicon |
| `uniface[gpu]` | `onnxruntime-gpu` | NVIDIA CUDA inference |

**Other optional packages:**

| Package | Install | Purpose |
|---------|---------|---------|
| `faiss-cpu` | `pip install faiss-cpu` | FAISS vector store |
| `torch` | [TorchScript requirements](#emotion-and-pytorch) | Emotion model (TorchScript) |
| `torchvision` | `pip install torchvision`, or the [pinned pair](#emotion-and-pytorch) with Emotion | Optional NMS backend for YOLO detectors, when constructed with `nms_mode='torchvision'` |

---

## Verify Installation

Test your installation:

```python
import uniface
print(f"UniFace version: {uniface.__version__}")

# Check available ONNX providers
import onnxruntime as ort
print(f"Available providers: {ort.get_available_providers()}")

# Quick test
from uniface.detection import RetinaFace
from uniface.parsing import BiSeNet, SegFormer, XSeg
detector = RetinaFace()
print("Installation successful!")
```

---

## Upgrading

When upgrading UniFace, stay consistent with your runtime extra:

```bash
pip install --upgrade "uniface[cpu]"   # or uniface[gpu]
```

If you are switching from CPU to GPU (or vice versa):

```bash
pip uninstall onnxruntime onnxruntime-gpu -y
pip install "uniface[gpu]"   # install the one you want
```

---

## Pre-release Versions

To include pre-releases when upgrading, use [pip's `--pre` option](https://pip.pypa.io/en/stable/cli/pip_install/#pre-release-versions).
A stable release may still be selected.

```bash
pip install --upgrade --pre "uniface[cpu]"
```

## Troubleshooting

### onnxruntime Not Found

If you see:

```
ImportError: onnxruntime is not installed. Install it with one of:
  pip install "uniface[cpu]"   # CPU / Apple Silicon
  pip install "uniface[gpu]"   # NVIDIA GPU (CUDA)
Do not install both — they conflict.
```

You installed uniface without an extra. Run the appropriate command above.

---

### Both onnxruntime and onnxruntime-gpu Installed

If you previously ran `pip install "uniface[gpu]"` on top of a `pip install "uniface[cpu]"`
(or vice versa), you may have both packages installed simultaneously, which causes conflicts.
Fix it with:

```bash
pip uninstall onnxruntime onnxruntime-gpu -y
pip install "uniface[gpu]"   # or uniface[cpu]
```

---

### Import Errors

Check that Python is in the supported range of 3.11 through 3.14.

```bash
python --version
# Should show: Python 3.11.x through 3.14.x
```

---

### Model Download Issues

Models are automatically downloaded on first use. If downloads fail:

```python
from uniface.model_store import verify_model_weights
from uniface.constants import RetinaFaceWeights

# Manually download a model
model_path = verify_model_weights(RetinaFaceWeights.MNET_V2)
print(f"Model downloaded to: {model_path}")
```

---

### CUDA Not Detected

Check whether `onnxruntime.get_available_providers()` includes `CUDAExecutionProvider`.
Run `nvidia-smi` to confirm that the driver sees the GPU.
Verify the [runtime build and CUDA requirements](#linuxwindows-with-nvidia-gpu) and make sure
you installed only one ONNX Runtime package in the interpreter running your application.

### Performance Issues on Mac

Verify you're using the ARM64 build (not x86_64 via Rosetta):

```bash
python -c "import platform; print(platform.machine())"
# Should show: arm64 (not x86_64)
```

---

## Next Steps

- [Quickstart Guide](quickstart.md) - Analyze a photo
- [Execution Providers](concepts/execution-providers.md) - Hardware acceleration setup
