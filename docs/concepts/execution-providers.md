# Execution Providers

ONNX Runtime exposes execution providers. UniFace requests a list of providers for each ONNX session.

## Automatic Provider Selection

[UniFace's provider helper](https://github.com/yakhyo/uniface/blob/main/uniface/onnx_utils.py)
includes CoreML if available, then CUDA if available, and always appends CPU.
On macOS, [MODNet](https://github.com/yakhyo/uniface/blob/main/uniface/matting/modnet.py) and the
`MOBILENETV3` [RobustVideoMatting](https://github.com/yakhyo/uniface/blob/main/uniface/matting/rvm.py) model
override even an explicit selection and use only `CPUExecutionProvider`.

```python
from uniface.onnx_utils import get_available_providers

print("UniFace default order:", get_available_providers())
```

## Explicit Provider Selection

You can specify which execution provider to use by passing the `providers` parameter:

```python
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace

# Force CPU execution (even if GPU is available)
detector = RetinaFace(providers=['CPUExecutionProvider'])
recognizer = ArcFace(providers=['CPUExecutionProvider'])

# Use CUDA with CPU fallback
detector = RetinaFace(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
```

All **ONNX-based** model classes accept the `providers` parameter:

- Detection: `RetinaFace`, `SCRFD`, `CenterFace`, `YOLOv5Face`, `YOLOv8Face`, `BlazeFace`
- Recognition: `AdaFace`, `ArcFace`, `AuraFace`, `EdgeFace`, `HyperFace`, `MobileFace`, `SphereFace`
- Landmarks: `Landmark106`, `PIPNet`, `FaceMesh`
- Gaze: `MobileGaze`
- Head pose: `HeadPose`
- Parsing: `BiSeNet`, `SegFormer`, `XSeg`
- Matting: `MODNet`, `PPMatting`, `RobustVideoMatting`
- Attributes: `AgeGender`, `FairFace`, `FaceAttribNet`
- Anti-Spoofing: `MiniFASNet`
- Quality: `EDifFIQA`

::: info Non-ONNX components
- **Emotion** uses TorchScript and selects its device automatically (`mps` / `cuda` / `cpu`). It does **not** accept the `providers` parameter.
- **BlurFace** is a pure OpenCV utility and does not load any model.
:::

---

## Check Available Providers

```python
import onnxruntime as ort

providers = ort.get_available_providers()
print("Available providers:", providers)
```

Compare this list with the requested order above. ONNX Runtime may expose additional providers.

## Platform-Specific Setup

### Apple Silicon

Install [the CPU extra](../installation.md#quick-install) and check for `CoreMLExecutionProvider`.
CoreML does not speed up every model, so the automatic choice depends on the model:

- `RetinaFace`, `SCRFD` and `YOLOv8Face` fix the input size and use CoreML's MLProgram format. This needs
  ONNX Runtime 1.21 or newer and an `input_size` whose sides are multiples of 32. Otherwise they use the CPU.
- `CenterFace`, `BlazeFace`, `EdgeFace`, `SegFormer`, `PPMatting` and `RetinaFace(dynamic_size=True)` use the
  CPU, which is faster for them. Pass `providers=['CoreMLExecutionProvider']` to use CoreML anyway.
- Other ONNX models request CoreML.

On an Apple M4 with ONNX Runtime 1.32.0, `RetinaFace().detect` took 11.2 ms on `assets/source/detect_group.jpg`,
and 57 ms with the dynamic input size that UniFace 4.7.0 used (median of up to 50 runs after 3 warm-up runs).
Time both providers on your own machine.

### NVIDIA GPU (CUDA)

Follow the [CUDA installation instructions](../installation.md#linuxwindows-with-nvidia-gpu).
Check for `CUDAExecutionProvider` in the output above.

### CPU Fallback

Use `providers=["CPUExecutionProvider"]` for a CPU-only comparison.

## Internal API

For advanced use cases, you can access the provider utilities:

```python
from uniface.onnx_utils import get_available_providers, create_onnx_session

# Check available providers
providers = get_available_providers()
print(f"Available: {providers}")

# For an existing ONNX file, call create_onnx_session(model_path, providers).
```

## Performance Tips

Create the detector once and reuse its session. To compare providers or input sizes,
run the same images through each configuration and record both timing and detection results.

```python
import cv2
from pathlib import Path
from uniface import RetinaFace

detector = RetinaFace()
for path in Path("input_images").glob("*.jpg"):
    image = cv2.imread(str(path))
    if image is not None:
        print(path, len(detector.detect(image)))
```

## Troubleshooting

If CUDA is missing, check the [runtime installation](../installation.md#cuda-not-detected).
On macOS, check the [Python architecture](../installation.md#performance-issues-on-mac).

## Next Steps

- [Model Cache & Offline](model-cache-offline.md) - Model management
- [Thresholds & Calibration](thresholds-calibration.md) - Tuning parameters
