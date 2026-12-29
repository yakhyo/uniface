# Model Zoo

The default badge marks the Python constructor's `model_name`. File sizes are in MiB (1,048,576 bytes),
rounded to one decimal place after checking each cached file against its
[registry SHA-256](https://github.com/yakhyo/uniface/blob/main/uniface/constants.py).
Scores come from the linked evaluations. A dash means the cited table has no verified result for that variant.

See [datasets](datasets.md), [weight licenses](license-attribution.md) and [offline use](concepts/model-cache-offline.md).

## Face Detection Models

Easy, Medium and Hard are WIDER FACE validation subsets. Evaluation scales differ across the tables.
For local timing, see [what the video timer includes](modules/detection.md#performance-comparison).

### RetinaFace Family

[RetinaFace validation results](https://github.com/yakhyo/retinaface-pytorch#multi-scale-image-resizing) use multi-scale testing.
The [RESNET50 file](https://huggingface.co/TheEeeeLin/HivisionIDPhotos_matting/blob/main/retinaface-resnet50.onnx)
has a different source. The table omits scores for that file because the linked evaluation does not cover it.

| `RetinaFace` weights | MiB | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| `MNET_025` | 1.7 | 88.48% | 87.02% | 80.61% |
| `MNET_050` | 6.3 | 89.42% | 87.97% | 82.40% |
| `MNET_V1` | 15.9 | 90.59% | 89.14% | 84.13% |
| `MNET_V2` <Badge type="tip" text="default" /> | 11.9 | 91.70% | 91.03% | 86.60% |
| `RESNET18` | 45.8 | 92.50% | 91.02% | 86.63% |
| `RESNET34` | 84.4 | 94.16% | 93.12% | 88.90% |
| `RESNET50` | 104.4 | — | — | — |

### SCRFD Family

[SCRFD validation results](https://github.com/yakhyo/scrfd-pytorch#results) report average precision (AP) at a single scale of 640.
These are the scores in the “Trained with this repo” column.

| `SCRFD` weights | Params | MiB | Easy | Medium | Hard |
| --- | --- | --- | --- | --- | --- |
| `SCRFD_500M_KPS` | 0.63M | 2.4 | 90.51% | 88.26% | 69.01% |
| `SCRFD_2_5G_KPS` | 0.82M | 3.2 | 93.75% | 92.14% | 78.12% |
| `SCRFD_10G_KPS` <Badge type="tip" text="default" /> | 4.23M | 16.2 | 95.28% | 94.19% | 83.24% |

### CenterFace

[CenterFace](https://github.com/Star-Clouds/CenterFace#accuracy) reports these results for a single pass on the
original image (SIO). In UniFace, `input_size` limits the resize. Set it to `None` to skip downscaling.
The detector rounds each dimension up to a multiple of 32.

| `CenterFace` weights | MiB | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | 7.0 | 92.2% | 91.1% | 78.2% |

### BlazeFace

[BlazeFace](https://github.com/yakhyo/mediapipe-face-mesh-onnx) predicts a mouth center instead of two
mouth corners. Its six points support [Face Mesh](#face-mesh-468-or-478-points) but do not provide the
five alignment points needed for recognition. `FaceAnalyzer` disables recognition with this detector.
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) describes it as a short-range
model, optimized for front-facing phone camera images. See [BlazeFace](modules/detection.md#blazeface) for its limits.

| `BlazeFace` weights | Input | Keypoints | MiB |
| --- | --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | 128×128 | 6 | 0.4 |

### YOLOv5-Face Family

The [authors' weight table](https://github.com/deepcam-cn/yolov5-face#pretrained-models) and
[ONNX export table](https://github.com/yakhyo/yolov5-face-onnx-inference#model-performance) report these validation scores.
The exporter labels the metric mAP. The authors'
[performance table](https://github.com/deepcam-cn/yolov5-face#performance) lists slightly different YOLOv5n scores. The Python class defaults to
`YOLOV5S`. [detect.py](https://github.com/yakhyo/uniface/blob/main/tools/detect.py) selects `YOLOV5M`.

| `YOLOv5Face` weights | MiB | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| `YOLOV5N` | 10.5 | 93.61% | 91.52% | 80.53% |
| `YOLOV5S` <Badge type="tip" text="default" /> | 27.8 | 94.33% | 92.61% | 83.15% |
| `YOLOV5M` | 81.3 | 95.30% | 93.76% | 85.28% |

### YOLOv8-Face Family

[YOLOv8-Face validation results](https://github.com/derronqi/yolov8-face) use a test size of 640.
The [ONNX export table](https://github.com/yakhyo/yolov8-face-onnx-inference#model-performance) labels the metric mAP.

| `YOLOv8Face` weights | MiB | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| `YOLOV8_LITE_S` | 7.4 | 93.4% | 91.2% | 78.6% |
| `YOLOV8N` <Badge type="tip" text="default" /> | 11.8 | 94.6% | 92.3% | 79.6% |

## Face Recognition Models

Each listed recognizer takes an aligned 112×112 crop and outputs 512 features per face.
Use the same weights for enrollment and comparison. See [recognition](modules/recognition.md).

### AdaFace

The [ONNX exporter](https://github.com/yakhyo/adaface-onnx#models) reports true accept rate (TAR)
at a false accept rate (FAR) of 0.01%. Its IR-101 row has no IJB-B result, so that cell comes from the R100 WebFace12M row of the
[authors' table](https://github.com/mk-minchul/AdaFace#mixed-quality-scenario-ijbb-ijbc-dataset),
which lists the same IJB-C result. See the [pretrained model terms](license-attribution.md#adaface).

| `AdaFace` weights | Backbone | Dataset | MiB | IJB-B TAR | IJB-C TAR |
| --- | --- | --- | --- | --- | --- |
| `IR_18` <Badge type="tip" text="default" /> | IR-18 | WebFace4M | 91.7 | 93.03% | 94.99% |
| `IR_50` | IR-50 | WebFace4M | 166.3 | 95.44% | 96.98% |
| `IR_101` | IR-101 | WebFace12M | 248.6 | 96.41% | 97.66% |

### ArcFace

The [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)
lists MBF (`buffalo_s`) and ResNet50 (`buffalo_l`) trained on WebFace600K.
The first three metrics are verification accuracy. The last column follows the authors' IJB-C (E4) label.

| `ArcFace` weights | Backbone | MiB | LFW | CFP-FP | AgeDB-30 | IJB-C (E4) |
| --- | --- | --- | --- | --- | --- | --- |
| `MNET` <Badge type="tip" text="default" /> | MBF | 13.0 | 99.70% | 98.00% | 96.58% | 95.02% |
| `RESNET` | ResNet50 | 166.3 | 99.83% | 99.33% | 98.23% | 97.25% |

### MobileFace

[MobileFace results](https://github.com/yakhyo/face-recognition#results) report verification accuracy
for models trained on MS1MV2.

| `MobileFace` weights | Backbone | Params | MiB | LFW | CALFW | CPLFW | AgeDB-30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MNET_025` | MobileNetV1 0.25 | 0.36M | 1.4 | 98.76% | 92.02% | 82.37% | 90.02% |
| `MNET_V2` <Badge type="tip" text="default" /> | MobileNetV2 | 2.29M | 8.7 | 99.55% | 94.87% | 86.89% | 95.16% |
| `MNET_V3_SMALL` | MobileNetV3-S | 1.25M | 4.8 | 99.30% | 93.77% | 85.29% | 92.79% |
| `MNET_V3_LARGE` | MobileNetV3-L | 3.52M | 13.4 | 99.53% | 94.56% | 86.79% | 95.13% |

### SphereFace

[SphereFace results](https://github.com/yakhyo/face-recognition#results) report verification accuracy
for models trained on MS1MV2.

| `SphereFace` weights | Backbone | Params | MiB | LFW | CALFW | CPLFW | AgeDB-30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SPHERE20` <Badge type="tip" text="default" /> | Sphere20 | 24.5M | 93.5 | 99.67% | 95.61% | 88.75% | 96.58% |
| `SPHERE36` | Sphere36 | 34.6M | 132.0 | 99.72% | 95.64% | 89.92% | 96.83% |

### EdgeFace

The [EdgeFace authors](https://github.com/otroshi/edgeface#performance) report verification accuracy, parameter
counts and computation in MFLOPs. The table shows the reported means. Check the [XXS license discrepancy](license-attribution.md#unclear-terms)
before using the default recognizer.

| `EdgeFace` weights | Params | MFLOPs | MiB | LFW | CALFW | CPLFW | CFP-FP | AgeDB-30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `XXS` <Badge type="tip" text="default" /> | 1.24M | 94.72 | 4.9 | 99.57% | 94.83% | 90.27% | 93.63% | 94.92% |
| `XS_GAMMA_06` | 1.77M | 154.00 | 6.9 | 99.73% | 95.28% | 91.58% | 94.71% | 96.08% |
| `S_GAMMA_05` | 3.65M | 306.12 | 14.1 | 99.78% | 95.55% | 92.48% | 95.74% | 97.03% |
| `BASE` | 18.23M | 1398.83 | 69.7 | 99.83% | 96.07% | 93.75% | 97.01% | 97.60% |

### AuraFace

The [AuraFace ONNX project](https://github.com/yakhyo/auraface-onnx#models) reports verification accuracy
for [fal's encoder](https://huggingface.co/fal/AuraFace-v1).

| `AuraFace` weights | Backbone | MiB | LFW | CALFW | CPLFW | CFP-FP | AgeDB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `R100` <Badge type="tip" text="default" /> | ResNet100 | 248.6 | 99.65% | 94.70% | 90.93% | 95.19% | 96.10% |

### HyperFace

The [HyperFace ONNX project](https://github.com/yakhyo/hyperface-onnx#models) reports verification accuracy
for [Idiap's encoder](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN), trained on synthetic identities.

| `HyperFace` weights | Backbone | MiB | LFW | CALFW | CPLFW | CFP | AgeDB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IR_50` <Badge type="tip" text="default" /> | IR-50 | 166.3 | 98.27% | 91.48% | 85.60% | 92.24% | 90.40% |

## Facial Landmark Models

### 106-Point Landmark Detection

See the [landmark guide](modules/landmarks.md) for prediction and drawing examples.

| `Landmark106` weights | Points | MiB |
| --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | 106 | 4.8 |

**Landmark Groups:**

| Group | Points | Count |
|-------|--------|-------|
| Face contour | 0-32 | 33 points |
| Left eye | 33-42 | 10 points |
| Left eyebrow | 43-51 | 9 points |
| Mouth | 52-71 | 20 points |
| Nose | 72-86 | 15 points |
| Right eye | 87-96 | 10 points |
| Right eyebrow | 97-105 | 9 points |

Left and right are as seen in the image.

### PIPNet (98 / 68 points)

The [PIPNet export table](https://github.com/yakhyo/pipnet-onnx#models) identifies the training datasets.
UniFace chooses the mean face from the number of output landmarks.

| `PIPNet` weights | Points | Backbone | Dataset | MiB |
| --- | --- | --- | --- | --- |
| `WFLW_98` <Badge type="tip" text="default" /> | 98 | ResNet-18 | WFLW (supervised) | 47.0 |
| `DW300_CELEBA_68` | 68 | ResNet-18 | 300W+CelebA (GSSL) | 45.7 |

### Face Mesh (468 or 478 points)

Both [Face Mesh exports](https://github.com/yakhyo/mediapipe-face-mesh-onnx) return 3D landmarks and
a presence score. Eye coordinates allow rotation correction. With boxes alone, UniFace uses axis-aligned
crops. Depth is relative to the face.

| `FaceMesh` weights | Points | Input | MiB |
| --- | --- | --- | --- |
| `V1_468` <Badge type="tip" text="default" /> | 468 (3D) | 192×192 | 2.4 |
| `V2_478` | 478 (3D, with irises) | 256×256 | 4.6 |

## Attribute Analysis Models

### Age & Gender Detection

`AgeGender` estimates age in years and predicts a binary gender label.
[Section 4.1 of the InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md#41-genderage)
lists it as a MobileNet-0.25 model with 0.3M parameters, trained on CelebA.

| `AgeGender` weights | Attributes | MiB |
| --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | Age, Gender | 1.3 |

### FairFace Attributes

[FairFace](https://github.com/yakhyo/fairface-onnx) predicts labels from seven race categories, two gender
categories and nine age groups. See [attribute outputs](modules/attributes.md) for the label definitions.

| `FairFace` weights | Attributes | MiB |
| --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | Race, Gender, Age Group | 81.2 |

### Emotion Detection

`Emotion` requires [PyTorch with TorchScript support](installation.md#emotion-and-pytorch). The eight-class variant adds contempt.
Use the enum names `AFFECNET7` and `AFFECNET8` as spelled below.

| `Emotion` weights | Classes | MiB |
| --- | --- | --- |
| `AFFECNET7` <Badge type="tip" text="default" /> | 7 | 17.7 |
| `AFFECNET8` | 8 | 17.7 |

[HSEmotion](https://github.com/av-savchenko/face-emotion-recognition) returns the same labels without PyTorch.

| `HSEmotion` weights | Classes | MiB |
| --- | --- | --- |
| `B2_7` <Badge type="tip" text="default" /> | 7 | 29.3 |
| `B0_8` | 8 | 15.3 |

Local measurement on the FER2013 `PrivateTest` split with [FER+](https://github.com/microsoft/FERPlus) majority labels.
Ties, `unknown` and `NF` images are left out, as are 12 images in which RetinaFace found no face. The 48×48 photos were
enlarged 4 times. For 7 classes, contempt images are left out and the contempt output is ignored. Mean recall weighs
every class equally.

| Weights | 7-class accuracy (3,338 faces) | 7-class mean recall | 8-class accuracy (3,364 faces) |
| --- | --- | --- | --- |
| `Emotion` `AFFECNET7` | 64.5% | 71.0% | |
| `Emotion` `AFFECNET8` | 64.2% | 71.3% | 62.0% |
| `HSEmotion` `B2_7` | 62.6% | 66.6% | |
| `HSEmotion` `B0_8` | 59.5% | 64.0% | 57.4% |

### Face State Detection (FaceAttribNet)

[FaceAttribNet](https://github.com/yakhyo/face-attribute) returns five independent probabilities.
Apply a separate cutoff to each attribute. Several can be present at once.

| `FaceAttribNet` weights | Attributes | MiB |
| --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | Eye openness (L/R), Eyeglasses, Mask, Sunglasses | 41.3 |

## Gaze Estimation Models

### MobileGaze Family

The [gaze training project](https://github.com/yakhyo/gaze-estimation) reports mean absolute error
(MAE) in degrees for models trained on Gaze360 for 200 epochs. The table does not identify the evaluation split.
`MobileGaze.estimate` returns pitch and yaw in **radians**.

| `MobileGaze` weights | MiB | MAE (°) |
| --- | --- | --- |
| `RESNET18` | 43.0 | 12.84 |
| `RESNET34` <Badge type="tip" text="default" /> | 81.5 | 11.33 |
| `RESNET50` | 91.0 | 11.34 |
| `MOBILENET_V2` | 9.3 | 13.07 |
| `MOBILEONE_S0` | 4.7 | 12.58 |

## Head Pose Estimation Models

### HeadPose Family

The [head pose project](https://github.com/yakhyo/head-pose-estimation#evaluation-results-on-aflw2000) reports mean absolute error
(MAE) in degrees on AFLW2000 for models trained on 300W-LP. The values below are rounded to two decimal places.
UniFace returns pitch, yaw and roll in degrees.

| `HeadPose` weights | Backbone | MiB | MAE (°) |
| --- | --- | --- | --- |
| `RESNET18` <Badge type="tip" text="default" /> | ResNet18 | 42.6 | 4.85 |
| `RESNET34` | ResNet34 | 81.2 | 4.54 |
| `RESNET50` | ResNet50 | 89.7 | 4.02 |
| `MOBILENET_V2` | MobileNetV2 | 8.5 | 5.39 |
| `MOBILENET_V3_SMALL` | MobileNetV3-Small | 5.8 | 7.47 |
| `MOBILENET_V3_LARGE` | MobileNetV3-Large | 16.1 | 5.74 |

## Face Parsing Models

::: warning Non-commercial weights
The BiSeNet and SegFormer weights are trained on CelebAMask-HQ, which is for non-commercial research only.
SegFormer also starts from NVIDIA's MiT weights, which are for non-commercial use only.
See [Licenses & Attribution](license-attribution.md#face-parsing).
:::

### BiSeNet Family

The [model table](https://github.com/yakhyo/face-parsing#model-performance) reports results for the v2 BiSeNet weights.
The [LaPa evaluation](https://github.com/yakhyo/face-parsing#lapa-evaluation) averages F1 over brows,
eyes, nose, lips and mouth on 2,000 test images. Both BiSeNet and SegFormer were trained on CelebAMask-HQ.
See the [training data and encoder terms](license-attribution.md#face-parsing).

| `BiSeNet` weights | Params | MiB | Classes | LaPa F1 |
| --- | --- | --- | --- | --- |
| `RESNET18` <Badge type="tip" text="default" /> | 13.3M | 50.9 | 19 | 74.7 |
| `RESNET34` | 23.4M | 89.5 | 19 | 75.0 |

See the [19 class IDs](modules/parsing.md#19-facial-component-classes) for the label mapping.

### SegFormer Family

SegFormer uses the same 19 classes as BiSeNet. Scores use the same
[LaPa evaluation](https://github.com/yakhyo/face-parsing#lapa-evaluation).

| `SegFormer` weights | Params | MiB | Classes | LaPa F1 |
| --- | --- | --- | --- | --- |
| `B0` <Badge type="tip" text="default" /> | 3.7M | 15.0 | 19 | 75.9 |
| `B1` | 13.7M | 53.0 | 19 | 77.1 |
| `B2` | 27.4M | 105.9 | 19 | 77.8 |

### XSeg

`XSeg` takes the image and five alignment landmarks. See the
[parsing guide](modules/parsing.md) for mask examples.

| `XSeg` weights | MiB | Output |
| --- | --- | --- |
| `DEFAULT` <Badge type="tip" text="default" /> | 67.1 | Mask [0, 1] |

## Portrait Matting Models

### MODNet

[MODNet](https://github.com/yakhyo/modnet) takes a full image and returns an alpha matte at image
resolution. It needs neither a face detector nor a trimap.

| `MODNet` weights | MiB |
| --- | --- |
| `PHOTOGRAPHIC` <Badge type="tip" text="default" /> | 24.8 |
| `WEBCAM` | 24.8 |

### PP-Matting

The [PP-Matting export project](https://github.com/yakhyo/ppmatting#models) reports the sum of absolute
differences (SAD) on PPM-AIM-195. Lower values indicate less error. Both models take a full image.

| `PPMatting` weights | Variant | Params | MiB | SAD |
| --- | --- | --- | --- | --- |
| `V2` <Badge type="tip" text="default" /> | PP-MattingV2, STDC1 | 8.95M | 34.2 | 40.59 |
| `V1` | PP-Matting, HRNet-W18 | 24.5M | 93.8 | 31.56 |

### RobustVideoMatting

[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) uses previous frames to reduce flicker
around fine edges. See [video matting](modules/matting.md#robustvideomatting) for usage.
The ONNX models are exported from the official checkpoints in [yakhyo/robust-video-matting](https://github.com/yakhyo/robust-video-matting).

| `RobustVideoMatting` weights | Backbone | MiB |
| --- | --- | --- |
| `MOBILENETV3` <Badge type="tip" text="default" /> | MobileNetV3 | 14.3 |
| `RESNET50` | ResNet-50 | 102.6 |

---

## Anti-Spoofing Models

### MiniFASNet Family

`MiniFASNet` uses the bounding box to crop the image. The scales below are the defaults before
clipping to image bounds. See [how the binary decision works](concepts/thresholds-calibration.md#anti-spoofing-thresholds).

| `MiniFASNet` weights | MiB | Scale |
| --- | --- | --- |
| `V1SE` | 1.7 | 4.0 |
| `V2` <Badge type="tip" text="default" /> | 1.7 | 2.7 |

## Face Image Quality Models

### eDifFIQA Family

[These models](https://github.com/yakhyo/face-image-quality-assessment#models) score an aligned 112×112 crop.
Higher scores indicate higher predicted quality. The score is not a probability.

| `EDifFIQA` weights | Backbone | Params | MiB |
| --- | --- | --- | --- |
| `T` <Badge type="tip" text="default" /> | MobileFaceNet | 1.7M | 6.6 |
| `S` | IResNet-18 | 24.6M | 93.7 |
| `M` | IResNet-50 | 44.1M | 168.3 |
| `L` | IResNet-100 | 65.7M | 250.6 |

## Model Management

Models are automatically downloaded and cached on first use.

- **Sources**: GitHub Releases, falling back automatically to a [Hugging Face mirror](https://huggingface.co/yakhyo/uniface-weights) when GitHub is unreachable
- **Cache location**: `~/.uniface/models/` (configurable via `set_cache_dir()` or `UNIFACE_CACHE_DIR` env var)
- **Inspect cache path**: `get_cache_dir()` returns the configured path
- **Verification**: Models are verified with SHA-256 checksums, whichever source served them
- **Concurrent download**: `download_models([...])` fetches multiple models in parallel
- **Manual download**: Use `python tools/download_model.py` to pre-download models

See [Model Cache & Offline Use](concepts/model-cache-offline.md) for full details.

---

## References

### Model Training & Architectures

- **RetinaFace Training**: [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch) - PyTorch implementation and training code
- **YOLOv5-Face Original**: [deepcam-cn/yolov5-face](https://github.com/deepcam-cn/yolov5-face) - Original PyTorch implementation
- **YOLOv5-Face ONNX**: [yakhyo/yolov5-face-onnx-inference](https://github.com/yakhyo/yolov5-face-onnx-inference) - ONNX inference implementation
- **YOLOv8-Face Original**: [derronqi/yolov8-face](https://github.com/derronqi/yolov8-face) - Original PyTorch implementation
- **YOLOv8-Face ONNX**: [yakhyo/yolov8-face-onnx-inference](https://github.com/yakhyo/yolov8-face-onnx-inference) - ONNX inference implementation
- **AdaFace Original**: [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) - Original PyTorch implementation
- **AdaFace ONNX**: [yakhyo/adaface-onnx](https://github.com/yakhyo/adaface-onnx) - ONNX export and inference
- **AuraFace**: [yakhyo/auraface-onnx](https://github.com/yakhyo/auraface-onnx) - AuraFace ported weights and inference (from [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1))
- **HyperFace**: [yakhyo/hyperface-onnx](https://github.com/yakhyo/hyperface-onnx) - HyperFace ported weights and inference (from [Idiap/HyperFace-50k-StyleGAN](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN))
- **Face Recognition Training**: [yakhyo/face-recognition](https://github.com/yakhyo/face-recognition) - ArcFace, MobileFace, SphereFace training code
- **Gaze Estimation Training**: [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) - MobileGaze training code and pretrained weights
- **Head Pose Estimation**: [yakhyo/head-pose-estimation](https://github.com/yakhyo/head-pose-estimation) - 6D rotation head pose estimation training and ONNX models
- **Face Parsing Training**: [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing) - BiSeNet and SegFormer training code and pretrained weights
- **Face Segmentation**: [yakhyo/face-segmentation](https://github.com/yakhyo/face-segmentation) - XSeg ONNX Inference
- **Portrait Matting**: [yakhyo/modnet](https://github.com/yakhyo/modnet) - MODNet ported weights and inference (from [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet))
- **PP-Matting**: [yakhyo/ppmatting](https://github.com/yakhyo/ppmatting) - PP-Matting ported weights and inference (from [PaddleSeg Matting](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.10/Matting))
- **Face Anti-Spoofing**: [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing) - MiniFASNet ONNX inference (weights from [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing))
- **Face Image Quality Assessment**: [yakhyo/face-image-quality-assessment](https://github.com/yakhyo/face-image-quality-assessment) - eDifFIQA PyTorch inference, ONNX export and inference
- **FairFace**: [yakhyo/fairface-onnx](https://github.com/yakhyo/fairface-onnx) - FairFace ONNX inference for race, gender, age prediction
- **FaceAttribNet**: [yakhyo/face-attribute](https://github.com/yakhyo/face-attribute) - FaceAttribNet ONNX export and inference (weights from [qualcomm/ai-hub-models](https://github.com/qualcomm/ai-hub-models/tree/main/src/qai_hub_models/models/face_attrib_net))
- **PIPNet**: [yakhyo/pipnet-onnx](https://github.com/yakhyo/pipnet-onnx) - PIPNet ONNX export and inference (from [jhb86253817/PIPNet](https://github.com/jhb86253817/PIPNet))
- **InsightFace**: [deepinsight/insightface](https://github.com/deepinsight/insightface) - Original weights for ArcFace, AgeGender and Landmark106

### Papers

- **RetinaFace**: [Single-stage Dense Face Localisation in the Wild](https://arxiv.org/abs/1905.00641)
- **SCRFD**: [Sample and Computation Redistribution for Efficient Face Detection](https://arxiv.org/abs/2105.04714)
- **YOLOv5-Face**: [YOLO5Face: Why Reinventing a Face Detector](https://arxiv.org/abs/2105.12931)
- **BlazeFace**: [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047)
- **AdaFace**: [AdaFace: Quality Adaptive Margin for Face Recognition](https://arxiv.org/abs/2204.00964)
- **ArcFace**: [Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698)
- **SphereFace**: [Deep Hypersphere Embedding for Face Recognition](https://arxiv.org/abs/1704.08063)
- **EdgeFace**: [EdgeFace: Efficient Face Recognition Model for Edge Devices](https://arxiv.org/abs/2307.01838)
- **HyperFace**: [HyperFace: Generating Synthetic Face Recognition Datasets by Exploring Face Embedding Hypersphere](https://www.idiap.ch/paper/hyperface/) (ICLR 2025)
- **MODNet**: [Real-Time Trimap-Free Portrait Matting via Objective Decomposition](https://arxiv.org/abs/2011.11961)
- **PP-Matting**: [PP-Matting: High-Accuracy Natural Image Matting](https://arxiv.org/abs/2204.09433)
- **RobustVideoMatting**: [Robust High-Resolution Video Matting with Temporal Guidance](https://arxiv.org/abs/2108.11515)
- **BiSeNet**: [Bilateral Segmentation Network for Real-time Semantic Segmentation](https://arxiv.org/abs/1808.00897)
- **SegFormer**: [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)
- **PIPNet**: [Pixel-in-Pixel Net: Towards Efficient Facial Landmark Detection in the Wild](https://arxiv.org/abs/2003.03771)
- **Face Mesh**: [Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs](https://arxiv.org/abs/1907.06724)
