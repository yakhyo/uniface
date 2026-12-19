# Model Zoo

Complete guide to all available models and their performance characteristics.

---

## Face Detection Models

### RetinaFace Family

RetinaFace models are trained on the [WIDER FACE](datasets.md#wider-face) dataset.

| Model Name     | Params | Size  | Easy   | Medium | Hard   |
| -------------- | ------ | ----- | ------ | ------ | ------ |
| `MNET_025`   | 0.4M   | 1.7MB | 88.48% | 87.02% | 80.61% |
| `MNET_050`   | 1.7M   | 6.3MB | 89.42% | 87.97% | 82.40% |
| `MNET_V1`    | 4.2M   | 16MB  | 90.59% | 89.14% | 84.13% |
| `MNET_V2` <Badge type="tip" text="default" /> | 3.1M   | 12MB  | 91.70% | 91.03% | 86.60% |
| `RESNET18`   | 12.0M  | 46MB  | 92.50% | 91.02% | 86.63% |
| `RESNET34`   | 22.1M  | 84MB  | 94.16% | 93.12% | 88.90% |
| `RESNET50`   | 27.4M  | 104MB | 94.72%* | 93.67%* | 88.82%* |

*\* `RESNET50` weights come from [HivisionIDPhotos](https://huggingface.co/TheEeeeLin/HivisionIDPhotos_matting/blob/main/retinaface-resnet50.onnx);
its scores are measured with [widerface_evaluation](https://github.com/yakhyo/widerface_evaluation) rather than quoted
from the paper. It trails `RESNET34` on Hard despite being ~1.2x the size.*

::: info Accuracy & Benchmarks
**Accuracy**: WIDER FACE validation set (Easy/Medium/Hard subsets), multi-scale testing - from [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)

**Speed**: Benchmark on your own hardware using `python tools/detect.py --source <image>`
:::

---

### SCRFD Family

SCRFD (Sample and Computation Redistribution for Efficient Face Detection) models trained on [WIDER FACE](datasets.md#wider-face) dataset.

| Model Name       | Params | Size  | Easy   | Medium | Hard   |
| ---------------- | ------ | ----- | ------ | ------ | ------ |
| `SCRFD_500M_KPS`   | 0.6M   | 2.5MB | 90.51% | 88.26% | 69.01% |
| `SCRFD_2_5G_KPS`   | 0.8M   | 3.3MB | 93.75% | 92.14% | 78.12% |
| `SCRFD_10G_KPS` <Badge type="tip" text="default" /> | 4.2M   | 17MB  | 95.28% | 94.19% | 83.24% |

::: info Accuracy & Benchmarks
**Accuracy**: WIDER FACE validation set, single scale at 640 - from [yakhyo/scrfd-pytorch](https://github.com/yakhyo/scrfd-pytorch)

**Speed**: Benchmark on your own hardware using `python tools/detect.py --source <image>`
:::

---

### CenterFace

CenterFace is an anchor-free detector (MobileNetV2 + FPN) that treats faces as center points, with joint 5-point landmark prediction. Trained on [WIDER FACE](datasets.md#wider-face) dataset.

| Model Name | Size  | Easy   | Medium | Hard   |
| ---------- | ----- | ------ | ------ | ------ |
| `DEFAULT` <Badge type="tip" text="default" /> | 7.0MB | 92.2%* | 91.1%* | 78.2%* |

*\* Single inference on the original image (SIO). With multi-scale and flip testing the
[original repo](https://github.com/Star-Clouds/CenterFace) reports 93.5% / 92.4% / 87.5%.*

::: info Accuracy & Benchmarks
**Accuracy**: WIDER FACE validation set - from the [CenterFace repo](https://github.com/Star-Clouds/CenterFace)

**Speed**: Benchmark on your own hardware using `python tools/detect.py --source <image> --method centerface`
:::

::: info Input Size
The ONNX model has dynamic spatial dimensions. `input_size` is an upper bound
(default 640×640), not a fixed shape: larger images are scaled down to fit and smaller
ones are left alone, preserving aspect ratio. Each side is then rounded up to a
multiple of 32. Pass `input_size=None` to always run at native resolution, like upstream.
:::

---

### BlazeFace

Google MediaPipe's short-range SSD detector, the one that runs ahead of Face Mesh in
MediaPipe's own pipeline. Pairing it with [Face Mesh](#face-mesh-468-or-478-points) reproduces that output.

| Model Name | Input | Keypoints | Size |
| ---------- | ----- | --------- | ---- |
| `DEFAULT` <Badge type="tip" text="default" /> | 128×128 | 6 | 0.5MB |

::: warning Not for recognition pipelines
BlazeFace emits 6 MediaPipe keypoints (right eye, left eye, nose tip, mouth **center**,
right/left ear tragion), not the 5-point alignment template. With no mouth corners they
cannot drive face alignment, so `supports_alignment` is `False` and `FaceAnalyzer`
disables recognition for it.
:::

::: info Short range
Tuned for faces within roughly 2m. Not benchmarked on WIDER FACE, and less accurate
than SCRFD or YOLOv8 on small or distant faces. Choose it for its 0.5MB footprint or
for MediaPipe parity.
:::

::: info Reference
**Paper**: [BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs](https://arxiv.org/abs/1907.05047)

**Source**: [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx) — ONNX export of Google [MediaPipe](https://github.com/google-ai-edge/mediapipe)
:::

---

### YOLOv5-Face Family

YOLOv5-Face models provide detection with 5-point facial landmarks, trained on [WIDER FACE](datasets.md#wider-face) dataset.

| Model Name     | Size | Easy   | Medium | Hard   |
| -------------- | ---- | ------ | ------ | ------ |
| `YOLOV5N`    | 11MB | 93.61% | 91.52% | 80.53% |
| `YOLOV5S` <Badge type="tip" text="default" /> | 28MB | 94.33% | 92.61% | 83.15% |
| `YOLOV5M`    | 82MB | 95.30% | 93.76% | 85.28% |

::: info Accuracy & Benchmarks
**Accuracy**: WIDER FACE validation set - from [YOLOv5-Face paper](https://arxiv.org/abs/2105.12931)

**Speed**: Benchmark on your own hardware using `python tools/detect.py --source <image>`
:::

::: info Fixed Input Size
All YOLOv5-Face models use a fixed input size of 640×640.
:::

---

### YOLOv8-Face Family

YOLOv8-Face models use anchor-free design with DFL (Distribution Focal Loss) for bbox regression. Provides detection with 5-point facial landmarks.

| Model Name       | Size   | Easy   | Medium | Hard   |
| ---------------- | ------ | ------ | ------ | ------ |
| `YOLOV8_LITE_S`| 7.4MB  | 93.4%  | 91.2%  | 78.6%  |
| `YOLOV8N` <Badge type="tip" text="default" /> | 12MB   | 94.6%  | 92.3%  | 79.6%  |

::: info Accuracy & Benchmarks
**Accuracy**: WIDER FACE validation set (Easy/Medium/Hard subsets)

**Speed**: Benchmark on your own hardware using `python tools/detect.py --source <image> --method yolov8face`
:::

::: info Fixed Input Size
All YOLOv8-Face models use a fixed input size of 640×640.
:::

---

## Face Recognition Models

### AdaFace

Face recognition using adaptive margin based on image quality.

| Model Name  | Backbone | Dataset     | Size   | IJB-B TAR | IJB-C TAR |
| ----------- | -------- | ----------- | ------ | --------- | --------- |
| `IR_18` <Badge type="tip" text="default" /> | IR-18    | WebFace4M   | 92 MB  | 93.03%    | 94.99%    |
| `IR_50`   | IR-50    | WebFace4M   | 166 MB | 95.44%    | 96.98%    |
| `IR_101`  | IR-101   | WebFace12M  | 249 MB | 96.41%    | 97.66%    |

::: info Training Data & Accuracy
**Dataset**: [WebFace4M / WebFace12M](datasets.md#webface4m-webface12m) (4M / 12M images)

**Accuracy**: IJB-B and IJB-C benchmarks, TAR@FAR=0.01%
:::

::: tip Key Innovation
AdaFace introduces adaptive margin that adjusts based on image quality, providing better performance on low-quality images compared to fixed-margin approaches.
:::


---

### ArcFace

Face recognition using additive angular margin loss.

| Model Name  | Backbone  | Params | Size  | LFW    | CFP-FP | AgeDB-30 | IJB-C |
| ----------- | --------- | ------ | ----- | ------ | ------ | -------- | ----- |
| `MNET` <Badge type="tip" text="default" /> | MobileNet | 3.4M   | 13MB  | 99.70% | 98.00% | 96.58%   | 95.02% |
| `RESNET`  | ResNet50  | 43.6M  | 166MB | 99.83% | 99.33% | 98.23%   | 97.25% |

::: info Training Data
**Dataset**: Trained on [WebFace600K](datasets.md#webface600k) (about 600K identities)

**Accuracy**: IJB-C accuracy reported as TAR@FAR=1e-4
:::

---

### MobileFace

Lightweight face recognition models with MobileNet backbones.

| Model Name        | Backbone         | Params | Size | LFW    | CALFW  | CPLFW  | AgeDB-30 |
| ----------------- | ---------------- | ------ | ---- | ------ | ------ | ------ | -------- |
| `MNET_025`      | MobileNetV1 0.25 | 0.36M  | 1.4MB | 98.76% | 92.02% | 82.37% | 90.02%   |
| `MNET_V2` <Badge type="tip" text="default" />    | MobileNetV2      | 2.29M  | 8.7MB | 99.55% | 94.87% | 86.89% | 95.16%   |
| `MNET_V3_SMALL` | MobileNetV3-S    | 1.25M  | 4.8MB | 99.30% | 93.77% | 85.29% | 92.79%   |
| `MNET_V3_LARGE` | MobileNetV3-L    | 3.52M  | 13MB | 99.53% | 94.56% | 86.79% | 95.13%   |

::: info Training Data
**Dataset**: Trained on [MS1MV2](datasets.md#ms1mv2) (5.8M images, 85K identities)

**Accuracy**: Evaluated on LFW, CALFW, CPLFW, and AgeDB-30 benchmarks
:::

---

### SphereFace

Face recognition using angular softmax loss.

| Model Name   | Backbone | Params | Size | LFW    | CALFW  | CPLFW  | AgeDB-30 |
| ------------ | -------- | ------ | ---- | ------ | ------ | ------ | -------- |
| `SPHERE20` | Sphere20 | 24.5M  | 93MB | 99.67% | 95.61% | 88.75% | 96.58%   |
| `SPHERE36` | Sphere36 | 34.6M  | 132MB | 99.72% | 95.64% | 89.92% | 96.83%   |

::: info Training Data
**Dataset**: Trained on [MS1MV2](datasets.md#ms1mv2) (5.8M images, 85K identities)

**Accuracy**: Evaluated on LFW, CALFW, CPLFW, and AgeDB-30 benchmarks
:::

::: info Architecture
SphereFace uses angular softmax loss, an earlier approach before ArcFace. These models provide good accuracy with moderate resource requirements.
:::

---

### EdgeFace

Efficient face recognition designed for edge devices, using EdgeNeXt backbone with optional LoRA compression.

| Model Name      | Params | MFLOPs | Size  | LFW    | CALFW  | CPLFW  | CFP-FP | AgeDB-30 |
| --------------- | ------ | ------ | ----- | ------ | ------ | ------ | ------ | -------- |
| `XXS` <Badge type="tip" text="default" /> | 1.24M  | 94     | ~5 MB | 99.57% | 94.83% | 90.27% | 93.63% | 94.92%   |
| `XS_GAMMA_06`   | 1.77M  | 154    | ~7 MB | 99.73% | 95.28% | 91.58% | 94.71% | 96.08%   |
| `S_GAMMA_05`    | 3.65M  | 306    | ~14 MB | 99.78% | 95.55% | 92.48% | 95.74% | 97.03%  |
| `BASE`          | 18.2M  | 1399   | ~70 MB | 99.83% | 96.07% | 93.75% | 97.01% | 97.60%  |

::: info Training Data & Reference
**Paper**: [EdgeFace: Efficient Face Recognition Model for Edge Devices](https://arxiv.org/abs/2307.01838v2) (IEEE T-BIOM 2024)

**Source**: [github.com/otroshi/edgeface](https://github.com/otroshi/edgeface) | [github.com/yakhyo/edgeface-onnx](https://github.com/yakhyo/edgeface-onnx)
:::

---

### AuraFace

A ResNet100 face encoder released by fal under Apache-2.0.

| Model Name | Backbone  | Params | Size   | LFW    | CALFW  | CPLFW  | CFP-FP | AgeDB-30 |
| ---------- | --------- | ------ | ------ | ------ | ------ | ------ | ------ | -------- |
| `R100` <Badge type="tip" text="default" /> | ResNet100 | 65.1M  | 249 MB | 99.65% | 94.70% | 90.93% | 95.19% | 96.10%   |

::: info Training Data & Reference
**Dataset**: A commercial dataset. fal does not name its sources.

**Source**: [huggingface.co/fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | [github.com/yakhyo/auraface-onnx](https://github.com/yakhyo/auraface-onnx)
:::

---

### HyperFace

An IR-50 face encoder from Idiap, trained only on synthetic identities and released under MIT.

| Model Name | Backbone | Params | Size   | LFW    | CALFW  | CPLFW  | CFP-FP | AgeDB-30 |
| ---------- | -------- | ------ | ------ | ------ | ------ | ------ | ------ | -------- |
| `IR_50` <Badge type="tip" text="default" /> | IR-50 | 43.6M  | 166 MB | 98.27% | 91.48% | 85.60% | 92.24% | 90.40%   |

::: info Training Data & Reference
**Dataset**: HyperFace 50k, 3.2M generated images of 50K synthetic identities

**Paper**: [HyperFace: Generating Synthetic Face Recognition Datasets by Exploring Face Embedding Hypersphere](https://www.idiap.ch/paper/hyperface/) (ICLR 2025)

**Source**: [huggingface.co/Idiap/HyperFace-50k-StyleGAN](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) | [github.com/yakhyo/hyperface-onnx](https://github.com/yakhyo/hyperface-onnx)
:::

---

## Facial Landmark Models

### 106-Point Landmark Detection

Facial landmark localization model.

| Model Name | Points | Params | Size |
| ---------- | ------ | ------ | ---- |
| `DEFAULT` (2d_106) | 106 | 1.3M | 4.8MB |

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

---

### PIPNet (98 / 68 points)

PIPNet (Pixel-in-Pixel Net) facial landmark detector. ResNet-18 backbone, 256×256 input.

| Model Name | Points | Backbone | Dataset | Size |
| ---------- | ------ | -------- | ------- | ---- |
| `WFLW_98` <Badge type="tip" text="default" /> | 98 | ResNet-18 | WFLW (supervised) | 47 MB |
| `DW300_CELEBA_68` | 68 | ResNet-18 | 300W+CelebA (GSSL) | 46 MB |

::: info Reference
**Paper**: [PIPNet: Towards Efficient Facial Landmark Detection in the Wild](https://arxiv.org/abs/2003.03771) (IJCV 2021)

**Source**: [yakhyo/pipnet-onnx](https://github.com/yakhyo/pipnet-onnx) — ONNX export from [jhb86253817/PIPNet](https://github.com/jhb86253817/PIPNet)
:::

::: info Auto-selected meanface
Both variants share the same architecture; the number of landmarks (and the matching
meanface table) is inferred from the ONNX output channel count.
:::

---

### Face Mesh (468 or 478 points)

Google MediaPipe's dense mesh. The only UniFace landmarker that returns 3D points and a
face-presence score, and the only model that batches every face of an image into one
inference call.

| Model Name | Points | Input | Size |
| ---------- | ------ | ----- | ---- |
| `V1_468` <Badge type="tip" text="default" /> | 468 (3D) | 192×192 | 2.4MB |
| `V2_478` | 478 (3D, with irises) | 256×256 | 4.6MB |

::: info Reference
**Paper**: [Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs](https://arxiv.org/abs/1907.06724)

**Source**: [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx) — architectures recovered from Google [MediaPipe](https://github.com/google-ai-edge/mediapipe). `V1_468`'s weights came via [PINTO0309's conversion](https://github.com/PINTO0309/facemesh_onnx_tensorrt); `V2_478`'s were read directly from the `.tflite` in Google's `face_landmarker.task` bundle
:::

::: info Works with any detector
Face Mesh needs a bounding box plus the first two landmarks (the eyes) to align its
crop. Rows 0/1 are the viewer-left and viewer-right eye in both the 5-point template
and BlazeFace's 6-point layout, so every UniFace detector can seed it.
:::

::: info Relative depth
The `z` coordinate is relative depth on the same pixel scale as `x`/`y` (smaller is
closer). It has no absolute origin and is not comparable between faces or images.
:::

---

## Attribute Analysis Models

### Age & Gender Detection

| Model Name  | Attributes  | Params | Size |
| ----------- | ----------- | ------ | ---- |
| `DEFAULT`   | Age, Gender | 0.3M   | 1.3MB |

::: info Training Data
**Dataset**: Trained on [CelebA](datasets.md#celeba)
:::

::: warning Accuracy Note
Accuracy varies by demographic and image quality. Test on your specific use case.
:::

---

### FairFace Attributes

| Model Name  | Attributes            | Params | Size  |
| ----------- | --------------------- | ------ | ----- |
| `DEFAULT`   | Race, Gender, Age Group | 21.3M  | 81MB  |

::: info Training Data
**Dataset**: Trained on [FairFace](datasets.md#fairface) dataset with balanced demographics
:::

::: tip Equitable Predictions
FairFace provides more equitable predictions across different racial and gender groups.
:::

**Race Categories (7):** White, Black, Latino Hispanic, East Asian, Southeast Asian, Indian, Middle Eastern

**Age Groups (9):** 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, 70+

---

### Emotion Detection

| Model Name    | Classes | Params | Size |
| ------------- | ------- | ------ | ---- |
| `AFFECNET7` | 7       | 4.2M   | 18MB |
| `AFFECNET8` | 8       | 4.2M   | 18MB |

**Classes (7)**: Neutral, Happy, Sad, Surprise, Fear, Disgust, Angry

**Classes (8)**: Above + Contempt

::: info Training Data
**Dataset**: Trained on [AffectNet](datasets.md#affectnet)
:::

::: info Accuracy Note
Emotion detection accuracy depends heavily on facial expression clarity and cultural context.
:::

---

### Face State Detection (FaceAttribNet)

| Model Name      | Attributes                                              | Params | Size |
| --------------- | ------------------------------------------------------- | ------ | ---- |
| `DEFAULT`       | Eye openness (L/R), Eyeglasses, Mask, Sunglasses        | 10.8M  | 41MB |

Qualcomm's [Facial-Attribute-Detection](https://github.com/qualcomm/ai-hub-models/tree/main/src/qai_hub_models/models/face_attrib_net) model. Outputs five independent binary probabilities from a 128x128 face crop.

::: info Training Data
**Dataset**: Trained by Qualcomm on a proprietary face dataset
:::

::: warning Multi-label Output
The five probabilities come from independent binary heads: they do not sum to 1
and several can be high at once. Threshold each attribute separately; never `argmax`.
:::

---

## Gaze Estimation Models

### MobileGaze Family

Gaze direction prediction models trained on [Gaze360](datasets.md#gaze360) dataset. Returns pitch (vertical) and yaw (horizontal) angles in radians.

| Model Name     | Params | Size    | MAE*  |
| -------------- | ------ | ------- | ----- |
| `RESNET18`   | 11.3M  | 43 MB   | 12.84 |
| `RESNET34` <Badge type="tip" text="default" /> | 21.4M  | 81.6 MB | 11.33 |
| `RESNET50`   | 23.9M  | 91.3 MB | 11.34 |
| `MOBILENET_V2` | 2.4M   | 9.3 MB  | 13.07 |
| `MOBILEONE_S0` | 1.2M   | 4.8 MB  | 12.58 |

*MAE (Mean Absolute Error) in degrees on Gaze360 test set - lower is better

::: info Training Data
**Dataset**: Trained on [Gaze360](datasets.md#gaze360) (indoor/outdoor scenes with diverse head poses)

**Training**: 200 epochs with classification-based approach (binned angles)
:::

::: info Input Requirements
Requires face crop as input. Use face detection first to obtain bounding boxes.
:::

---

## Head Pose Estimation Models

### HeadPose Family

Head pose estimation models using 6D rotation representation. Trained on [300W-LP](datasets.md#300w-lp) dataset, evaluated on AFLW2000. Returns pitch, yaw, and roll angles in degrees.

| Model Name     | Backbone | Size    | MAE*  |
| -------------- | -------- | ------- | ----- |
| `RESNET18` <Badge type="tip" text="default" /> | ResNet18 | 43 MB   | 4.85° |
| `RESNET34`   | ResNet34 | 81 MB   | 4.54° |
| `RESNET50`   | ResNet50 | 90 MB   | 4.02° |
| `MOBILENET_V2` | MobileNetV2 | 8.5 MB  | 5.39° |
| `MOBILENET_V3_SMALL` | MobileNetV3-Small | 5.8 MB  | 7.47° |
| `MOBILENET_V3_LARGE` | MobileNetV3-Large | 16 MB   | 5.74° |

*MAE (Mean Absolute Error) in degrees on AFLW2000 test set — lower is better

::: info Training Data
**Dataset**: Trained on [300W-LP](datasets.md#300w-lp) (synthesized large-pose faces from 300W)

**Method**: 6D rotation representation (rotation matrix → Euler angles)
:::

::: info Input Requirements
Requires face crop as input. Use face detection first to obtain bounding boxes.
:::

---

## Face Parsing Models

::: warning Non-commercial weights
The BiSeNet and SegFormer weights are trained on CelebAMask-HQ and are for non-commercial use only. See [Licenses & Attribution](license-attribution.md#face-parsing).
:::

### BiSeNet Family

BiSeNet (Bilateral Segmentation Network) models for semantic face parsing. Segments face images into 19 facial component classes.

| Model Name     | Params | Size    | Classes |
| -------------- | ------ | ------- | ------- |
| `RESNET18` <Badge type="tip" text="default" /> | 13.3M  | 50.9 MB | 19      |
| `RESNET34`   | 24.1M  | 89.5 MB | 19      |

::: info Training Data
**Dataset**: Trained on [CelebAMask-HQ](datasets.md#celebamask-hq)

**Architecture**: BiSeNet with ResNet backbone

**Input Size**: 512×512 (automatically resized)
:::

**19 Facial Component Classes:**

| # | Class | # | Class | # | Class |
|---|-------|---|-------|---|-------|
| 0 | Background | 7 | Left Ear | 14 | Neck |
| 1 | Skin | 8 | Right Ear | 15 | Neck Lace |
| 2 | Left Eyebrow | 9 | Ear Ring | 16 | Cloth |
| 3 | Right Eyebrow | 10 | Nose | 17 | Hair |
| 4 | Left Eye | 11 | Mouth | 18 | Hat |
| 5 | Right Eye | 12 | Upper Lip | | |
| 6 | Eye Glasses | 13 | Lower Lip | | |

**Applications:**

- Face makeup and beauty applications
- Virtual try-on systems
- Face editing and manipulation
- Facial feature extraction
- Portrait segmentation

::: info Input Requirements
Input should be a cropped face image. For full pipeline, use face detection first to obtain face crops.
:::

---

### SegFormer Family

SegFormer models for semantic face parsing. They take the same face crop as BiSeNet and output the same 19 classes (see the [class table](#bisenet-family) above).

| Model Name | Params | Size     | Classes |
| ---------- | ------ | -------- | ------- |
| `B0` <Badge type="tip" text="default" /> | 3.7M   | 15.0 MB  | 19      |
| `B1`       | 13.7M  | 53.0 MB  | 19      |
| `B2`       | 27.4M  | 105.9 MB | 19      |

::: info Training Data
**Dataset**: Trained on [CelebAMask-HQ](datasets.md#celebamask-hq)

**Architecture**: SegFormer with a Mix Transformer (MiT) encoder pretrained on ImageNet

**Input Size**: 512×512 (automatically resized)
:::

---

### XSeg

XSeg from DeepFaceLab outputs masks for face regions. Requires 5-point landmarks for face alignment.

| Model Name | Size   | Output |
|------------|--------|--------|
| `DEFAULT`  | 67 MB  | Mask [0, 1] |

::: info Model Details
**Origin**: DeepFaceLab

**Input**: NHWC format, normalized to [0, 1]

**Alignment**: Requires 5-point landmarks (not bbox crops)
:::

**Applications:**

- Face region extraction
- Face swapping pipelines
- Occlusion handling

::: info Input Requirements
Requires 5-point facial landmarks. Use a face detector like RetinaFace to obtain landmarks first.
:::

---

## Portrait Matting Models

### MODNet

MODNet (Real-Time Trimap-Free Portrait Matting) produces soft alpha mattes from full images without requiring a trimap. Uses MobileNetV2 backbone with low-resolution, high-resolution, and fusion branches.

| Model Name | Variant | Size | Use Case |
| ---------- | ------- | ---- | -------- |
| `PHOTOGRAPHIC` <Badge type="tip" text="default" /> | High-quality | 25 MB | Portrait photos |
| `WEBCAM` | Real-time | 25 MB | Webcam feeds |

::: info Model Details
**Paper**: [MODNet: Real-Time Trimap-Free Portrait Matting via Objective Decomposition](https://arxiv.org/abs/2011.11961) (AAAI 2022)

**Source**: [yakhyo/modnet](https://github.com/yakhyo/modnet) — ported weights and clean inference codebase

**Output**: Alpha matte `(H, W)` in `[0, 1]`
:::

**Applications:**

- Background removal / replacement
- Green screen compositing
- Video conferencing virtual backgrounds
- Portrait editing

::: info Input Requirements
Operates on full images (not face crops). No trimap or face detection required.
:::

---

### PP-Matting

PP-Matting produces soft alpha mattes from full images without a trimap. The weights are PaddleSeg's human matting
models converted to ONNX. Two variants are available: PP-MattingV2 with an STDC1 backbone and PP-Matting with an
HRNet-W18 backbone.

| Model Name | Variant | Size | Use Case |
| ---------- | ------- | ---- | -------- |
| `V2` <Badge type="tip" text="default" /> | PP-MattingV2, STDC1 | 34.2 MB | Faster, default |
| `V1` | PP-Matting, HRNet-W18 | 93.8 MB | More accurate, slower |

::: info Model Details
**Paper**: [PP-Matting: High-Accuracy Natural Image Matting](https://arxiv.org/abs/2204.09433) (arXiv 2022)

**Source**: [yakhyo/ppmatting](https://github.com/yakhyo/ppmatting), ported weights and clean inference codebase from [PaddleSeg Matting](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.10/Matting)

**Output**: Alpha matte `(H, W)` in `[0, 1]`
:::

::: info Accuracy
PaddleSeg reports 8.95M parameters and a SAD of 40.59 for PP-MattingV2, and 24.5M parameters and a SAD of 31.56
for PP-Matting, both on PPM-AIM-195 (lower SAD is better). The shipped ONNX files score 40.59 and 31.55 on the
same set.
:::

::: info Input Requirements
Operates on full images (not face crops). No trimap or face detection required. The short side is capped at
512 px and both sides are floored to a multiple of 32. The matte is resized back to the input size.
:::

---

### RobustVideoMatting

RobustVideoMatting (RVM) produces alpha mattes from full images and videos using a recurrent ConvGRU architecture that preserves temporal continuity across consecutive frames.

| Model Name | Backbone | Size | Use Case |
| ---------- | -------- | ---- | -------- |
| `MOBILENETV3` <Badge type="tip" text="default" /> | MobileNetV3-Large | 15 MB | Real-time video and webcam streams |
| `RESNET50` | ResNet50 | 107 MB | Higher-capacity offline video matting |

::: info Model Details
**Paper**: [Robust High-Resolution Video Matting with Temporal Guidance](https://arxiv.org/abs/2108.11515) (WACV 2022)

**Source**: [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) official v1.0.0 FP32 ONNX weights (GPL-3.0)

**Output**: Alpha matte `(H, W)` in `[0, 1]` via `predict(image)` (stateless) or `predict_frame(frame)` / `predict_frames(frames)` (temporal)
:::

::: info Input Requirements
Operates on full RGB frames without a trimap. By default `downsample_ratio=None` scales internal feature extraction by `min(512 / max(H, W), 1.0)` while emitting the full-resolution alpha matte directly.
:::

---

## Anti-Spoofing Models

### MiniFASNet Family

Face anti-spoofing models for liveness detection. Detect if a face is real (live) or fake (photo, video replay, mask).

| Model Name | Size   | Scale |
| ---------- | ------ | ----- |
| `V1SE`   | 1.7 MB | 4.0   |
| `V2` <Badge type="tip" text="default" />  | 1.7 MB | 2.7   |

::: info Output Format
**Output**: Returns `SpoofingResult(is_real, confidence)` where is_real: True=Real, False=Fake
:::

::: info Input Requirements
Requires face bounding box from a detector.
:::

---

## Face Image Quality Models

### eDifFIQA Family

Face image quality assessment. Predicts a single scalar score from an aligned 112x112 face crop — higher = better. eDifFIQA-L ranks first on the NIST FATE-Quality Kiosk-to-Entry track.

| Model Name | Backbone | Params | Size |
| ---------- | -------- | ------ | ---- |
| `T` <Badge type="tip" text="default" /> | MobileFaceNet | 1.7M | 6.6 MB |
| `S` | IResNet-18 | 24.6M | 93.7 MB |
| `M` | IResNet-50 | 44.1M | 168.3 MB |
| `L` | IResNet-100 | 65.7M | 250.6 MB |

::: info Output Format
**Output**: Returns `QualityResult(score)` — float, roughly in `[0, 1]`. Not a calibrated probability; calibrate your threshold on a held-out set.
:::

::: info Input Requirements
Requires 5-point landmarks from a detector (e.g. SCRFD, RetinaFace) for alignment, or a pre-aligned 112x112 crop via `score_aligned()`.
:::

---

## Model Management

Models are automatically downloaded and cached on first use.

- **Sources**: GitHub Releases, falling back automatically to a [Hugging Face mirror](https://huggingface.co/yakhyo/uniface-weights) when GitHub is unreachable
- **Cache location**: `~/.uniface/models/` (configurable via `set_cache_dir()` or `UNIFACE_CACHE_DIR` env var)
- **Inspect cache path**: `get_cache_dir()` returns the resolved active path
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
- **InsightFace**: [deepinsight/insightface](https://github.com/deepinsight/insightface) - Model architectures and pretrained weights

### Papers

- **RetinaFace**: [Single-Shot Multi-Level Face Localisation in the Wild](https://arxiv.org/abs/1905.00641)
- **SCRFD**: [Sample and Computation Redistribution for Efficient Face Detection](https://arxiv.org/abs/2105.04714)
- **YOLOv5-Face**: [YOLO5Face: Why Reinventing a Face Detector](https://arxiv.org/abs/2105.12931)
- **AdaFace**: [AdaFace: Quality Adaptive Margin for Face Recognition](https://arxiv.org/abs/2204.00964)
- **ArcFace**: [Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698)
- **SphereFace**: [Deep Hypersphere Embedding for Face Recognition](https://arxiv.org/abs/1704.08063)
- **MODNet**: [Real-Time Trimap-Free Portrait Matting via Objective Decomposition](https://arxiv.org/abs/2011.11961)
- **PP-Matting**: [PP-Matting: High-Accuracy Natural Image Matting](https://arxiv.org/abs/2204.09433)
- **BiSeNet**: [Bilateral Segmentation Network for Real-time Semantic Segmentation](https://arxiv.org/abs/1808.00897)
- **SegFormer**: [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)
- **PIPNet**: [Towards Efficient Facial Landmark Detection in the Wild](https://arxiv.org/abs/2003.03771)
