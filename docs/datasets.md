# Datasets

A dataset can be used to train a model, evaluate it, or both. The table identifies the role documented
by each project. See the [Model Zoo](models.md) for scores and [licenses and attribution](license-attribution.md)
for the publishers' terms.

## Quick Reference

| Task | Models | Documented data and role |
| --- | --- | --- |
| Detection | RetinaFace, SCRFD, CenterFace, YOLOv5-Face, YOLOv8-Face | [WIDER FACE](#wider-face) training and validation |
| Recognition | MobileFace, SphereFace | [MS1MV2](#ms1mv2) training |
| Recognition | ArcFace | [WebFace600K](#webface600k) training |
| Recognition | AdaFace | [WebFace4M and WebFace12M](#webface4m-webface12m) training |
| Recognition | EdgeFace | [WebFace4M and WebFace12M](#webface4m-webface12m) training |
| Recognition | HyperFace | [HyperFace 50k](#hyperface-50k) synthetic training images |
| Landmarks | PIPNet | [WFLW](#wflw) for 98 points, [300W and CelebA](#300w-celeba) for 68 points |
| Gaze | MobileGaze | [Gaze360](#gaze360) training |
| Head pose | HeadPose | [300W-LP](#300w-lp) training and AFLW2000 evaluation |
| Parsing | BiSeNet, SegFormer | [CelebAMask-HQ](#celebamask-hq) training and LaPa evaluation |
| Attributes | AgeGender | [CelebA](#celeba) training |
| Attributes | FairFace | [FairFace](#fairface) model and label set |
| Attributes | FaceAttribNet | Proprietary Qualcomm dataset, per the [model manifest](https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/face_attrib_net/manifest.yaml) |
| Expressions | Emotion, HSEmotion | [AffectNet](#affectnet) label sets |
| Matting | PP-Matting | [PPM-AIM-195](models.md#pp-matting) evaluation |

## Training Datasets

### Face Detection

#### WIDER FACE

The [WIDER FACE paper](https://arxiv.org/abs/1511.06523) describes 32,203 images with 393,703 labeled
faces from 61 event classes, with Easy, Medium and Hard validation subsets. The RetinaFace, SCRFD,
CenterFace, YOLOv5-Face and YOLOv8-Face weights are trained on WIDER FACE. The RetinaFace `RESNET50`
file comes from a [different source](models.md#retinaface-family) that does not state its training data.
[SCRFD](https://github.com/yakhyo/scrfd-pytorch) and [RetinaFace](https://github.com/yakhyo/retinaface-pytorch)
also provide training instructions. Check the [evaluation settings](#wider-face-validation-set)
when comparing published results.

### Face Recognition

#### MS1MV2

The [MobileFace and SphereFace training project](https://github.com/yakhyo/face-recognition)
identifies MS1MV2 in its results table. It also lists
[aligned training images](https://www.kaggle.com/datasets/yakhyokhuja/ms1m-arcface-dataset).
The [ArcFace paper](https://arxiv.org/abs/1801.07698) describes MS1MV2 as 5.8M images of 85K identities.

#### WebFace600K

The [InsightFace model packs](https://github.com/deepinsight/insightface/tree/master/model_zoo)
list `MBF@WebFace600K` for `buffalo_s` and `ResNet50@WebFace600K` for `buffalo_l`.
These names refer to the recognition component of each pack.

#### WebFace4M / WebFace12M

The [AdaFace ONNX export table](https://github.com/yakhyo/adaface-onnx#models)
pairs IR-18 and IR-50 with WebFace4M and IR-101 with WebFace12M.
The [AdaFace authors](https://github.com/mk-minchul/AdaFace) also publish results for other
backbones and training sets. Use the row corresponding to your weights.
The [EdgeFace paper](https://arxiv.org/pdf/2307.01838#page=5) (section 3.4) describes training on the
WebFace4M and WebFace12M subsets of WebFace260M.

#### HyperFace 50k

[Idiap's model card](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN)
describes 3.2 million synthetic images of 50,000 identities for its StyleGAN model.

#### AuraFace

[The AuraFace model card](https://huggingface.co/fal/AuraFace-v1) describes a commercial
training dataset without naming the individual sources.

#### CASIA-WebFace

The [training repository](https://github.com/yakhyo/face-recognition) supports
[CASIA-WebFace](https://www.kaggle.com/datasets/yakhyokhuja/webface-112x112).
Its published MobileFace and SphereFace results above use MS1MV2.

#### VGGFace2

[VGGFace2](https://www.kaggle.com/datasets/yakhyokhuja/vggface2-112x112) is another dataset listed
by the [training repository](https://github.com/yakhyo/face-recognition).

### Facial Landmarks

#### WFLW

The [PIPNet exporter](https://github.com/yakhyo/pipnet-onnx) lists supervised training on WFLW for
`WFLW_98`. The [WFLW paper](https://arxiv.org/abs/1805.10483) describes 10,000 faces, 7,500 for training and 2,500
for testing, each with 98 manually annotated landmarks.

#### 300W + CelebA

The [68-point export](https://github.com/yakhyo/pipnet-onnx) uses semi-supervised training on
300W and CelebA. The [PIPNet project](https://github.com/jhb86253817/PIPNet) provides the GSSL
training procedure. Use the point indices for the selected landmark layout.

### Gaze Estimation

#### Gaze360

The [MobileGaze training project](https://github.com/yakhyo/gaze-estimation) lists Gaze360 for training
and reports errors in degrees. [UniFace gaze predictions](modules/gaze.md) are in radians.
The [Gaze360 paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Kellnhofer_Gaze360_Physically_Unconstrained_Gaze_Estimation_in_the_Wild_ICCV_2019_paper.html)
describes recordings of 238 subjects.

#### MPIIFaceGaze

The [training project](https://github.com/yakhyo/gaze-estimation) also provides setup instructions
for MPIIFaceGaze. The [Model Zoo](models.md#mobilegaze-family) lists errors for models trained on Gaze360.

### Head Pose Estimation

#### 300W-LP

The [head pose project](https://github.com/yakhyo/head-pose-estimation) trains on 300W-LP and
reports angular errors on AFLW2000. The [dataset paper](https://arxiv.org/abs/1511.07212) builds 61,225
large-pose samples from 300W, or 122,450 with flipping.

### Face Parsing

#### CelebAMask-HQ

The [dataset authors](https://github.com/switchablenorms/CelebAMask-HQ) describe 30,000 face images
with segmentation masks in 19 classes. The [parsing project](https://github.com/yakhyo/face-parsing)
trains BiSeNet and SegFormer on CelebAMask-HQ and evaluates them separately on
[LaPa](https://github.com/yakhyo/face-parsing#lapa-evaluation).

### Attribute Analysis

#### CelebA

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) contains 202,599 face images of 10,177
identities with 40 attribute labels.
[Section 4.1 of the InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md#41-genderage)
lists CelebA as the training set for the gender and age model behind UniFace's `AgeGender`.
CelebA also appears in the [68-point PIPNet training configuration](#300w-celeba).

#### FairFace

The [FairFace study](https://arxiv.org/abs/1908.04913) reports comparisons on its evaluation sets.
The [exporter](https://github.com/yakhyo/fairface-onnx) links the pretrained weights.
See [attribute labels](modules/attributes.md#fairface) for the categories UniFace returns.

#### AffectNet

[DDAMFN](https://github.com/SainingZhang/DDAMFN) provides training and evaluation scripts for
[AffectNet](https://arxiv.org/abs/1708.03985). UniFace exposes seven- and eight-class
[expression models](modules/attributes.md#emotion). [HSEmotion](https://github.com/av-savchenko/face-emotion-recognition)
is also trained on AffectNet.

## Evaluation Benchmarks

### Face Detection

#### WIDER FACE Validation Set

The [detection tables](models.md#face-detection-models) show Easy, Medium and Hard results separately.
RetinaFace uses multi-scale evaluation, SCRFD uses a single scale of 640, and CenterFace uses a single
pass on the original image. Those settings affect comparisons.

### Face Recognition

Read the column names in the [recognition tables](models.md#face-recognition-models).
LFW, CALFW, CPLFW, CFP-FP and AgeDB-30 are verification benchmarks.
[AdaFace](models.md#adaface) reports a true accept rate at a specified false accept rate.
That operating point does not supply a cosine threshold for other models or datasets.

### Gaze Estimation

The [MobileGaze table](models.md#mobilegaze-family) reports mean absolute error in degrees.
Lower values indicate less angular error on that evaluation.

## Training Repositories

Follow the projects' setup instructions for [detection](https://github.com/yakhyo/retinaface-pytorch),
[recognition](https://github.com/yakhyo/face-recognition), [gaze](https://github.com/yakhyo/gaze-estimation),
[head pose](https://github.com/yakhyo/head-pose-estimation) and [parsing](https://github.com/yakhyo/face-parsing).
