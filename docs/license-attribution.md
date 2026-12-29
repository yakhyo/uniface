# Licenses & Attribution

## UniFace License

[UniFace's MIT license](https://github.com/yakhyo/uniface/blob/main/LICENSE) covers its own source code.
The [registry](https://github.com/yakhyo/uniface/blob/main/uniface/constants.py) identifies the files
UniFace downloads. Check the publisher's terms for the particular weights you plan to use.

## Model Credits

The code column refers to the named upstream project. The weights column records what the publisher
or exporter explicitly states. **Unverified** means the linked sources did not establish separate
weight terms. A code license alone does not establish permission to use a model.

| Model | Source | Upstream code | Pretrained weights |
| --- | --- | --- | --- |
| RetinaFace | [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch), `RESNET50` weights from [HivisionIDPhotos](https://huggingface.co/TheEeeeLin/HivisionIDPhotos_matting) | MIT | Unverified for the training project. The linked `RESNET50` model repository lists Apache-2.0. |
| SCRFD | [yakhyo/scrfd-pytorch](https://github.com/yakhyo/scrfd-pytorch) | MIT | [WIDER FACE restrictions](#scrfd) |
| CenterFace | [Star-Clouds/CenterFace](https://github.com/Star-Clouds/CenterFace) | MIT | Unverified |
| BlazeFace | [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx) — architecture & weights from Google [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 | [Exporter attribution](https://github.com/yakhyo/mediapipe-face-mesh-onnx#license-and-attribution) lists Apache-2.0 for MediaPipe |
| YOLOv5-Face | [yakhyo/yolov5-face-onnx-inference](https://github.com/yakhyo/yolov5-face-onnx-inference), original implementation [deepcam-cn/yolov5-face](https://github.com/deepcam-cn/yolov5-face) | GPL-3.0 (original implementation) | Unverified |
| YOLOv8-Face | [yakhyo/yolov8-face-onnx-inference](https://github.com/yakhyo/yolov8-face-onnx-inference), original implementation [derronqi/yolov8-face](https://github.com/derronqi/yolov8-face) | GPL-3.0 (original implementation) | Unverified |
| AdaFace | [yakhyo/adaface-onnx](https://github.com/yakhyo/adaface-onnx) — architecture & weights from [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) | MIT | [Non-commercial research. Commercial use requires an MSU license.](#adaface) |
| ArcFace | [InsightFace](https://github.com/deepinsight/insightface) | MIT | [Non-commercial research](#insightface) |
| AuraFace | [yakhyo/auraface-onnx](https://github.com/yakhyo/auraface-onnx), architecture & weights from [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | Apache-2.0 | [Apache-2.0 model card](https://huggingface.co/fal/AuraFace-v1) |
| EdgeFace | [yakhyo/edgeface-onnx](https://github.com/yakhyo/edgeface-onnx) — architecture & weights from [otroshi/edgeface](https://github.com/otroshi/edgeface), Idiap Research Institute | BSD-3-Clause (original project) | [The repository and XXS model card differ](#unclear-terms) |
| HyperFace | [yakhyo/hyperface-onnx](https://github.com/yakhyo/hyperface-onnx), architecture & weights from [Idiap/HyperFace-50k-StyleGAN](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) | MIT | [MIT model card](https://huggingface.co/Idiap/HyperFace-50k-StyleGAN) |
| MobileFace | [yakhyo/face-recognition](https://github.com/yakhyo/face-recognition) | MIT | Unverified |
| SphereFace | [yakhyo/face-recognition](https://github.com/yakhyo/face-recognition) | MIT | Unverified |
| BiSeNet | [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing) | MIT | [CelebAMask-HQ restrictions](#face-parsing) |
| SegFormer | [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing) | MIT | [CelebAMask-HQ and MiT restrictions](#face-parsing) |
| MobileGaze | [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) | MIT | Unverified |
| HeadPose | [yakhyo/head-pose-estimation](https://github.com/yakhyo/head-pose-estimation) | MIT | Unverified |
| XSeg | [yakhyo/face-segmentation](https://github.com/yakhyo/face-segmentation), model from [iperov/DeepFaceLab](https://github.com/iperov/DeepFaceLab) | GPL-3.0 | Unverified |
| MODNet | [yakhyo/modnet](https://github.com/yakhyo/modnet) | Apache-2.0 | [Apache-2.0 for code and models](https://github.com/ZHKKKe/MODNet#license) |
| PP-Matting | [yakhyo/ppmatting](https://github.com/yakhyo/ppmatting) | Apache-2.0 | Unverified |
| RobustVideoMatting | [yakhyo/robust-video-matting](https://github.com/yakhyo/robust-video-matting), architecture & weights from [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) | GPL-3.0 | [Unverified](https://github.com/PeterL1n/RobustVideoMatting/issues/191) |
| MiniFASNet | [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing) | Apache-2.0 | Unverified |
| FairFace | [yakhyo/fairface-onnx](https://github.com/yakhyo/fairface-onnx) | MIT | [CC BY 4.0 per the exporter](https://github.com/yakhyo/fairface-onnx#license) |
| Emotion | [SainingZhang/DDAMFN](https://github.com/SainingZhang/DDAMFN) | None stated | [Unverified](#unclear-terms) |
| HSEmotion | [av-savchenko/face-emotion-recognition](https://github.com/av-savchenko/face-emotion-recognition) | Apache-2.0 | [See unclear terms](#unclear-terms) |
| eDifFIQA | [yakhyo/face-image-quality-assessment](https://github.com/yakhyo/face-image-quality-assessment), model from [LSIbabnikz/eDifFIQA](https://github.com/LSIbabnikz/eDifFIQA) | MIT | MIT |
| AgeGender | [InsightFace](https://github.com/deepinsight/insightface) — `genderage` from the buffalo packs | MIT | [Non-commercial research](#insightface) |
| FaceAttribNet | [Qualcomm AI Hub Models](https://github.com/qualcomm/ai-hub-models), [ONNX export](https://github.com/yakhyo/face-attribute) | BSD-3-Clause | [BSD-3-Clause per Qualcomm AI Hub](https://aihub.qualcomm.com/models/face_attrib_net) |
| PIPNet | [yakhyo/pipnet-onnx](https://github.com/yakhyo/pipnet-onnx) — meanface tables vendored from [jhb86253817/PIPNet](https://github.com/jhb86253817/PIPNet) | MIT | Unverified |
| Landmark106 | [InsightFace](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) — `2d106det` | MIT | [Non-commercial research](#insightface) |
| Face Mesh | [MediaPipe](https://github.com/google-ai-edge/mediapipe), [V1 conversion](https://github.com/PINTO0309/facemesh_onnx_tensorrt), [ONNX exports](https://github.com/yakhyo/mediapipe-face-mesh-onnx) | Apache-2.0 | [Exporter attribution](https://github.com/yakhyo/mediapipe-face-mesh-onnx#license-and-attribution) lists Apache-2.0 for MediaPipe and the V1 conversion |

## Model and training data restrictions {#non-commercial-weights}

### AdaFace {#adaface}

The [AdaFace license](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE) covers the code
under MIT. The authors allow free use of the pretrained models for non-commercial research and
require a license from Michigan State University for commercial use. The license includes contact details.

### InsightFace — ArcFace, AgeGender, Landmark106 {#insightface}

[InsightFace](https://github.com/deepinsight/insightface#license) distinguishes its MIT code from
training data and pretrained models provided for non-commercial research. Check the project's
licensing instructions for the specific model pack. For open-source recognition packs such as
`buffalo_l`, InsightFace asks for licensing requests at
[recognition-oss-pack@insightface.ai](mailto:recognition-oss-pack@insightface.ai).

### SCRFD {#scrfd}

The [SCRFD training project](https://github.com/yakhyo/scrfd-pytorch#license) identifies
[WIDER FACE](datasets.md#wider-face) as its training data and notes the non-commercial research restriction.
The project lists MIT for its code.

### Face parsing — BiSeNet, SegFormer {#face-parsing}

The [training project](https://github.com/yakhyo/face-parsing#license) identifies
[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) as training data for both
models and notes its non-commercial research restriction. It also identifies the pretrained MiT
encoder in SegFormer and links to [NVIDIA's terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE).
Check these sources separately from the MIT license for the training code.

## Unclear terms {#unclear-terms}

- **EdgeFace** has a [BSD-3-Clause repository license](https://github.com/otroshi/edgeface/blob/main/LICENSE).
  [Idiap's XXS model card](https://huggingface.co/Idiap/EdgeFace-XXS) lists CC BY-NC-SA 4.0.
  `FaceAnalyzer()` uses XXS by default. Confirm the applicable terms with the publisher.
- **Emotion** uses DDAMFN. We could not verify separate license terms for the pretrained files in
  the [upstream repository](https://github.com/SainingZhang/DDAMFN).
- **HSEmotion** has an [Apache-2.0 repository license](https://github.com/av-savchenko/face-emotion-recognition/blob/main/LICENSE)
  and the weights are stored in that repository. Its README names only the code when it describes the license.
  The weights were trained on AffectNet, which has its own terms.
