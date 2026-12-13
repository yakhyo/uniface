<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-light.svg" width="360" alt="UniFace">
  </picture>
</p>

<p align="center"><b>统一的 Python 人脸分析库</b></p>

<p align="center">
  <a href="https://github.com/yakhyo/uniface/blob/main/README.md">English</a> · <b>简体中文</b> · <a href="https://github.com/yakhyo/uniface/blob/main/README.ko.md">한국어</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.uz.md">Oʻzbekcha</a>
</p>

<p align="center"><sub>本页是 <a href="https://github.com/yakhyo/uniface/blob/main/README.md">英文 README</a> 的简体中文翻译。链接指向的文档主要使用英文；更新翻译时请与英文版本保持同步。</sub></p>

<div align="center">

[![PyPI Version](https://img.shields.io/pypi/v/uniface.svg?label=Version)](https://pypi.org/project/uniface/)
[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Build Status](https://github.com/yakhyo/uniface/actions/workflows/ci.yml/badge.svg)](https://github.com/yakhyo/uniface/actions)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/uniface?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=Downloads)](https://pepy.tech/projects/uniface)
[![Kaggle Badge](https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E5%BC%8F%E7%AC%94%E8%AE%B0%E6%9C%AC-Kaggle?label=Kaggle&color=blue)](https://www.kaggle.com/yakhyokhuja/code)
[![Hugging Face Spaces](https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Spaces-blue)](https://huggingface.co/spaces/yakhyo/uniface)

</div>

<p align="center">
  UniFace 是一个轻量级、可用于生产环境的 Python 库，支持人脸检测、识别、<br>
  跟踪、关键点、人脸网格、人脸解析、视线、人脸属性、活体检测等功能。
</p>

<p align="center">
  <a href="https://yakhyo.github.io/uniface/quickstart/"><img src="https://img.shields.io/badge/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B-1f6feb?style=for-the-badge&logoColor=white" alt="快速开始"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/models/"><img src="https://img.shields.io/badge/%E6%A8%A1%E5%9E%8B%E5%BA%93-30363d?style=for-the-badge&logoColor=white" alt="模型库"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/notebooks/"><img src="https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E5%BC%8F%E7%AC%94%E8%AE%B0%E6%9C%AC-30363d?style=for-the-badge&logo=jupyter&logoColor=white" alt="交互式笔记本"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/"><img src="https://img.shields.io/badge/%E5%AE%8C%E6%95%B4%E6%96%87%E6%A1%A3-30363d?style=for-the-badge&logoColor=white" alt="完整文档"></a>
</p>

<p align="center">
  <picture>
    <source srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.avif" type="image/avif">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.webp" width="100%" alt="UniFace 在视频上运行人脸检测、关键点、人脸网格、跟踪、识别、属性、头部姿态、人脸解析和匿名化">
  </picture>
  <br>
  <sub>十五项任务中的九项，同一个库。所有叠加效果均为 UniFace 逐帧输出。</sub>
</p>

```bash
pip install "uniface[cpu]"          # CPU 和 Apple Silicon
pip install "uniface[gpu]"          # NVIDIA CUDA
pip install --pre "uniface[cpu]"    # 最新预发布版本
```

### 第一个示例脚本

`FaceAnalyzer` 通过一次调用完成检测、对齐和识别。属性模型需要显式启用。

```python
import cv2
from uniface import FaceAnalyzer, FairFace

analyzer = FaceAnalyzer(predictors=[FairFace()])

for face in analyzer.analyze(cv2.imread("photo.jpg")):
    print(face.bbox, face.sex, face.age_group, face.embedding.shape)
```

`bbox`、`confidence` 和 `landmarks` 始终会被赋值，`embedding` 在识别模型运行时（默认行为）被赋值。年龄、性别、种族、情绪
和人脸状态保持为 `None`，直到你传入相应的预测模型。

<details>
<summary><b>全部十五项任务及其对应模型</b></summary>

<br>

| 任务 | 模型 |
| --- | --- |
| 人脸检测 | RetinaFace, SCRFD, CenterFace, YOLOv5-Face, YOLOv8-Face, BlazeFace |
| 人脸识别 | AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace |
| 人脸跟踪 | BYTETracker, 视频帧之间保持一致的 ID |
| 人脸关键点 | 2d106det (106), PIPNet (98 / 68), Face Mesh (468 / 478, 3D) |
| 人脸解析 | BiSeNet, SegFormer (19 个类别), XSeg 掩码生成 |
| 人像抠图 | MODNet, PP-Matting (v1 HRNet-W18, v2 STDC1), 无需三分图 |
| 视线估计 | MobileGaze (ResNet-18 / 34 / 50, MobileNetV2, MobileOne-S0) |
| 头部姿态 | 6D 旋转表示，俯仰 / 偏航 / 翻滚 |
| 人口统计属性 | AgeGender, FairFace (年龄组、性别、种族) |
| 情绪 | AffectNet-7 和 AffectNet-8 |
| 人脸状态 | FaceAttribNet: 眼部状态、眼镜、太阳镜、口罩 |
| 人脸质量 | eDifFIQA (T / S / M / L) |
| 人脸防伪 | MiniFASNet 活体检测 |
| 匿名化 | 5 种模糊方法 |
| 向量存储 | 基于 FAISS 的嵌入向量搜索 |

支持 CPU、Apple Silicon 和 CUDA。模型权重在首次使用时下载。

</details>

<br>

### 检测人脸并测量特征

<p>
<b>人脸检测</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/detection/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/detection.jpg" width="100%">
</p>

<p>
<b>人脸关键点</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/landmarks.jpg" width="100%">
</p>

<p>
<b>人脸网格</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/#face-mesh-468-or-478-points-3d">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_mesh.jpg" width="100%">
</p>

<p>
<b>人脸质量</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/quality/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/quality.jpg" width="100%">
</p>

### 分割人脸与人像

<p>
<b>人脸解析</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/parsing.jpg" width="100%">
</p>

<p>
<b>人脸分割</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/#xseg">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation_occluded.jpg" width="100%">
</p>

<p>
<b>人像抠图</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/matting/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting_alt.jpg" width="100%">
</p>

### 估计头部朝向与视线方向

<p>
<b>头部姿态</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/headpose/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/headpose.jpg" width="100%">
</p>

<p>
<b>视线估计</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/gaze/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/gaze.jpg" width="100%">
</p>

### 分析人脸属性

<p>
<b>年龄与性别</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/demography.jpg" width="100%">
</p>

<p>
<b>情绪</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#emotion">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/emotion.jpg" width="100%">
</p>

<p>
<b>人脸状态</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#faceattribnet">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states_alt.jpg" width="100%">
</p>

### 区分真实人脸与回放攻击

<p>
<b>人脸防伪</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/spoofing/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/spoofing.jpg" width="100%">
</p>

### 匹配人脸或进行匿名化处理

<p>
<b>人脸识别</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/recognition/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/verification.jpg" width="100%">
</p>

<p>
<b>人脸匿名化</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/privacy/">文档</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/anonymization.jpg" width="100%">
</p>

<br>

---

<div align="center">

[文档](https://yakhyo.github.io/uniface/) &nbsp;·&nbsp;
[模型库](https://yakhyo.github.io/uniface/models/) &nbsp;·&nbsp;
[更新日志](https://github.com/yakhyo/uniface/blob/main/CHANGELOG.md) &nbsp;·&nbsp;
[参与贡献](https://github.com/yakhyo/uniface/blob/main/CONTRIBUTING.md) &nbsp;·&nbsp;
[问题反馈](https://github.com/yakhyo/uniface/issues)

<sub>
UniFace 使用 <a href="https://github.com/yakhyo/uniface/blob/main/LICENSE">MIT</a> 许可证；部分预训练权重采用其他许可证，因此在商业发布前请查看
<a href="https://yakhyo.github.io/uniface/license-attribution/">许可证说明</a>。<br>
本项目与 Rocket Software 的 <a href="https://uniface.com/">Uniface</a> 无关。
</sub>

</div>
