<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/.github/logos/logo/uniface-logo-light.svg" width="360" alt="UniFace">
  </picture>
</p>

<p align="center"><b>Python용 통합 얼굴 분석 라이브러리</b></p>

<p align="center">
  <a href="https://github.com/yakhyo/uniface/blob/main/README.md">English</a> · <a href="https://github.com/yakhyo/uniface/blob/main/README.zh-CN.md">简体中文</a> · <b>한국어</b> · <a href="https://github.com/yakhyo/uniface/blob/main/README.uz.md">Oʻzbekcha</a>
</p>

<div align="center">

[![PyPI Version](https://img.shields.io/pypi/v/uniface.svg?label=Version)](https://pypi.org/project/uniface/)
[![Python Version](https://img.shields.io/badge/Python-3.11%E2%80%933.14-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Build Status](https://github.com/yakhyo/uniface/actions/workflows/ci.yml/badge.svg)](https://github.com/yakhyo/uniface/actions)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/uniface?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=Downloads)](https://pepy.tech/projects/uniface)
[![Kaggle Badge](https://img.shields.io/badge/%EB%85%B8%ED%8A%B8%EB%B6%81-Kaggle?label=Kaggle&color=blue)](https://www.kaggle.com/yakhyokhuja/code)
[![Hugging Face Spaces](https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Spaces-blue)](https://huggingface.co/spaces/yakhyo/uniface)

</div>

<p align="center">
  UniFace는 얼굴 검출, 인식, 추적을 위한 Python 라이브러리입니다.<br>
  랜드마크, 페이스 메시, 얼굴 파싱, 시선 추정, 얼굴 속성 분석, 안티스푸핑도 지원합니다.
</p>

<p align="center">
  <a href="https://yakhyo.github.io/uniface/quickstart/"><img src="https://img.shields.io/badge/%EC%8B%9C%EC%9E%91%ED%95%98%EA%B8%B0-1f6feb?style=for-the-badge&logoColor=white" alt="시작하기"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/models/"><img src="https://img.shields.io/badge/%EB%AA%A8%EB%8D%B8%20%EB%AA%A8%EC%9D%8C-30363d?style=for-the-badge&logoColor=white" alt="모델 모음"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/notebooks/"><img src="https://img.shields.io/badge/%EB%85%B8%ED%8A%B8%EB%B6%81-30363d?style=for-the-badge&logo=jupyter&logoColor=white" alt="노트북"></a>
  &nbsp;
  <a href="https://yakhyo.github.io/uniface/"><img src="https://img.shields.io/badge/%EC%A0%84%EC%B2%B4%20%EB%AC%B8%EC%84%9C-30363d?style=for-the-badge&logoColor=white" alt="전체 문서"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/uniface_hero.avif" width="100%" alt="얼굴 검출, 랜드마크, 페이스 메시, 추적, 인식, 속성, 머리 자세, 얼굴 파싱, 익명화를 동영상에서 실행하는 UniFace">
  <br>
  <sub>모든 오버레이는 UniFace가 프레임마다 직접 그린 결과입니다.</sub>
</p>

실행 환경에 맞는 명령 하나를 선택하세요.

```bash
pip install "uniface[cpu]"          # CPU 및 Apple Silicon
```

```bash
pip install "uniface[gpu]"          # NVIDIA CUDA
```

### 첫 번째 예제

작업 폴더에 사진을 `photo.jpg`로 저장하세요. `FaceAnalyzer`는 기본적으로 RetinaFace로 얼굴을 검출하고
EdgeFace로 임베딩을 추출합니다. 이 예제에서는 얼굴 속성을 예측하기 위해 FairFace를 추가합니다.

```python
import cv2
from uniface import FaceAnalyzer, FairFace

image = cv2.imread("photo.jpg")
if image is None:
    raise FileNotFoundError("photo.jpg")

analyzer = FaceAnalyzer(predictors=[FairFace()])
faces = analyzer.analyze(image)
for face in faces:
    shape = face.embedding.shape if face.embedding is not None else None
    print(face.bbox, face.sex, face.age_group, shape)
```

검출된 얼굴마다 `bbox`, `confidence`, `landmarks`가 있습니다. 얼굴이 검출되지 않으면 `faces`는 빈 리스트입니다.
기본 임베딩의 형태는 `(512,)`입니다. 인식을 끄거나 검출기가 정렬용 랜드마크를 제공하지 않거나 추출에 실패하면
`embedding`은 `None`일 수 있습니다. 속성 예측에 실패한 경우에도 해당 필드가 `None`으로 남을 수 있습니다.

<details>
<summary><b>UniFace의 기능과 모델</b></summary>

<br>

| 작업 | 모델 |
| --- | --- |
| 얼굴 검출 | RetinaFace, SCRFD, CenterFace, YOLOv5-Face, YOLOv8-Face, BlazeFace |
| 얼굴 인식 | AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, SphereFace |
| 얼굴 추적 | BYTETracker, 동영상 프레임 간 ID 유지 |
| 얼굴 랜드마크 | 2d106det (106), PIPNet (98 / 68), Face Mesh (468 / 478, 3D) |
| 얼굴 파싱 | BiSeNet, SegFormer (19개 클래스), XSeg 마스크 생성 |
| 인물 매팅 | MODNet, PP-Matting (v1 HRNet-W18, v2 STDC1), 트라이맵 불필요 |
| 시선 추정 | MobileGaze (ResNet-18 / 34 / 50, MobileNetV2, MobileOne-S0) |
| 머리 자세 | 6D 회전 표현, 피치 / 요 / 롤 |
| 인구통계학적 속성 | AgeGender, FairFace (연령대, 성별, 인종) |
| 감정 | AffectNet-7 및 AffectNet-8, HSEmotion (PyTorch 불필요) |
| 얼굴 상태 | FaceAttribNet: 눈 상태, 안경, 선글라스, 마스크 |
| 얼굴 품질 | eDifFIQA (T / S / M / L) |
| 얼굴 위조 방지 | MiniFASNet 생체 감지 |
| 익명화 | 검출된 얼굴을 가리는 5가지 방식 |
| 벡터 저장소 | FAISS 기반 임베딩 검색 |

CPU, Apple Silicon 및 CUDA에서 실행됩니다. 모델 가중치는 처음 사용할 때 다운로드됩니다.

</details>

<br>

### 얼굴 검출과 특징 측정

<p>
<b>얼굴 검출</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/detection/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/detection.jpg" width="100%">
</p>

<p>
<b>얼굴 랜드마크</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/landmarks.jpg" width="100%">
</p>

<p>
<b>얼굴 메시</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/landmarks/#face-mesh-468-or-478-points-3d">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_mesh.jpg" width="100%">
</p>

<p>
<b>얼굴 품질</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/quality/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/quality.jpg" width="100%">
</p>

### 얼굴과 인물 영역 분리

<p>
<b>얼굴 파싱</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/parsing.jpg" width="100%">
</p>

<p>
<b>얼굴 세그멘테이션</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/parsing/#xseg">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/segmentation_occluded.jpg" width="100%">
</p>

<p>
<b>인물 매팅</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/matting/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/matting_alt.jpg" width="100%">
</p>

### 머리 방향과 시선 추정

<p>
<b>머리 자세</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/headpose/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/headpose.jpg" width="100%">
</p>

<p>
<b>시선 추정</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/gaze/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/gaze.jpg" width="100%">
</p>

### 얼굴 속성 분석

<p>
<b>나이와 성별</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/demography.jpg" width="100%">
</p>

<p>
<b>감정</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#emotion">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/emotion.jpg" width="100%">
</p>

<p>
<b>얼굴 상태</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/attributes/#faceattribnet">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states.jpg" width="100%"><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/face_states_alt.jpg" width="100%">
</p>

### 재생 공격 징후 확인

<p>
<b>얼굴 위조 방지</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/spoofing/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/spoofing.jpg" width="100%">
</p>

### 얼굴 매칭과 익명화

<p>
<b>얼굴 인식</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/recognition/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/verification.jpg" width="100%">
</p>

<p>
<b>얼굴 익명화</b> &nbsp;·&nbsp; <a href="https://yakhyo.github.io/uniface/modules/privacy/">문서</a><br>
<img src="https://raw.githubusercontent.com/yakhyo/uniface/main/assets/demo/anonymization.jpg" width="100%">
</p>

### 기여자

<a href="https://github.com/yakhyo/uniface/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=yakhyo/uniface" alt="UniFace contributors" height="40">
</a>

<br>

---

<div align="center">

[문서](https://yakhyo.github.io/uniface/) &nbsp;·&nbsp;
[모델 모음](https://yakhyo.github.io/uniface/models/) &nbsp;·&nbsp;
[변경 내역](https://github.com/yakhyo/uniface/blob/main/CHANGELOG.md) &nbsp;·&nbsp;
[기여하기](https://github.com/yakhyo/uniface/blob/main/CONTRIBUTING.md) &nbsp;·&nbsp;
[이슈](https://github.com/yakhyo/uniface/issues)

<sub>
UniFace는 <a href="https://github.com/yakhyo/uniface/blob/main/LICENSE">MIT</a> 라이선스를 사용합니다. 일부 사전 학습 가중치에는 다른 라이선스가 적용되므로 상업적으로 배포하기 전에
<a href="https://yakhyo.github.io/uniface/license-attribution/">라이선스 안내</a>를 확인하세요.<br>
이 프로젝트는 Rocket Software의 <a href="https://uniface.com/">Uniface</a>와 관련이 없습니다.
</sub>

</div>
