---
layout: home

hero:
  # The wordmark logo is drawn by theme/HeroInfo.vue.
  tagline: A Unified Face Analysis Library for Python
  actions:
    - theme: brand
      text: Get Started
      link: /quickstart
    - theme: alt
      text: View on GitHub
      link: https://github.com/yakhyo/uniface

features:
  - title: Face Detection
    details: RetinaFace, SCRFD, CenterFace, and YOLO detectors with 5-point landmarks, plus BlazeFace for short-range MediaPipe parity.
    link: /modules/detection
  - title: Face Recognition
    details: AdaFace, ArcFace, AuraFace, EdgeFace, HyperFace, MobileFace, and SphereFace embeddings for identity verification.
    link: /modules/recognition
  - title: Landmarks
    details: Dense facial landmark localization — 106-point (2d106det), 98 / 68-point (PIPNet), and 468/478-point 3D mesh (Face Mesh, the 478 variant adding irises) variants.
    link: /modules/landmarks
  - title: Attributes
    details: Age, gender, race (FairFace), emotion, and face states (FaceAttribNet) from faces.
    link: /modules/attributes
  - title: Face Parsing
    details: BiSeNet and SegFormer semantic segmentation with 19 facial component classes, plus XSeg face masking.
    link: /modules/parsing
  - title: Portrait Matting
    details: Trimap-free alpha matte with MODNet or PP-Matting for background removal and compositing.
    link: /modules/matting
  - title: Gaze Estimation
    details: Real-time gaze direction prediction with MobileGaze models.
    link: /modules/gaze
  - title: Head Pose
    details: 3D head orientation (pitch, yaw, roll) estimation with 6D rotation models.
    link: /modules/headpose
  - title: Tracking
    details: Multi-object tracking with BYTETracker for persistent face IDs across video frames.
    link: /modules/tracking
  - title: Anti-Spoofing
    details: Face liveness detection with MiniFASNet to prevent fraud.
    link: /modules/spoofing
  - title: Face Quality
    details: eDifFIQA scalar quality score to filter or rank faces before recognition.
    link: /modules/quality
  - title: Privacy
    details: Face anonymization with 5 blur methods for privacy protection.
    link: /modules/privacy
  - title: Vector Indexing
    details: FAISS-backed embedding store for fast multi-identity face search.
    link: /modules/stores
---
