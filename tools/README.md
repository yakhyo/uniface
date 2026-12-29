# Tools

CLI utilities for testing and running UniFace features.

## Available Tools

| Tool | Description |
|------|-------------|
| `detect.py` | Face detection on image, video, or webcam |
| `track.py` | Face tracking on video with ByteTrack |
| `analyze.py` | Complete face analysis (detection + recognition + attributes) |
| `anonymize.py` | Face anonymization/blurring for privacy |
| `emotion.py` | Emotion detection (7 classes), requires [TorchScript support](../docs/installation.md#emotion-and-pytorch) unless run with `--model hsemotion` |
| `gaze.py` | Gaze direction estimation |
| `headpose.py` | Head pose estimation (pitch, yaw, roll) |
| `landmarks.py` | 106 / 98 / 68-point facial landmark detection (`2d106det`, `PIPNet`) |
| `facemesh.py` | 468 / 478-point dense 3D face mesh (MediaPipe), irises with `--model v2_478` |
| `matting.py` | Portrait matting and background replacement (`MODNet`, `PPMatting`, `RobustVideoMatting`) |
| `recognize.py` | Face embedding extraction and comparison |
| `search.py` | Real-time face matching against reference |
| `faiss_search.py` | FAISS index build and multi-identity face search |
| `fairface.py` | FairFace attribute prediction (race, gender, age) |
| `attribute.py` | Age and gender prediction |
| `facestate.py` | Face states (eye openness, glasses, mask, sunglasses) with FaceAttribNet |
| `spoofing.py` | Face anti-spoofing detection |
| `quality.py` | Face image quality assessment (eDifFIQA) |
| `parse.py` | Face semantic segmentation (BiSeNet, SegFormer) |
| `xseg.py` | Face segmentation (XSeg) |
| `teaser.py` | Teaser videos (before/after wipe, 9:16 + 1:1 + 16:9), output-only overlay videos and showcases |
| `demo/build_demos.py` | Rebuild the component figures in `assets/demo/` from the photographs in `assets/source/` |
| `demo/hero.py` | Render the README hero grid (animated AVIF, WebP and MP4) from `teaser.py` overlay clips |
| `demo/social.py` | Render the GitHub social preview (PNG, JPG, GIF, MP4) and the docs link preview from `teaser.py` overlay clips |
| `download_model.py` | Download model weights |
| `sha256_generate.py` | Generate SHA256 hash for model files |

## Unified `--source` Pattern

Most tools use a unified `--source` argument that accepts:
- **Image path**: `--source photo.jpg`
- **Video path**: `--source video.mp4`
- **Camera ID**: `--source 0` (camera 0), `--source 1` (camera 1)

## Usage Examples

```bash
# Face detection
python tools/detect.py --source assets/source/detect_group.jpg           # image
python tools/detect.py --source video.mp4                  # video
python tools/detect.py --source 0                          # webcam

# Face tracking
python tools/track.py --source video.mp4
python tools/track.py --source video.mp4 --output tracked.mp4
python tools/track.py --source 0                           # webcam

# Face anonymization
python tools/anonymize.py --source assets/source/anon_group.jpg --method pixelate
python tools/anonymize.py --source video.mp4 --method gaussian
python tools/anonymize.py --source 0 --method pixelate

# Age and gender
python tools/attribute.py --source assets/source/age_adult.jpg
python tools/attribute.py --source 0

# Emotion detection
python tools/emotion.py --source assets/source/emotion_happy.jpg
python tools/emotion.py --source 0

# Face states (eye openness, glasses, mask, sunglasses)
python tools/facestate.py --source assets/source/state_b_glasses.jpg
python tools/facestate.py --source 0
python tools/facestate.py --source assets/source/state_b_glasses.jpg --threshold 0.7 --margin 0.1

# Gaze estimation
python tools/gaze.py --source assets/source/gaze_averted.jpg
python tools/gaze.py --source 0

# Head pose estimation
python tools/headpose.py --source assets/source/pose_right.jpg
python tools/headpose.py --source 0
python tools/headpose.py --source 0 --draw-type axis

# Landmarks
python tools/landmarks.py --source assets/source/landmarks_face.jpg
python tools/landmarks.py --source assets/source/landmarks_face.jpg --model pipnet_98
python tools/landmarks.py --source 0

# Portrait matting
python tools/matting.py --source assets/source/matte_face.jpg
python tools/matting.py --source assets/source/matte_face.jpg --bg transparent
python tools/matting.py --source 0 --model modnet_webcam --bg blur
python tools/matting.py --source 0 --model rvm

# Face mesh (468 / 478-point dense 3D)
python tools/facemesh.py --source assets/source/mesh_face.jpg
python tools/facemesh.py --source 0 --mode points
python tools/facemesh.py --source assets/source/mesh_face.jpg --detector blazeface  # six-keypoint detector
python tools/facemesh.py --source 0 --model v2_478 --mode points        # with irises

# FairFace attributes
python tools/fairface.py --source assets/source/age_adult.jpg
python tools/fairface.py --source 0

# Face parsing (BiSeNet, SegFormer)
python tools/parse.py --source assets/source/parse_face.jpg
python tools/parse.py --source assets/source/parse_face.jpg --model parsing_segformer_b2
python tools/parse.py --source 0

# Face segmentation (XSeg)
python tools/xseg.py --source assets/source/seg_face.jpg
python tools/xseg.py --source 0

# Face anti-spoofing
python tools/spoofing.py --source assets/source/age_adult.jpg
python tools/spoofing.py --source 0

# Face image quality assessment (eDifFIQA)
python tools/quality.py --source assets/source/detect_group.jpg
python tools/quality.py --source 0
python tools/quality.py --source assets/source/detect_group.jpg --variant l

# Face analyzer
python tools/analyze.py --source assets/source/detect_group.jpg
python tools/analyze.py --source 0

# Face recognition (extract embedding)
python tools/recognize.py --image assets/source/verify_now_2010.jpg

# Face comparison
python tools/recognize.py --image1 face1.jpg --image2 face2.jpg

# Face search (match against reference)
python tools/search.py --reference person.jpg --source 0
python tools/search.py --reference person.jpg --source video.mp4

# Teaser videos (any feature: detection, mesh, tracking, emotion, states, matting, ...)
python tools/teaser.py detection --source clip.mp4                  # 9:16 + 1:1 + 16:9 teasers
python tools/teaser.py mesh --source clip.mp4 --output-only         # overlay on the full frame
python tools/teaser.py showcase --teasers teasers/ --kind all       # join teasers into showcases

# Download models
python tools/download_model.py --model-type retinaface
python tools/download_model.py  # every model, about 4.01 GB (3.73 GiB)
```

## Common Options

| Option | Description |
|--------|-------------|
| `--source` | Input source: image/video path or camera ID (0, 1, ...) |
| `--detector` | Choose detector, where the tool has the option. `detect.py` takes `retinaface`, `scrfd`, `centerface`, `blazeface`, `yolov5face` or `yolov8face`; most others take `retinaface` or `scrfd`. Check `--help` |
| `--save-dir` | Output directory (default: `outputs`) |

### What `--threshold` controls

| Tool | Default | Effect |
| --- | --- | --- |
| [detect.py](detect.py) | 0.25 | Draw detections with confidence at least the cutoff. The detector applies its own filter first. |
| [attribute.py](attribute.py), [fairface.py](fairface.py), [emotion.py](emotion.py) | 0.6 | Display predictions for faces with detection confidence at least the cutoff. |
| [recognize.py](recognize.py) | 0.35 | Accept a pair when similarity exceeds the cutoff. |
| [search.py](search.py), [faiss_search.py run](faiss_search.py) | 0.4 | Accept a search match when similarity exceeds the cutoff. |
| [facestate.py](facestate.py) | 0.5 | Include each attribute whose probability exceeds the cutoff. |
| [track.py](track.py) | 0.5 | Set `BYTETracker.track_thresh`. The detector uses `min(threshold, 0.1)` to retain candidates for the second pass. |

With `--detector yolov5face`, `detect.py` selects `YOLOV5M` unless you set `--model`.
The [Python constructor](../uniface/detection/yolov5.py) defaults to `YOLOV5S`.

## Supported Formats

[The source helper](_common.py) recognizes these extensions.

**Images:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`

**Videos:** `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.flv`

**Camera:** Use integer IDs (`0`, `1`, `2`, ...)

## Quick Test

```bash
python tools/detect.py --source assets/source/detect_group.jpg
```
