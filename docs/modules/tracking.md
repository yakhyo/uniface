# Tracking

Multi-object tracking using [BYTETracker](https://github.com/yakhyo/bytetrack-tracker) with Kalman filtering and IoU-based association. The tracker assigns persistent IDs to detected objects across video frames using a two-stage association strategy — first matching high-confidence detections, then low-confidence ones.

<DemoVideo name="tracking" label="Faces tracked across video frames, each keeping its ID" />

---

## How It Works

BYTETracker takes detection bounding boxes as input and returns tracked bounding boxes with persistent IDs. It does not depend on any specific detector — any source of `[x1, y1, x2, y2, score]` arrays will work.

<figure>
  <img src="@figures/tracking.jpg" alt="A face is covered by a hand for a moment and keeps its ID">
  <figcaption>Real SCRFD scores and ByteTrack IDs. The weak box still finds its track, so the ID does not change.</figcaption>
</figure>

Each frame, the tracker:

1. Splits detections into high-confidence and low-confidence groups
2. Matches high-confidence detections to existing tracks using IoU
3. Matches remaining tracks to low-confidence detections (second chance)
4. Starts new tracks for unmatched high-confidence detections
5. Removes tracks that have been lost for too long

The Kalman filter predicts where each track will be in the next frame, which helps maintain associations even when detections are noisy.

---

## Basic Usage

Use `SCRFD(confidence_threshold=0.1)` to pass lower-scoring detections to the tracker, as in
[`tools/track.py`](https://github.com/yakhyo/uniface/blob/main/tools/track.py).
The default SCRFD cutoff of 0.5 would discard all candidates for the default second pass.
The example assigns tracker IDs to detections by matching box centers after each update.

```python
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from uniface.common import xyxy_to_cxcywh
from uniface.detection import SCRFD
from uniface.tracking import BYTETracker
from uniface.draw import draw_tracks

detector = SCRFD(confidence_threshold=0.1)
tracker = BYTETracker(track_thresh=0.5, track_buffer=30)

cap = cv2.VideoCapture("video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Detect faces
    faces = detector.detect(frame)

    # 2. Build detections array: [x1, y1, x2, y2, score]
    dets = np.array([[*f.bbox, f.confidence] for f in faces])
    dets = dets if len(dets) > 0 else np.empty((0, 5))

    # 3. Update tracker
    tracks = tracker.update(dets)

    # 4. Map track IDs back to face objects
    if len(tracks) > 0 and len(faces) > 0:
        face_bboxes = np.array([f.bbox for f in faces], dtype=np.float32)
        track_ids = tracks[:, 4].astype(int)

        face_centers = xyxy_to_cxcywh(face_bboxes)[:, :2]
        track_centers = xyxy_to_cxcywh(tracks[:, :4])[:, :2]

        # One-to-one matching, so two tracks never take the same face
        dists = ((track_centers[:, None] - face_centers[None]) ** 2).sum(axis=2)
        for ti, fi in zip(*linear_sum_assignment(dists)):
            faces[fi].track_id = track_ids[ti]

    # 5. Draw
    tracked_faces = [f for f in faces if f.track_id is not None]
    draw_tracks(image=frame, faces=tracked_faces)
    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

The color follows the track ID. A face that loses its track can receive a new ID and color.

---

## Webcam Tracking

```python
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from uniface.common import xyxy_to_cxcywh
from uniface.detection import SCRFD
from uniface.tracking import BYTETracker
from uniface.draw import draw_tracks

detector = SCRFD(confidence_threshold=0.1)
tracker = BYTETracker(track_thresh=0.5, track_buffer=30)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect(frame)
    dets = np.array([[*f.bbox, f.confidence] for f in faces])
    dets = dets if len(dets) > 0 else np.empty((0, 5))

    tracks = tracker.update(dets)

    if len(tracks) > 0 and len(faces) > 0:
        face_bboxes = np.array([f.bbox for f in faces], dtype=np.float32)
        track_ids = tracks[:, 4].astype(int)

        face_centers = xyxy_to_cxcywh(face_bboxes)[:, :2]
        track_centers = xyxy_to_cxcywh(tracks[:, :4])[:, :2]

        # One-to-one matching, so two tracks never take the same face
        dists = ((track_centers[:, None] - face_centers[None]) ** 2).sum(axis=2)
        for ti, fi in zip(*linear_sum_assignment(dists)):
            faces[fi].track_id = track_ids[ti]

    draw_tracks(image=frame, faces=[f for f in faces if f.track_id is not None])
    cv2.imshow("Face Tracking - Press 'q' to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## Parameters

```python
from uniface.tracking import BYTETracker

tracker = BYTETracker(
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    low_thresh=0.1,
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `track_thresh` | 0.5 | Scores at or above this value enter the first pass |
| `track_buffer` | 30 | How many frames to keep a lost track before removing it |
| `match_thresh` | 0.8 | Maximum IoU distance (`1 - IoU`) for a first-pass match. A track and a detection match only if their IoU is at least `1 - match_thresh`, which is 0.2 at the default |
| `low_thresh` | 0.1 | Only scores strictly between this value and `track_thresh` enter the second pass |

---

## Input / Output

**Input** — `(N, 5)` numpy array with `[x1, y1, x2, y2, confidence]` per detection:

```python
import numpy as np

detections = np.array([
    [100, 50, 200, 160, 0.95],
    [300, 80, 380, 200, 0.87],
])
```

**Output** — `(M, 5)` numpy array with `[x1, y1, x2, y2, track_id]` per active track:

```python
tracks = tracker.update(detections)
print(tracks)
```

The output bounding boxes come from the Kalman filter's corrected state (the prediction fused with the matched detection), so they may differ slightly from the input. Track IDs identify tracks within this tracker. They do not establish identity.

---

## Resetting the Tracker

When switching to a different video or scene, reset the tracker to clear all internal state:

```python
tracker.reset()
```

This clears all active, lost, and removed tracks, resets the frame counter, and restarts track IDs at 1.

Each `BYTETracker` numbers its own tracks starting at 1, so trackers running on different streams do not affect each other's IDs.

---

## Visualization

Use this inside the frame loop after assigning `face.track_id`. `draw_tracks` colors boxes by track ID.

```python
from uniface.draw import draw_tracks

draw_tracks(
    image=frame,
    faces=[f for f in faces if f.track_id is not None],
    draw_landmarks=True,
    draw_id=True,
    corner_bbox=True,
)
```

---

## Small Face Performance

A small displacement can reduce the overlap between two small boxes enough to prevent a match.
[BYTETracker](https://github.com/yakhyo/uniface/blob/main/uniface/tracking/bytetrack/tracker.py)
uses IoU distance for the first association. Increasing `match_thresh` permits lower overlap.
Increasing `track_buffer` keeps lost tracks longer.

The following values illustrate how to change both settings. Check for ID switches and
missed matches on your own clips.

```python
tracker = BYTETracker(
    track_thresh=0.4,
    track_buffer=60,
    match_thresh=0.9,
)
```

---

## References

- [yakhyo/bytetrack-tracker](https://github.com/yakhyo/bytetrack-tracker) — standalone BYTETracker implementation used in UniFace
- [ByteTrack paper](https://arxiv.org/abs/2110.06864) — Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box"

---

## See Also

- [Detection](detection.md) — face detection models
- [Video & Webcam](../recipes/video-webcam.md) — video processing patterns
- [Inputs & Outputs](../concepts/inputs-outputs.md) — data types and formats
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) — command-line scripts for all UniFace modules
