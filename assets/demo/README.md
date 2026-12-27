# Demo set

The figure builder reads photographs from `assets/source/` and writes rendered examples to
`assets/demo/`. Run this from a repository checkout to regenerate the figures.

```bash
python3 tools/demo/build_demos.py assets
```

The emotion figure needs [PyTorch with TorchScript support](../../docs/installation.md#emotion-and-pytorch). A component that fails is reported and skipped.

Check the log for `FAILED` entries. A figure count can include files left from a previous build.
The notes below describe examples from the repository photographs.

## Naming

One pattern for every source: **`<task>_<variant>.jpg`**, task first. A `_b` after the task marks a second
set of subjects for the same task (`state_mask` and `state_b_mask` are different people). Verification
uses `verify_<name>_<year>`, because a figure needs several photographs of one person and the
name is what tells you which.

## Source photographs, by task

| Source                                       | Feeds                 | Notes                                                                                                  |
| -------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------ |
| `detect_group.jpg`                         | detection, quality    | 7 faces                                                                                                |
| `detect_crowd.jpg`                         | detection_alt         | 29 detections, 36–46 px wide at the 1500 px demo size                                                                                |
| `anon_group.jpg`                           | anonymization         | 5 faces                                                                                                |
| `landmarks_face.jpg`                       | landmarks             |                                                                                                        |
| `mesh_face.jpg`                            | face_mesh             |                                                                                                        |
| `parse_face.jpg`                           | parsing               | 13 non-background classes present                                                                               |
| `seg_face.jpg`                             | segmentation          |                                                                                                        |
| `seg_occluded.jpg`                         | segmentation_occluded | headscarf, so only the exposed region masks                                                            |
| `matte_face.jpg`                           | matting               |                                                                                                        |
| `matte_hair.jpg`                           | matting_alt           | flyaway hair against a plain background                                                                |
| `pose_left/center/right.jpg`               | headpose              | yaw −78° / +8° / +40°                                                                              |
| `gaze_away/averted/right.jpg`              | gaze                  | three gaze predictions                                                  |
| `age_child/adult/middle/senior.jpg`        | demography            | 3-9, 20-29, 40-49, 60-69; sorted by prediction, not filename                                           |
| `emotion_*.jpg` (8)                        | emotion               | one per AffectNet-8 class; `emotion_surprise` also feeds `image_axes` and `bbox_format`                |
| `state_closed/glasses/sunglasses/mask.jpg` | face_states           | `emotion_happy` fills the eyes-open slot                                                             |
| `state_b_glasses/sunglasses/mask.jpg`      | face_states_alt       | second set;`age_adult` and `mesh_face` fill the two accessory-free slots                           |
| `spoof_live/print/screen.jpg`              | spoofing              | a live capture and two replays of it                                                                   |
| `verify_now_2010/2014/2024.jpg`            | verification          | one living subject, three dates, left unnamed                                                          |
| `verify_einstein_1921/1947.jpg`            | verification_alt, vector_store | `_1947` is also the `tests/test_blazeface.py` fixture and notebook 04's query, so do not remove it |
| `verify_curie.jpg`                         | verification_alt, vector_store | the unpaired negative; year not recorded                                                               |
| `verify_bohr_1910/1935.jpg`                | verification_alt, vector_store | second identity, 25 years apart                                                                        |
| `track_1.jpg` … `track_4.jpg`                | tracking              | frames 20, 31, 33 and 45 of [Pexels video 8461075](https://www.pexels.com/video/8461075/), 1920 px wide |

Missing names are skipped with a warning rather than failing the run, so a partial set still builds.

## Figures

| File                      | Model                | Measured                                                                  |
| ------------------------- | -------------------- | ------------------------------------------------------------------------- |
| detection.jpg             | SCRFD-10G            | 7 faces                                                                   |
| detection_alt.jpg         | SCRFD-10G            | 29 detections, 36–46 px wide, lowest score 0.74                               |
| landmarks.jpg             | 2d106det, PIPNet     | 106 / 98 / 68 points                                                      |
| face_mesh.jpg             | MediaPipe            | 468 and 478 points; landmarks above, 2556-edge tessellation below         |
| parsing.jpg               | SegFormer B2         | 13 non-background classes present                                                  |
| segmentation.jpg          | XSeg                 | input / mask / cut out                                                    |
| segmentation_occluded.jpg | XSeg                 | mask on an occluded face                                                      |
| matting.jpg               | MODNet               | input / matte / composite                                                 |
| matting_alt.jpg           | MODNet               | fine hair, plain background                                               |
| headpose.jpg              | ResNet-34            | yaw −78° / +8° / +40°                                                 |
| gaze.jpg                  | MobileGaze ResNet-18 | yaw −34° / −18° / +24° in the figure, −32° / −18° / +22° on OpenCV 5.1 |
| demography.jpg            | FairFace             | 3-9, 20-29, 40-49, 60-69                                                  |
| emotion.jpg               | AffectNet-8          | eight expression labels                                               |
| face_states.jpg           | FaceAttribNet        | glasses 0.95 in the figure (0.94 on OpenCV 5.1), shades 1.00, mask 1.00   |
| face_states_alt.jpg       | FaceAttribNet        | glasses 1.00, shades 1.00, mask 1.00                                      |
| quality.jpg               | eDifFIQA(L)          | 0.410 … 0.754 across 7 faces                                             |
| spoofing.jpg              | MiniFASNet           | live Real 1.00; print Fake 0.99, screen Fake 0.98                         |
| anonymization.jpg         | BlurFace             | 4 of 5 methods, 5 faces                                                   |
| verification.jpg          | AdaFace IR-101       | 0.75 at 4 yr, 0.73 at 10 yr. Other pairs −0.05 and −0.05               |
| verification_alt.jpg      | AdaFace IR-101       | Einstein 0.58 at 26 yr, Bohr 0.68 at 25 yr. Other pairs 0.02 and −0.05 |
| vector_store.jpg          | RetinaFace, ArcFace  | Einstein 1947 finds Einstein 1921 at 0.47. Other rows 0.05 and 0.05       |
| image_axes.jpg            | RetinaFace           | nose tip at (795, 601) in a 1600 × 1067 photo                             |
| bbox_format.jpg           | RetinaFace           | [685, 450, 916, 778] as corners, 231 × 328 as size                        |
| alignment.jpg             | RetinaFace, ArcFace  | eye line tilt 20° to 4° and 25° to 1°                                     |
| landmark_points.jpg       | RetinaFace, BlazeFace | 5 and 6 points                                                           |
| landmark_groups.jpg       | 2d106det, PIPNet     | 106 / 98 / 68 points, colored by part of the face                         |
| mesh_depth.jpg            | MediaPipe            | 468 points, colored by z                                                  |
| angle_signs.jpg           | ResNet-34            | pitch +17° / −20°, yaw +40° / −40°, roll +18° / −28°                      |
| headpose_angles.jpg       | none                 | 3D drawing, not a model result                                            |
| gaze_angles.jpg           | none                 | 3D drawing, not a model result                                            |
| tracking.jpg              | SCRFD, ByteTrack     | ID 4 scores 0.89, 0.78, 0.34, 0.91 and keeps its ID                       |

## How the figures are made

- `pose_or_gaze` uses HeadPose ResNet-34 and MobileGaze ResNet-18. The labels show predicted angles.
- `demography` sorts portraits by the FairFace age group prediction.
- `parsing` passes a crop to SegFormer B2.
- `quality` scores faces in the same group photograph with eDifFIQA L.
- `verification` compares aligned portraits with AdaFace IR-101. Its labels use a demo cutoff.
- `vector_store` adds three portraits to a FAISS store and searches it with a fourth. The strips show all 512 values.
- `alignment` draws a sharper 448 px version of the 112 px crop. The embedding comes from the normal call.
- `tracking` runs the tracker on the four frames only. It gives the same IDs to the same faces in all of them.
- `spoofing` uses the live, print and screen inputs from the same setup.
- `verification` avoids identical twins. A twin pair scored above a genuine same-person match, which
  reads as a bug rather than a demonstration.
- Every figure is 1600 px wide on a `#f4f6f7` canvas, with photos as rounded cards, results as tinted
  pills and no title bars or footers. Captions are 28 px and secondary text 24 px, about 12.5 and 11 px
  at the 720 px display width ([demo_render.py](../../tools/demo/demo_render.py)).
- Line weight follows the size of the face on screen, held between 1.2 and 2.4 screen pixels
  (`Canvas.stroke`).

## Credits

Source photographs come from Pexels, Unsplash, Pixabay and Wikimedia Commons. The three
`spoof_*.jpg` frames come from [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing).
The 3D head in `headpose_angles.jpg`, `gaze_angles.jpg`, `angle_signs.jpg` and the docs video `headpose.mp4` is Google's
[GNM Head](https://huggingface.co/google/gnm-v4) (Apache-2.0), rendered in Blender. The scripts here do not make these four.

| File                     | Source                                                                                            | Author                                     | Licence                        |
| ------------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------ |
| `verify_bohr_1910.jpg` | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Niels_Bohr_-_LOC_-_ggbain_-_35303.jpg) | Bain News Service, via Library of Congress | PD-Bain, no known restrictions |
| `verify_bohr_1935.jpg` | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Niels_Bohr_1935.jpg)                   | Unknown                                    | PD-anon-70-EU                  |

## Rechecking the detection and verification examples

From the repository root, run `python tools/demo/build_demos.py /path/to/output` with a separate output directory
containing a `source` link to `assets/source`. The [builder](../../tools/demo/build_demos.py)
defines the image pairs, crops and alignment in `verification` and resizes the crowd photo in `detection`.

For the checks above, the CPU run used Python 3.13.5, ONNX Runtime 1.32.0, OpenCV 5.1.0 and NumPy 2.4.6.
The committed figures match a rerun with OpenCV 4.11, whose bilinear resize rounds differently from 5.1.
That changes the gaze angles and the glasses score above. The other numbers match at the precision listed.
The crowd input had a 1500-pixel long side. SCRFD used `SCRFD_10G_KPS` at 1280×1280 and a 0.5 detection
threshold. For verification, the builder ran the shared detector in [`strip.py`](../../tools/demo/strip.py)
(SCRFD `SCRFD_10G_KPS` with a 0.4 cutoff) and aligned the largest face in each portrait for AdaFace `IR_101`.
Cosine similarities are rounded to two decimal places. These are examples from individual images.
