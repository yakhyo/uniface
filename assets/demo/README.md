# Demo set

Photographs and rendered figures covering every component that a still image can show.
`assets/source/` holds only the photographs the figures read; this folder holds the figures. Rebuild with:

```bash
python3 tools/demo/build_demos.py assets
```

The emotion figure needs PyTorch (`pip install torch`). A component that fails is reported and skipped.

46 source photographs (16 MB), 20 figures (5.4 MB). Every number below is measured by that script,
not quoted from a paper. Rerun it after changing a source and update this file from its output.

## Naming

One pattern for every source: **`<task>_<variant>.jpg`**, task first. A `_b` after the task marks a second
set of subjects for the same task (`state_mask` and `state_b_mask` are different people). Verification
uses `verify_<name>_<year>`, because a figure needs several photographs of one person and the
name is what tells you which.

## Source photographs, by task

| Source                                       | Feeds                 | Notes                                                                                                  |
| -------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------ |
| `detect_group.jpg`                         | detection, quality    | 7 faces                                                                                                |
| `detect_crowd.jpg`                         | detection_alt         | 29 faces, 36–46px each                                                                                |
| `anon_group.jpg`                           | anonymization         | 5 faces                                                                                                |
| `landmarks_face.jpg`                       | landmarks             |                                                                                                        |
| `mesh_face.jpg`                            | face_mesh             |                                                                                                        |
| `parse_face.jpg`                           | parsing               | 13 of 19 classes present                                                                               |
| `seg_face.jpg`                             | segmentation          |                                                                                                        |
| `seg_occluded.jpg`                         | segmentation_occluded | headscarf, so only the exposed region masks                                                            |
| `matte_face.jpg`                           | matting               |                                                                                                        |
| `matte_hair.jpg`                           | matting_alt           | flyaway hair against a plain background                                                                |
| `pose_left/center/right.jpg`               | headpose              | yaw −78° / +8° / +40°                                                                              |
| `gaze_away/averted/right.jpg`              | gaze                  | yaw −34° / −18° / +24°, so not left/centre/right                                                  |
| `age_child/adult/middle/senior.jpg`        | demography            | 3-9, 20-29, 40-49, 60-69; sorted by prediction, not filename                                           |
| `emotion_*.jpg` (8)                        | emotion               | one per AffectNet-8 class                                                                              |
| `state_closed/glasses/sunglasses/mask.jpg` | face_states           | `emotion_happy` fills the eyes-open slot                                                             |
| `state_b_glasses/sunglasses/mask.jpg`      | face_states_alt       | second set;`age_adult` and `mesh_face` fill the two accessory-free slots                           |
| `spoof_live/print/screen.jpg`              | spoofing              | a live capture and two replays of it                                                                   |
| `verify_now_2010/2014/2024.jpg`            | verification          | one living subject, three dates, left unnamed                                                          |
| `verify_einstein_1921/1947.jpg`            | verification_alt      | `_1947` is also the `tests/test_blazeface.py` fixture and notebook 04's query, so do not remove it |
| `verify_curie.jpg`                         | verification_alt      | the unpaired negative; year not recorded                                                               |
| `verify_bohr_1910/1935.jpg`                | verification_alt      | second identity, 25 years apart                                                                        |

Missing names are skipped with a warning rather than failing the run, so a partial set still builds.

## Figures

| File                      | Model                | Measured                                                                  |
| ------------------------- | -------------------- | ------------------------------------------------------------------------- |
| detection.jpg             | SCRFD-10G            | 7 faces                                                                   |
| detection_alt.jpg         | SCRFD-10G            | 29 faces, 36–46px wide, weakest score 0.74                               |
| landmarks.jpg             | 2d106det, PIPNet     | 106 / 98 / 68 points                                                      |
| face_mesh.jpg             | MediaPipe            | 468 and 478 points; landmarks above, 2556-edge tessellation below         |
| parsing.jpg               | SegFormer B2         | 13 of 19 classes present                                                  |
| segmentation.jpg          | XSeg                 | input / mask / cut out                                                    |
| segmentation_occluded.jpg | XSeg                 | 8.6% of frame masked                                                      |
| matting.jpg               | MODNet               | input / matte / composite                                                 |
| matting_alt.jpg           | MODNet               | fine hair, plain background                                               |
| headpose.jpg              | ResNet-34            | yaw −78° / +8° / +40°                                                 |
| gaze.jpg                  | MobileGaze ResNet-18 | yaw −34° / −18° / +24°                                               |
| demography.jpg            | FairFace             | 3-9, 20-29, 40-49, 60-69                                                  |
| emotion.jpg               | AffectNet-8          | all 8 classes, p 0.53–1.00                                               |
| face_states.jpg           | FaceAttribNet        | glasses 0.95, shades 1.00, mask 1.00                                      |
| face_states_alt.jpg       | FaceAttribNet        | glasses 1.00, shades 1.00, mask 1.00                                      |
| quality.jpg               | eDifFIQA(L)          | 0.410 … 0.754 across 7 faces                                             |
| spoofing.jpg              | MiniFASNet           | live Real 1.00; print Fake 0.99, screen Fake 0.98                         |
| anonymization.jpg         | BlurFace             | 4 of 5 methods, 5 faces                                                   |
| verification.jpg          | AdaFace IR-101       | +0.751 at 4 yr, +0.730 at 10 yr; −0.052 and −0.048 reject               |
| verification_alt.jpg      | AdaFace IR-101       | Einstein +0.580 at 26 yr, Bohr +0.680 at 25 yr; +0.020 and −0.047 reject |

Not covered: **tracking** needs video, and the **FAISS store** needs a database rather than an
image. Anti-spoofing is covered now, but only because the three frames come from one capture setup:
MiniFASNet judges presentation, so a found photograph is a replay by definition.

## Choices worth keeping

- **Gaze uses ResNet-18.** Against ResNet-34/50 and MobileNetV2 on the same three subjects it was
  the only backbone returning a positive yaw on the third face, so the row reads leftward to
  rightward instead of all-leftward.
- **Gaze subjects are not left/centre/right.** Measured at −34°, −18° and +24°, the middle face is
  still looking left, which is why the filenames say `away` and `averted`.
- **Demography uses FairFace, not AgeGender.** AgeGender put a child at 30 and called an elderly
  woman Male; FairFace's buckets order correctly. The figure sorts by predicted bucket, so filename
  order does not matter.
- **Head pose follows `tools/headpose.py`**: angles estimated on the unpadded bbox crop, and the cube
  has the geometry of `draw_head_pose(draw_type='cube')`.
- **Every pose and gaze card lists the same angles**, in one bar under the photo. On `pose_left`, at
  −78° of yaw, the model returns pitch 0° and roll +4°, which fits the level head. Past about 60° of
  yaw pitch and roll are often wrong (35–82° on other level profiles, as the head pose page warns), so
  recheck that card after changing the model or the photo.
- **Parsing crops to the face first.** SegFormer trains on CelebAMask-HQ, which is face-centred crops,
  so a full-body portrait leaves the face too small for eyes, brows and lips to resolve.
- **Quality runs on one photograph and shows it.** Pooling faces from several sources made the count
  unverifiable, since the reader never saw where they came from.
- **Verification avoids twins.** An identical-twin pair scored above a genuine same-person match,
  which reads as a bug rather than a demonstration. Negatives are man-vs-man so the reject is not
  trivially separable by sex.
- **One layout across the set**, after the SCRFD README demo: every figure 1600 px wide on a `#f4f6f7`
  canvas, photos as rounded cards with a soft shadow, captions 28 px and secondary text 24 px (about
  12.5 and 11 px at the 720 px a page shows them), results as tinted pills, no title bars or footers.
- **Line weight follows the face on screen**, not the image: thicker for a close-up, thinner in a
  crowd, held between 1.2 and 2.4 screen pixels (`Canvas.stroke` and `Canvas.dot`).

## Credits

Source photographs come from Pexels, Unsplash, Pixabay and Wikimedia Commons. The three
`spoof_*.jpg` frames come from [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing).

| File                     | Source                                                                                            | Author                                     | Licence                        |
| ------------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------ |
| `verify_bohr_1910.jpg` | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Niels_Bohr_-_LOC_-_ggbain_-_35303.jpg) | Bain News Service, via Library of Congress | PD-Bain, no known restrictions |
| `verify_bohr_1935.jpg` | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Niels_Bohr_1935.jpg)                   | Unknown                                    | PD-anon-70-EU                  |
