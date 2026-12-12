# Architecture

## One frame of the bedside app (`derma/app.py`)

```
camera frame
  ├─ vision.PoseSegmenter ──> 33 landmarks + person mask
  │     ├─ patient.posture.classify_posture ─> PostureSmoother ─> RepositionMonitor (timer, zone loads, wound zones)
  │     ├─ patient.posture.BodyGeometry      ─> side tilt, head-of-bed angle
  │     ├─ patient.posture.MovementTracker   ─> minutes without movement
  │     └─ patient.body.OutlineExtractor     ─> body outline polygon
  ├─ vision.HandTracker ──> fingertips ─> calibration.cam_to_proj ─> projection.touch.TouchController ─> button actions
  ├─ WoundWorker (background threads)
  │     ├─ wounds.detect.YoloEnsemble        ─> "Bedsore classifier: ..." status
  │     └─ wounds.detect.gemma_outline       ─> WoundFinding (on Scan)
  │           ─> wounds.detect.refine (GrabCut) ─> track (optical flow) between scans
  │           ─> wounds.assess.assess        ─> size, tissue, redness, PUSH
  │           ─> wounds.history.WoundHistory ─> healing trend per site
  └─ patient.posture.posture_warnings ─> Scene
                                           ├─ projection.overlay.draw_monitor   (clinician screen)
                                           └─ projection.overlay.draw_projector (onto the patient)
```

## Design rules

- **Testable core.** Posture, zones, calibration, touch, assessment, history and metrics are pure functions or small classes over numpy arrays, with no camera or model. The unit tests cover them.
- **Models load lazily.** MediaPipe, YOLO and Gemma are only imported when used, so the tests and the evaluator for one task don't need the rest.
- **The camera loop never blocks on a model.** YOLO and Gemma run in background threads; the wound outline is tracked by optical flow between scans.
- **Calibration drives all drawing.** Everything is computed in camera pixels and mapped to the projector at draw time.
- **No images are stored.** Only events and measurements are written to `logs/`.

## Adding a model

- A new wound backend: add a function to `wounds/llm.py` that takes an image and returns the prompt's JSON, then register it in `BACKENDS`.
- A new posture rule: change `classify_posture` and add a synthetic-landmark test in `tests/test_posture.py` (see `tests/conftest.py:body`).
