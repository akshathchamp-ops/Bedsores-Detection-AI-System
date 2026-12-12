# Bedsores Detection AI System (Derma)

A bedside assistant for **bedsores (pressure injuries) and open wounds**, built for a **camera + projector** rig. It watches the patient and works out their posture with bedsore prevention in mind. It outlines their body and **projects that outline and the at-risk pressure points back onto them**. It times repositioning, keeps weight off existing wounds, and finds, types, measures and tracks wounds over time. The projection also works like a **touch screen**: the camera watches the clinician's hands.

**Made for a medical device.** Research prototype, not clinically validated (clinical trials expected end of 2026). Not for diagnosis or treatment decisions.

## Features

| | What it does | How |
|---|---|---|
| Posture | Supine, prone, left lateral, right lateral, sitting, smoothed over time | MediaPipe Pose landmarks + geometric rules (`derma/posture.py`) |
| Body outline | Live outline of the person, projected onto them | Pose model's segmentation mask, temporally smoothed (`derma/body.py`) |
| Pressure map | Weight-bearing bony prominences for the current posture (sacrum, heels, trochanters, occiput, ...), coloured by accumulated load | NPIAP/EPUAP zone table + load/recovery model |
| Repositioning | Time in posture, turn-due alert projected on the bed, suggested next posture (30° tilt), session log CSV | `RepositionMonitor` |
| Wound off-loading | Remembers where wounds are (`--wound-site sacrum`, or found by a scan). Warns if the patient lies on one and never suggests a turn onto it. Wound zones count double for risk | `RepositionMonitor.wound_zones` |
| Bedsore posture checks | Side tilt (30° recommended, >60° loads the trochanter), head-of-bed >30° (sacral shear), minutes without movement | `BodyGeometry`, `MovementTracker`, `posture_warnings` |
| Projector mapping | Camera-to-projector calibration so drawings land on the body | Projected chessboard + homography, auto flip check; 4-click manual fallback (`derma/projector.py`) |
| Touch screen | Hold a fingertip on a projected button (0.8 s) or pinch over it | MediaPipe Hands + dwell/pinch controller (`derma/touch.py`) |
| Bedsore detection | Presence and stage (I-IV, DTI, unstageable) | YOLO ensemble + flip TTA (`derma/wound.py`) |
| Open-wound detection | Pressure injury, surgical wound, diabetic foot ulcer, venous / arterial ulcer, burn, laceration, abrasion, skin tear; open vs intact; exudate; outline and body location | Gemma via Ollama, GrabCut refine, optical-flow tracking (`derma/wound.py`, `derma/prompts.py`) |
| Wound assessment | Length × width, area in cm², tissue mix (granulation / slough / necrotic / epithelial), periwound redness, PUSH 3.0 score | `derma/assess.py` |
| Healing trend | Per-site history (numbers only, no images) and % area change per week: improving / stalled / deteriorating | `derma/history.py` |
| Evaluation | Sensitivity, specificity, AUC with bootstrap 95% CIs, screening threshold, stage kappa, outline IoU/Dice, posture confusion; 2000-image minimum check | `evaluate.py` |

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull gemma4:e4b        # only needed for wound outlines
```

MediaPipe model files (pose, hands) download into `models/` on first run. The YOLO weights come from the Hugging Face repo `MrCzaro/Pressure_sore_classifier_YOLO`; check its license before reuse.

## Run the bedside app

```bash
python derma_app.py                         # camera 0, projector as the 2nd display at x=1920
python derma_app.py --projector 1280x720 --projector-x 1440 --turn-minutes 120 --px-per-cm 22
python derma_app.py --no-projector          # monitor window only
python derma_app.py --wound-site sacrum --wound-site "heel L"   # known wounds to keep off-loaded
```

**Hardware layout.** Mount the camera and projector above the bed, both looking down and close together. On first start the app projects a chessboard and calibrates by itself, saving to `calibration.json`. Press `c` to recalibrate, or `m` to click the 4 projected corners by hand.

**Projected buttons** (right edge, away from the patient): Scan wound, Outline, Pressure, Log turn, Freeze, Calibrate.

**Keys:** `q` quit · `s` scan wound · `o` outline · `z` pressure zones · `t` log a turn · `f` freeze · `c`/`m` calibrate.

Session events (posture changes, turns, alerts, scans, touches) go to `logs/session_*.csv`. Wound measurements go to `logs/wound_history.json`. No images are saved. Give `--px-per-cm` (for example from a ruler or a sticker of known size in view) to get sizes in cm and PUSH scores.

## Evaluate on 2000+ images

```bash
# wound: sub-folders not_pressure_sore/, stage_1/ ... stage_4/, unstageable/, dti/
python evaluate.py wound --data data/ --all-weights
python evaluate.py wound --data data/ --masks masks/ --outline     # also outline IoU/Dice (slow)
# other open wounds go in their own folders (surgical/, burn/, ...) and count as hard negatives
# open-wound typing with Gemma: pressure_injury/ surgical/ diabetic_foot_ulcer/ venous_leg_ulcer/ burn/ ... normal/
python evaluate.py wound-type --data wounds/
# posture: sub-folders supine/ prone/ left/ right/ sitting/
python evaluate.py posture --data posture_data/
```

Each run writes `reports/<task>_<time>.md`, `.json` and a per-image `.csv` for reviewing failures. It warns when fewer than `--min-images` (default 2000) images were scored. Keep test images out of any training data, and report results per skin tone and per camera.

## Tests

```bash
pytest -q
```

The 44 unit tests cover posture rules, pressure zones, wound off-loading, tilt and head-of-bed estimates, movement tracking, wound typing, tissue mix across skin tones, PUSH scoring and healing trends. They also cover calibration recovery (including a 180-degree flipped board), dwell and pinch touch, outline extraction, metrics and rendering. They need no camera or downloads.

## Layout

```
derma_app.py        bedside app (camera + projector + touch)
evaluate.py         dataset evaluation and reports
derma/              posture, body, projector, touch, vision, wound, prompts, assess, history, metrics, overlay
segment_local.py    one-image Gemma outline (Ollama)
segment_ai.py       one-image outline via the Gemini API
live_outline.py     earlier live demo: YOLO + Gemma outline on the camera view
live_ps.py, live_local.py, test_ps.py   earlier YOLO demos
```

## Known limits

- One RGB camera has no depth, so "touch" is dwell or pinch, not true contact. A depth camera would allow real touch.
- The homography is exact on the bed plane. On the body the projection can be off by a few millimetres.
- Projector light on the patient can lower pose and skin-colour accuracy. Dim the projection when you scan a wound.
- Posture rules assume an overhead camera. Blankets that hide the shoulders or hips give "unknown".
- Tissue colours and redness depend on lighting and camera. Use fixed lighting and a colour card when comparing over time. Redness is harder to see on darker skin, so a low erythema index does not rule it out.
- Open-wound typing comes from a general vision-language model (Gemma) and has not been validated. Run `evaluate.py wound-type` on your own labelled images first.
