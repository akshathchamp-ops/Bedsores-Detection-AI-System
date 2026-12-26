# Bedsores Detection And Wound Detection AI System (Derma)

A bedside assistant for **bedsores (pressure injuries) and open wounds**, built for a **camera + projector** rig.

- **Posture for bedsore prevention.** Supine, prone, left or right side, sitting. Side tilt, head-of-bed angle, minutes without movement and a repositioning timer.
- **Projected onto the patient.** The body outline and at-risk pressure points, coloured by how long each has borne weight, plus a flashing alert when a turn is due.
- **Correct lying position.** A projected guide for each position (30° side tilt, heels floated, head of bed 30° or lower, pillow between knees). The camera checks tilt, head-of-bed angle and trunk twist automatically.
- **Wound off-loading.** It remembers where wounds are, warns if the patient lies on one, and never suggests a turn onto it.
- **Touch-screen projection.** The camera watches the clinician's hands. Hold a fingertip on a projected button, or pinch over it.
- **Wound detection.** Bedsore stage (I–IV, DTI, unstageable), plus surgical wounds, diabetic foot, venous and arterial ulcers, burns, lacerations, abrasions and skin tears.
- **Wound measurement.** Size in cm, tissue mix, redness around the wound, PUSH score and a healing trend per body site.
- **Evaluation.** Metrics with confidence intervals on 2000+ labelled images, for bedsores, wound types and posture.

> **Made for a medical device.** Research prototype, not clinically validated (clinical trials expected end of 2026). Not for diagnosis or treatment decisions.

## Open Wound Detection (camera only)

No pressure mat, no TV setup: just a camera. Show a wound, press **Check wound**, and it outlines the wound, names the kind and shows how sure it is. Everything about it is in [open-wound-detection/](open-wound-detection/README.md). To start it on a Mac, paste this into Terminal:

```bash
cd ~/Downloads && curl -L -o derma.zip https://github.com/akshathchamp-ops/Bedsores-Detection-AI-System/archive/refs/heads/main.zip && unzip -q -o derma.zip && cd Bedsores-Detection-AI-System-main && bash open-wound-detection/start.command
```

## Start

On a Mac, double-click **start.command** in the project folder. That's it.

Projector only (no screen): double-click `start-projector.command`. The projector is the one display, the camera is used only to read your hand so the projection works like a touch screen, and the pressure mat shows demo values (`--mat sim`). Use `--mat auto` once the real mat is plugged in.

TV: double-click `start-tv.command`. Derma opens in the browser on the main screen (the TV). Press `P` (or Full screen) to fill the screen with the camera view; `P` or `Esc` goes back to the dashboard. It reads the pressure mat over USB by itself (close the Arduino Serial Monitor first) and shows demo values, marked as such, until the mat sends data.

- **Follow:** the picture zooms in on the person and follows them (`F` to turn off).
- **Camera:** pick the camera from the menu at the top left of the video, or press `C` to go to the next one.
- **Outline:** the person is always outlined: the pose model first, a YOLO person outline when the pose model loses them.
- **Screen guard (off by default, `G`):** if the camera can see the TV, the picture repeats inside itself forever. Turning it on shows four corner markers that let Derma find the TV in the camera view and black out just that area; people standing in front of it stay visible, and the copy of you on the TV is ignored.
- **Touch:** point at the camera (or, with the screen guard on, touch the TV). Hold a pointing finger on a button for a moment, or pinch, to press it. An open hand moves the cursor but never presses (`H` to turn off). The cursor follows your hand inside a box in front of your body, so small arm movements reach the whole screen from anywhere in the room. Hands far from the camera are found too: Derma looks again at a close-up around each wrist the body pose sees. The hand points are drawn on the video (`J`).
- **Animals can't press anything:** a paw is never used as a hand, so a pet can't move the cursor, call the nurse or stop the alarm. Someone stroking the animal can still use their own hand.
- **Dark mode:** the moon button at the top (or `D`) turns the screen dark, the sun turns it light again. It is remembered on that computer.
- **Easy view:** the page starts simple: the picture, the big buttons, the position and the alerts. Detailed view (in Settings) adds the status chips and keyboard hints. `?` shows a short guide.
- **Pressure mat with one sensor:** a mat that is one big strain gauge (a load cell, for example through an HX711) works too. Derma learns its zero and direction by itself and shows whether someone is in bed, how long they have been still, and each movement. One sensor can't tell where the weight is, so the pressure spots are then estimated from the position the camera sees, and are marked "est." on the screen. Try it with `--mat sim-load`.

The first time takes a few minutes to set up. Then the browser opens with your camera, the body outline and the pressure points. To stop, close the Terminal window.

## Developer setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[yolo,dev]"      # or: make install
ollama pull gemma4:e4b            # only for wound outlines and typing
pytest -q                         # 141 tests, no camera needed
derma-ui                          # live camera in the browser, no projector needed
derma                             # bedside app with projector (same as: python -m derma)
```

`derma-ui` opens http://127.0.0.1:8765: the live feed with the body outline, skeleton, pressure points and wound outline drawn on top, plus position, alerts, checks, wound and pressure load panels. With the pressure mat plugged into USB it also shows a live pressure heatmap and warns when a body area has been under pressure too long (`--mat sim` to try it without the mat). It also finds animals (dogs, cats, horses, cows, sheep, birds and more), outlines them, draws their joints (17 points on each mammal: eyes, nose, neck, tail, shoulders, elbows, hips, knees and paws; orange marks the joints where pressure sores form; birds get the outline only), names the species and lists the pressure points to check for that animal. `derma-ui --no-wound` runs without Ollama or the YOLO models. `--hd` asks the camera for 1920x1080 (sharper follow-zoom, slower), `--fps` sets the frame rate asked of the camera (default 60), `--mat-fallback` shows demo pressure values until the mat sends real ones, `--no-guard` and `--no-hands` switch off the screen guard and the touch cursor. The red Call nurse button (or `N`, saying "help", or waving an open hand at the camera) sounds a "Bedsore pain alert" at the computer's current volume until someone says "stop", waves both hands, or presses Stop. The pressure mat calls the nurse too, when a spot stays High for 5 seconds ("Called by pressure pad"; can be switched off in Settings). The pressure mat counts the lower body only (hips to heels; `--mat-whole-body` for all of it). Mat calibration is instant; Zero re-zeroes it with nobody on the mat. Display options and details are under Settings (`O`). `derma-ui --demo` shows a simulated patient without a camera (`--demo empty` and `--demo error` show those states). `derma-ui --edition wound` is Open Wound Detection: the camera only, no pressure mat.

Common options:

```bash
derma --projector 1280x720 --projector-x 1440   # projector size and display position
derma --px-per-cm 22                             # sizes in cm and PUSH scores
derma --wound-site sacrum --wound-site "heel L"  # known wounds to keep off-loaded
derma --no-projector                             # monitor window only
```

**Keys:** `q` quit · `s` scan wound · `o` outline · `z` pressure zones · `g` position guide · `t` log a turn · `f` freeze · `c` auto-calibrate · `m` 4-click calibrate.
**Projected buttons:** Scan wound, Outline, Pressure, Guide, Log turn, Freeze, Calibrate.

## Repository layout

```
derma/                  the package
  app.py                bedside app: camera, projector, posture, wounds, touch
  vision.py             MediaPipe pose, person segmentation, hand tracking
  patient/              posture.py (posture, pressure zones, repositioning, tilt, movement),
                        guidance.py (correct lying positions), body.py (outline)
  projection/           calibration.py (camera to projector), touch.py (buttons), overlay.py (drawing)
  wounds/               detect.py (YOLO, findings, tracking), llm.py (Gemma / Gemini),
                        prompts.py, assess.py (size, tissue, PUSH), history.py (healing trend)
  evaluation/           metrics.py, evaluate.py (the derma-eval command)
  ui/                   derma-ui: the browser app (server.py, pointer.py hand control, static/ page)
  sensors/              mat.py: pressure mat (sensor grid or one load sensor)
open-wound-detection/   camera-only edition: its own guide and start.command
examples/               single-image and earlier live demos
tests/                  unit tests
docs/                   hardware setup, clinical logic, evaluation, architecture
```

## Documentation

- [Running it on a Mac](docs/RUN_ON_MAC.md)
- [Hardware setup and calibration](docs/HARDWARE_SETUP.md)
- [Clinical logic](docs/CLINICAL_LOGIC.md): posture rules, pressure zones, off-loading, PUSH, tissue colours
- [Evaluation on 2000+ images](docs/EVALUATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Changelog](CHANGELOG.md)

## Privacy

No images are saved. Session events go to `logs/session_*.csv` and wound measurements to `logs/wound_history.json`. Wound outlines use a local Gemma model by default; the Gemini example sends images to Google.

## Credits

The YOLO bedsore weights come from the Hugging Face repo `MrCzaro/Pressure_sore_classifier_YOLO`; check its license before reuse. Pose and hand models are Google MediaPipe.
