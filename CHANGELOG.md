# Changelog

## 2.12.1
- The pressure pad calls the nurse after a spot stays High for 2 seconds (was 5). It can still be switched off in Settings.

## 2.12.0
- Animal joints: 17 points and a skeleton on dogs, cats, horses, cows, sheep and other mammals (the three largest in view), with the joints where pressure sores form in orange. RTMPose trained on AP-10K; the model downloads once. Birds are outlined only.
- An animal's paw never counts as a hand: it can't move the cursor, press a button, call the nurse or stop the alarm. A person stroking the animal keeps their own hands.

## 2.11.0
- Dark mode: the moon button at the top, or `D`. Remembered on that computer, in both Derma and Open Wound Detection. The pressure map has its own colours for it, so High stands out on the dark background.

## 2.10.2
- Pressure mat map: the hip, leg and heel spots of a one-sensor mat sit on the body's hips, legs and heels (the hip spot was on the forearm). The hip zones reach further in, the tailbone zone is narrower.

## 2.10.1
- Pressure mat map: a real body silhouette lying on the mat, head to heels, instead of the simple outline.

## 2.10.0
- The pressure pad calls the nurse: when a spot stays High for 5 seconds the alarm starts, and the screen says "Called by pressure pad" with the body area. Stopping works as before (say "stop", wave both hands or press Stop); it calls again only after the pressure has gone down and come back. The demo values shown while no pad is connected never call. Switch it off under Settings.

## 2.9.1
- Pressure mat: Zero asks "Is the bed empty? Press again" when someone is on the mat, so the readings can't be spoiled by accident.
- One-sensor mat: the map glides to the new position when the patient turns instead of jumping, and with nobody in the bed it says "Bed empty" and how long the patient has been out.
- Zone cards no longer cut off the zone's name on smaller screens.

## 2.9.0
- Open Wound Detection: a camera-only edition with no pressure mat, in its own folder (`open-wound-detection/`, with a guide and `start.command`). Terminal says "Starting Open Wound Detection". The screen is one big **Check wound** button, the result first, and tips for a good picture. `derma-ui --edition wound`.
- Easier to use: the page starts in Easy view (the picture, a few big buttons, the position and the alerts), with a short "How it works" guide on the first run (`?` brings it back). Detailed view in Settings shows the status chips and keyboard hints.
- Pressure mat that is one big strain gauge (a load cell, for example through an HX711): read automatically, labelled or raw, kg, g, lb or counts. It learns its zero and which way weight moves it, ignores one-off wrong readings and the sensor's own noise, follows slow drift, and remembers all of it between runs. It shows in bed or not, how long the patient has been still, each movement and a 60-second load graph, and warns when nobody has moved for a turn interval. The whole mat shows pressure: the spots are estimated from the position the camera sees and are marked "est.", since one sensor can't measure where the weight is. Zero re-zeroes it. `--mat sim-load` to try it.
- Hand control works from much further away: when the hand model misses a small, far-away hand, it looks again at a close-up around each wrist the body pose sees (hands about twice as far away), followed from frame to frame so it stays fast. The cursor follows the hand in a box in front of the body, so small arm movements cover the whole screen from anywhere in the room, mirrored the natural way when facing the camera. The hand points are drawn on the video (`J`).

## 2.8.0
- Pressure mat panel under the video, much bigger: the bed seen from above (head left, feet right), a smooth live heat map with a body outline, the hottest spot marked with its value, each zone outlined in its colour, a card per zone (level and minutes under pressure, the longest one pulsing), highest pressure, longest under pressure and a 2-minute history.
- Only the lower body counts: sacrum, hips, thighs, calves and heels. Head, shoulders and back are still shown on the map but never build up load or alerts (`--mat-whole-body` to count everything). Calves are split into left and right.
- Nurse alarm keeps the computer's volume as it is (no more turning it up to full), and stops sounding the moment it is stopped.
- Voice: say "help" to call the nurse and "stop" to stop the alarm. Runs offline on the computer's microphone (Vosk, only those two words); the voice model (about 40 MB) downloads on the first run. Optional browser fallback in Settings. `--no-voice` to turn it off.
- Wave both hands at the camera to stop the alarm (one-hand wave still calls the nurse). The Stop button stays for the nurse.

## 2.7.0
- Simpler screen: a big video, and next to it only what matters at a glance (Call nurse, position and turn timer, alerts, pressure mat). One status at the top says "All good" or what needs doing. Display options, patient settings, measurements, system status and the log are under Settings (`O`).
- Call nurse button: a loud siren and a spoken "Bedsore pain alert" until someone presses Stop. On a Mac the computer itself sounds it (volume to full while it runs, put back after), so it works even when the browser blocks sound. The screen flashes red on every open page. Waving an open hand at the camera also calls the nurse (can be switched off in Settings). `N` key.
- Hand control: steadier cursor (one-euro filter), buttons pull the cursor in so you don't have to be exact, hold for 0.65 s to press, a button presses once until the hand moves off it, the same hand is followed when two are in view, pinch no longer flickers, pointing is recognised more easily.
- Pressure mat: zero calibration takes no time (the first frame sets each sensor's zero, a patient already lying there still counts), each sensor's zero follows its unloaded average, the mat's noise is measured and filtered out, weak mats are scaled up (up to 4x), and the values are smoothed so the map doesn't flicker. Zero button to re-zero instantly with nobody on the mat. Pressure shown as None / Low / Medium / High.
- Full screen (`P`) puts the whole app on the whole screen, not just the camera.

## 2.6.2
- Much faster: the camera and the AI run in separate threads, so the video goes to the browser at camera speed (up to 60 fps) while the AI analyses the newest frame. The camera is asked for 60 fps (`--fps`) at 1280x720 with a one-frame buffer, so no delay builds up.
- 55 points on the person: the 33 points the pose model tracks (face, hands and feet included) plus the middle of each bone, the spine, the neck and the top of the head, with face, hand and foot lines.
- The skeleton is smoothed in the browser and drawn at the screen's frame rate, so it moves fluidly even when the AI runs slower.
- The fps chip shows video and AI rates. The panels refresh 10 times a second, the drawing every frame.
- YOLO runs on the Mac GPU (mps) when it can, with the CPU as a fallback. The pose model looks for 1 person by default (`--poses 2` for more). `start-tv.command` no longer uses `--hd`.
- Fixed the video panel overlapping the side column when the toolbar was wide.

## 2.6.1
- Alerts and Position checks moved to the bottom row next to the pressure mat; Events moved to the side column.
- Full screen mode (`P`): the camera view fills the whole screen with the position, turn timer and alerts on top. `P`, `Esc` or the Exit button goes back.
- Screen guard is off by default, so no markers in the corners; `G` turns it on.

## 2.6.0
- TV mode is the browser UI again: `start-tv.command` runs `derma-ui --hd --mat auto --mat-fallback`. `P` for full screen.
- Follow zoom: the video zooms in on the person and follows them smoothly, with tracking brackets (`F`).
- Camera picker in the video toolbar; `C` switches to the next camera without restarting.
- The person is always outlined: MediaPipe pose outline first, YOLO person outline as a backup, other people in a lighter line.
- Screen guard: corner ArUco markers let the camera find the screen showing Derma; that area is blacked out in the video to stop the endless picture-in-picture, people in front of it stay visible, and the copy of a person, dog or horse on the screen is ignored. The marker size adapts to how far away the screen is (`G`).
- Touch: the fingertip is mapped onto the page through the screen's homography, so touching the TV presses buttons. Pointing finger + hold, or pinch, to press; an open hand never presses (`H`).
- Pressure mat: `--mat-protocol auto` (now the default) works out binary frames of common sizes, a frame per text line, or a row per line, at the usual baud rates, with 0..255 / 0..1023 / 0..4095 values. Clear messages when the port is busy or sends nothing readable. `--mat-fallback` shows demo values until real data arrives.

## 2.5.0
- Pressure mat in `derma-ui`: reads the 18x18 mat over USB serial (same protocol as derma_v2: binary `0xAA 0x55` + 324 bytes + checksum, or one CSV line per frame), finds the port by itself and reconnects when plugged back in.
- Live pressure heatmap and "time loaded" map with body regions (head, shoulder blades, sacrum, hips, thighs, calves, heels), per-region peak, minutes under pressure and risk.
- Alerts when a region has been under pressure for most of, or longer than, the turn interval, with what to do.
- Options: `--mat PORT|auto|sim|off`, `--mat-protocol ascii`, `--mat-size 18x18`, `--mat-flip`, `--mat-baud`.

## 2.4.0
- Animal patients: detects and outlines dogs, cats, horses, cows, sheep, birds, elephants, bears, zebras and giraffes (YOLO11 segmentation, downloads once, about 6 MB) and names the species.
- Animal panel with species, how long it has stayed still, a turn reminder and the pressure points to check for that species.
- Wound scans now handle fur and animal skin.
- `derma-ui --no-animals` to switch it off.

## 2.3.0
- `derma-ui`: browser monitor for testing with a live camera and no projector. Live feed with outline, skeleton, pressure points and wound overlay; panels for position, alerts, checks, wound assessment and healing trend, pressure load, session settings and events. `--demo` mode with normal, empty and error states.
- Shared `Engine` used by both the projector app and the browser UI.
- Each alert is logged once, with a reminder every 10 minutes.
- Side tilt reference is learned only while flat on the back or front.
- A wound at the sacrum is named "sacrum" when lying on the side.

## 2.2.0
- Correct lying position guide: projected steps for each position (or the next one when a turn is due), with automatic checks of side tilt (about 30°), head-of-bed angle and trunk twist. Guide button and `g` key.
- Long button labels shrink to fit; long guide lines wrap.
- Mac setup guide (docs/RUN_ON_MAC.md).

## 2.1.0
- Reorganised into a package: `derma/patient`, `derma/projection`, `derma/wounds`, `derma/evaluation`. Old scripts moved to `examples/`.
- `pyproject.toml` with the `derma` and `derma-eval` commands; Makefile; docs folder.
- Gemma and Gemini clients moved into `derma/wounds/llm.py` and raise `ModelError` instead of exiting.

## 2.0.0
- Bedside app with camera + projector: posture, body outline projection, pressure zones, repositioning timer, projected touch buttons.
- Open-wound detection and typing, wound assessment (tissue, redness, PUSH), healing history.
- Bedsore-focused posture checks: wound off-loading, side tilt, head-of-bed angle, immobility.
- Evaluation of bedsores, wound types and posture on 2000+ images; unit tests and CI.

## 1.0.0
- YOLO bedsore classifier demos and Gemma / Gemini single-image outlines.
