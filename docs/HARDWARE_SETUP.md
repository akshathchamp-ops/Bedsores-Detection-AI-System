# Hardware setup and calibration

## What you need

- A camera (720p or better) and a projector, both mounted **above the bed, looking down**, as close together as practical.
- A computer with the projector as a second display. Note its x offset: if the main screen is 1920 px wide, the projector usually starts at x = 1920.
- Optional: a ruler or a sticker of known size in view, to work out `--px-per-cm` for wound sizes.

## First run

```bash
derma --projector 1920x1080 --projector-x 1920
```

1. The projector window opens fullscreen and shows a chessboard.
2. The app finds the chessboard in the camera image and computes the camera-to-projector mapping. It saves this to `calibration.json` and uses it from then on.
3. If it can't find the board within 15 s: dim the room light, make sure the whole board is in the camera view, and press `c`. Or press `m` and click the four projected corners in the monitor window (top-left, top-right, bottom-right, bottom-left).

Recalibrate whenever the camera or projector moves (`c`, or the projected Calibrate button).

## How accurate is the projection?

The mapping is exact on the flat bed surface. On the body, which sits above that surface, projected lines can be a few millimetres off; the error grows with body height and with the distance between camera and projector.

## Touch buttons

Buttons are projected down the right edge, away from where the patient lies.

- **Dwell:** hold the index fingertip still on a button for 0.8 s. A yellow bar fills while you hold.
- **Pinch:** bring thumb and index together over a button to press it at once.

Each button fires once per visit, so a resting hand can't trigger it again and again. One RGB camera can't sense real contact with the surface; a depth camera would allow true touch.

## Wound scale

Measure a known length in the camera image in pixels and divide by its length in cm. For example, a 5 cm ruler spanning 110 px gives `--px-per-cm 22`. The scale only holds at the same camera height and zoom.

## Lighting

Projector light changes skin colour in the camera image. When you scan a wound, use Freeze or turn the overlays off (Outline, Pressure) so the wound is seen in room light. For tissue-colour comparisons over time, keep the lighting fixed and include a colour card.
