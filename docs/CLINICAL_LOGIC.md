# Clinical logic

This page sets out every rule and threshold the software uses, so a clinician can check them. They follow the NPIAP/EPUAP 2019 international guideline where one applies. All values are defaults, not validated clinical cut-offs. Code: `derma/patient/posture.py`, `derma/wounds/assess.py`, `derma/wounds/history.py`.

## Posture (overhead camera)

| Posture | Rule |
|---|---|
| unknown | shoulders or hips not visible (for example covered by a blanket) |
| sitting | trunk-thigh angle below 135° |
| left / right side | shoulder width below 0.42 × torso length; the shoulder and hip nearer the camera are the upper side |
| supine / prone | vote of face visibility and body handedness (left/right shoulder order against head-to-hips direction) |

The label must win 60% of the last 30 frames before it changes. A change of posture counts as a turn once held for 60 s.

## Pressure zones

| Posture | Weight-bearing zones |
|---|---|
| supine | occiput, scapulae, elbows, sacrum, heels |
| side | ear, shoulder, elbow, greater trochanter, knee, ankle on the lower side |
| prone | forehead/face, chest, iliac crests, knees, toes |
| sitting | sacrum, ischial tuberosities, scapulae, heels |

**Load model:** a zone gains 1 unit per minute while it bears weight and loses 2 units per minute while off-loaded. Risk = load ÷ turn interval (default 120 min). Colour: green below 60%, amber below 100%, red at 100% or more. A zone with an existing wound counts double.

## Repositioning and off-loading

- **Turn due:** when time in the current posture reaches the interval (`--turn-minutes`).
- **Suggested next posture:** never one that loads an existing wound. Among the rest, the one whose zones carry the least load. Prone only as a last resort. Side-lying is suggested at a **30° tilt**.
- **Lying on a wound:** an immediate "OFF-LOAD WOUND" alert.
- **Side tilt:** estimated from how much the shoulders narrow (cos of tilt) against the flat-lying width. Warns above 60°, where the trochanter takes the load.
- **Head of bed:** estimated from how much the trunk shortens against the thighs. Warns above 30° because of shear on the sacrum.
- **Immobility:** warns after 30 min with no movement larger than 4% of torso length.

## Correct lying positions (projected guide)

The Guide button (key `g`) projects the steps for the current position, or for the target position when a turn is due. Code: `derma/patient/guidance.py`.

| Position | Steps |
|---|---|
| On the back | head of bed 30° or lower; heels floated with a pillow under the calves; knees bent 5–10°; shoulders and hips in line, arms supported; nothing under the sacrum, no creased sheets |
| On the side | tilt about 30° with a wedge or pillow behind the back, not a full 90° (weight off the hip bone); pillow between knees and ankles; lower leg straight, upper leg bent slightly forward; lower shoulder eased forward, ear not folded |
| On the front | only if tolerated and allowed; face turned and cushioned, checked often; pillow under the shins so the toes hang free; check knees, chest and pelvis |
| Sitting | limit time with the head raised; raise the knee section to stop sliding; feet supported, heels floated; check sacrum and sitting bones |

Automatic checks (what the overhead camera can measure):

| Check | Good | Flagged |
|---|---|---|
| Side tilt (side-lying only) | 20–40° | under 20° "add a wedge"; 40–60° "a bit far"; over 60° "too far" |
| Head of bed | 30° or lower | over 30° |
| Trunk twist, shoulder line vs hip line (back, front, sitting) | 20° or less | over 20° "line up shoulders and hips" |

Everything else in the steps (heels, pillows, sheets) can't be seen reliably from above and is shown as a reminder to check by hand.

## Wound types

Gemma is asked for one of: pressure injury, surgical wound, diabetic foot ulcer, venous leg ulcer, arterial ulcer, burn, laceration, abrasion, skin tear, other open wound. It also reports the stage (pressure injuries only), whether the skin is open, and exudate (none, light, moderate, heavy). A wound found over a pressure zone is added to the off-loading list.

## Tissue colours (HSV, OpenCV scale)

| Tissue | Rule |
|---|---|
| necrotic / eschar | brightness below 60 |
| slough | hue 18–35, saturation 90 or more, brightness 100 or more (saturated yellow; normal skin tones are excluded) |
| granulation | red hue, saturation 90 or more |
| epithelial | red hue, saturation 25–90, brightness 150 or more |

**Periwound redness:** Lab a\* of the rim just outside the wound minus that of skin further out; flagged above 8. Redness is harder to see on darker skin, so a low value does not rule out inflammation.

## PUSH 3.0

| Part | Score |
|---|---|
| Length × width (cm²) | 0 = none, 1 = under 0.3, 2 = 0.3–0.6, 3 = 0.7–1.0, 4 = 1.1–2.0, 5 = 2.1–3.0, 6 = 3.1–4.0, 7 = 4.1–8.0, 8 = 8.1–12.0, 9 = 12.1–24.0, 10 = over 24 |
| Exudate | none 0, light 1, moderate 2, heavy 3 |
| Tissue | most severe present: necrotic (5% or more) 4, slough (10% or more) 3, granulation (10% or more) 2, epithelial 1, closed 0 |

Total 0–17; lower is better. Needs `--px-per-cm`.

## Healing trend

A least-squares fit of area over time for each body site, as a percentage of the first area per week. Improving means −5%/week or better; deteriorating means +5%/week or worse; anything between is stalled. It needs two or more scans at least a day apart. A wound that isn't shrinking should be reassessed by a clinician.
