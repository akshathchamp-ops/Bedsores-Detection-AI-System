# Derma bedside unit enclosure

![front](renders/front.png)

| | |
|---|---|
| ![straight](renders/straight.png) | ![exploded](renders/exploded.png) |
| ![back](renders/back.png) | |

Box 210 × 181 × 147 mm; about 32 cm tall with the projector standing on it. One flat front with the screen flush in it and an even 2 cm border, large rounded corners, plain sides and no screws on the outside. The front holds on with 8 magnets and lines up on 4 pins. Air comes in through the recessed base and leaves through the hole grids on the back and top.

The TOPTRO TP2 projector (90 × 135 × 178 mm) is too tall to go inside without making the box bigger than most printer beds, so it stands in a shallow dock on the roof. A 1/4"-20 screw from inside goes up into its tripod thread to hold it. Its cables go down through the slot at the back of the dock, and the head turns freely to aim at the bed. The dock is square, so the projector fits either way round.

## Print

| File | Size (mm) | Orientation |
|---|---|---|
| `stl/derma_body.stl` | 210 × 165 × 147 | back on the bed, open front facing up |
| `stl/derma_front_cover.stl` | 210 × 20 × 141 | front face on the bed (smoothest finish) |

PLA or PETG, 0.2 mm layers, 3 walls, 15 % infill. Supports only under the Arduino standoffs. For a cleaner look, sand and spray the front with filler primer, then satin white or silver.

## Parts

- GeeekPi 7" 1024×600 capacitive touch display (169 × 100 mm, sits flush; fix it to the 4 mm ledge with VHB tape)
- Mac mini (M4) on its dock
- Arduino Uno (M3 screws into the standoffs)
- TOPTRO TP2 mini projector in the roof dock, plus one 1/4"-20 × 10 mm screw (a camera tripod screw)
- Webcam lens behind the 8 mm camera dot above the screen
- 16 × disc magnets 8 × 3 mm (8 in the body rim, 8 in the front, check the poles before gluing)

## Measure before printing

The numbers at the top of `enclosure.py` come from listings. Check them against your parts:

- `DISP_W`, `DISP_H`, `DISP_T`: display outline and thickness (169 × 100 × 12 mm)
- `DOCK_H`: dock height under the Mac mini (26 mm)
- `PROJ_A`, `PROJ_B`: the projector's footprint (90 × 135 mm)

Rebuild after changing them:

```bash
pip install manifold3d numpy
python hardware/enclosure.py
```
