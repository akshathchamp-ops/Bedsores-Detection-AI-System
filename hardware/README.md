# Derma bedside unit enclosure

![front](renders/front.png)

| | |
|---|---|
| ![straight](renders/straight.png) | ![exploded](renders/exploded.png) |
| ![back](renders/back.png) | |

210 × 181 × 200 mm. One flat front with the screen flush in it and an even 2 cm border, large rounded corners, plain sides and no screws on the outside. The front holds on with 8 magnets and lines up on 4 pins. Air comes in through the recessed base and leaves through the hole grids on the back and top.

## Print

| File | Size (mm) | Orientation |
|---|---|---|
| `stl/derma_body.stl` | 210 × 165 × 200 | back on the bed, open front facing up |
| `stl/derma_front_cover.stl` | 210 × 20 × 194 | front face on the bed (smoothest finish) |

PLA or PETG, 0.2 mm layers, 3 walls, 15 % infill. Supports only under the Arduino standoffs. For a cleaner look, sand and spray the front with filler primer, then satin white or silver.

## Parts

- GeeekPi 7" 1024×600 capacitive touch display (169 × 100 mm, sits flush; fix it to the 4 mm ledge with VHB tape)
- Mac mini (M4) on its dock
- Arduino Uno (M3 screws into the standoffs)
- Small projector on the top shelf, lens behind the 42 mm window; webcam lens behind the 8 mm camera dot
- 16 × disc magnets 8 × 3 mm (8 in the body rim, 8 in the front, check the poles before gluing)

## Measure before printing

The numbers at the top of `enclosure.py` come from listings. Check them against your parts:

- `DISP_W`, `DISP_H`, `DISP_T`: display outline and thickness (169 × 100 × 12 mm)
- `DOCK_H`: dock height under the Mac mini (26 mm)
- `PROJ_D`: projection window (42 mm), and the projector's lens height above its base (22 mm in `LENS_Z`)

Rebuild after changing them:

```bash
pip install manifold3d numpy
python hardware/enclosure.py
```
