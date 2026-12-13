# Derma bedside unit enclosure

![front](renders/front.png)

| | |
|---|---|
| ![straight](renders/straight.png) | ![exploded](renders/exploded.png) |
| ![back](renders/back.png) | |

210 × 182 × 147 mm. One flat front with the screen flush in it and an even 2 cm border, large rounded corners, plain sides and no screws on the outside. The front holds on with 8 magnets and lines up on 4 pins. Air comes in through the recessed base and leaves through the hole grids on the back and top.

The projector is left off for now. Setting `PROJECTOR_DOCK = True` in `enclosure.py` adds a dock on the roof for the TOPTRO TP2 (90 × 135 × 178 mm), held by a 1/4"-20 screw into its tripod thread.

## Print

| File | Size (mm) | Orientation |
|---|---|---|
| `stl/derma_body.stl` | 210 × 166 × 147 | back on the bed, open front facing up |
| `stl/derma_front_cover.stl` | 210 × 20 × 141 | front face on the bed (smoothest finish) |

PLA or PETG, 0.2 mm layers, 3 walls, 15 % infill. Supports only under the Arduino standoffs. For a cleaner look, sand and spray the front with filler primer, then satin white or silver.

## Parts

- GeeekPi 7" 1024×600 capacitive touch display (169 × 100 mm, sits flush; fix it to the 4 mm ledge with VHB tape)
- Mac mini (M4) on the UGREEN Mac mini dock with the M.2 NVMe SSD slot
- Arduino Uno (M3 screws into the standoffs)
- Webcam lens behind the 8 mm camera dot above the screen
- 16 × disc magnets 8 × 3 mm (8 in the body rim, 8 in the front, check the poles before gluing)

## Measure before printing

The numbers at the top of `enclosure.py` come from listings. Check them against your parts:

- `DISP_W`, `DISP_H`, `DISP_T`: display outline and thickness (169 × 100 × 12 mm)
- `DOCK_W`, `DOCK_D`, `DOCK_H`: the UGREEN dock's footprint and height (128 × 128 × 26 mm)

Rebuild after changing them:

```bash
pip install manifold3d numpy
python hardware/enclosure.py
```
