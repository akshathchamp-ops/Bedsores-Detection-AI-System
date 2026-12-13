# Derma bedside unit enclosure

![front](renders/front.png)

| | |
|---|---|
| ![exploded](renders/exploded.png) | ![back](renders/back.png) |

Two parts to print, both in `stl/`:

| File | Size (mm) | Print it |
|---|---|---|
| `derma_body.stl` | 227 × 165 × 229 | back wall on the bed, open front facing up |
| `derma_front_cover.stl` | 227 × 16 × 229 | flat, outside face up |

Both fit a 256 mm bed (Bambu X1/P1, Prusa XL, etc.). PLA or PETG, 0.2 mm layers, 3 walls, 15 % infill. Supports only under the Arduino standoffs.

## What goes inside

- **Bottom:** the dock, with the Mac mini (M4) on top of it. Rails lift the dock for air, low guides hold the stack in place. Back windows for the Mac mini ports and the dock cable, a front slot for the dock's front ports.
- **Middle:** Arduino Uno on a deck with M3 standoffs; USB and power face the back window.
- **Top:** shelf for the projector and camera, behind the projection hole (42 mm) and camera hole (22 mm).
- **Front cover:** pocket for the 7" display with its 2 cm bezel (194 × 127 mm module), a 3 mm lip in front, and a raised frame so the screen stands out.
- Vents on the floor, top, sides and back. 10 M3 screws hold the cover to the body.

## Measure before printing

Open `enclosure.py` and check the numbers at the top against your parts:

- `DOCK_H`: height of the dock under the Mac mini (set to 26 mm)
- `DISP_T`: thickness of the display module (set to 10 mm)
- `PROJ_D`, `CAM_D`: lens hole sizes
- `ACTIVE_W`, `ACTIVE_H`, `BEZEL`: display size

Then rebuild:

```bash
pip install manifold3d numpy
python hardware/enclosure.py
```
