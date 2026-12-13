"""Derma bedside unit: parametric enclosure for a Mac mini (M4) on its dock, an Arduino Uno,
a 7" display with a 2 cm bezel, and a front projection opening.

Writes two STLs to hardware/stl/:
    derma_body.stl         open-front box: dock + Mac mini bay, Arduino deck, top bay for projector/camera
    derma_front_cover.stl  front panel: display pocket with a raised frame, projection hole, camera hole,
                           dock port slot, screw holes

Units are mm. X = width (0 = left), Y = depth (0 = front face, +Y = back), Z = height (0 = bottom).
Measure your own parts and change the PARAMETERS block, then run:
    pip install manifold3d numpy
    python hardware/enclosure.py
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold

# ============================== PARAMETERS ==============================
WALL = 3.0             # wall thickness
CORNER_R = 8.0         # rounded vertical edges of the box
SEG = 48               # circle smoothness

# Mac mini M4 and the dock it sits on (dock = same footprint, under the Mac mini)
MM_W, MM_D, MM_H = 127.0, 127.0, 50.0
DOCK_W, DOCK_D, DOCK_H = 127.0, 127.0, 26.0     # measure your dock
STACK_CLR = 1.0                                  # clearance around the stack
RAIL_H = 4.0                                     # rails lift the dock for air under it

# 7" display: 16:9 active area plus the 2 cm bezel on every side
ACTIVE_W, ACTIVE_H = 154.2, 86.6
BEZEL = 20.0
DISP_W, DISP_H = ACTIVE_W + 2 * BEZEL, ACTIVE_H + 2 * BEZEL   # 194.2 x 126.6 module
DISP_T = 10.0          # module thickness (measure yours)
DISP_CLR = 0.6         # slip fit in the pocket
LIP = 3.0              # front lip that holds the module in; the display's own bezel shows
POP = 2.5              # raised frame around the display, proud of the front face
POP_W = 6.0            # width of that frame

# Openings in the front
PROJ_D = 42.0          # projection hole (projector lens)
CAM_D = 22.0           # camera hole
DOCK_SLOT_W, DOCK_SLOT_H = 100.0, 18.0          # dock front ports

# Arduino Uno
UNO_HOLES = [(13.97, 2.54), (15.24, 50.80), (66.04, 35.56), (66.04, 7.62)]
STAND_OD, STAND_ID, STAND_H = 7.0, 2.7, 6.0

# Screws (M3): clearance in the cover, self-tapping pilot in the body rim
SCREW_CLR, SCREW_PILOT = 3.4, 2.5
COVER_PLATE = 3.0      # front plate thickness in front of the display
RIM_T, RIM_D = 10.0, 14.0   # body front rim: width and depth

# Overall size (derived from the display, so the front is bigger than the screen)
MARGIN = 16.0
W = round(DISP_W + 2 * DISP_CLR + 2 * MARGIN)    # 228
CX = W / 2
MM_Y0 = 30.0                                     # front of the Mac mini stack
D = MM_Y0 + MM_D + 2 * STACK_CLR + 6.0           # back wall right behind the Mac mini ports
DOCK_Z0 = WALL + RAIL_H
MM_Z0 = DOCK_Z0 + DOCK_H
MM_Z1 = MM_Z0 + MM_H
DISP_Z0 = 40.0                                   # bottom of the display module
DISP_Z1 = DISP_Z0 + DISP_H
DECK_Z = MM_Z1 + 9.0                             # Arduino deck, above the Mac mini
TOP_SHELF_Z = DISP_Z1 + 2.0                      # projector / camera shelf
LENS_Z = TOP_SHELF_Z + 3 + 22.0                  # lens centre height
H = round(LENS_Z + PROJ_D / 2 + 14.0)
PROJ_X, CAM_X = CX - 32.0, CX + 42.0
COVER_T = COVER_PLATE + DISP_T
# ========================================================================


def box(x0, x1, y0, y1, z0, z1) -> Manifold:
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(x, y, r, z0, z1) -> Manifold:
    return Manifold.cylinder(z1 - z0, r, r, SEG).translate([x, y, z0])


def cyl_y(x, z, r, y0, y1) -> Manifold:
    # cylinder along +Y
    return Manifold.cylinder(y1 - y0, r, r, SEG).rotate([-90, 0, 0]).translate([x, y0, z])


def rounded_box(x0, x1, y0, y1, z0, z1, r) -> Manifold:
    """Box with rounded vertical edges (seen from the front, the corners are round)."""
    pts = [cyl_y(x, z, r, y0, y1) for x in (x0 + r, x1 - r) for z in (z0 + r, z1 - r)]
    return Manifold.batch_hull(pts)


def _sum(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def slots(a, b, w=6.0, pitch=11.0, skip=()):
    out, x = [], a
    while x + w <= b:
        if not any(x < s1 and x + w > s0 for s0, s1 in skip):
            out.append((x, x + w))
        x += pitch
    return out


SCREWS = [(RIM_T / 2, 12.0), (RIM_T / 2, H / 2), (RIM_T / 2, H - 12.0),
          (W - RIM_T / 2, 12.0), (W - RIM_T / 2, H / 2), (W - RIM_T / 2, H - 12.0),
          (CX - 60, RIM_T / 2), (CX + 60, RIM_T / 2), (CX - 60, H - RIM_T / 2), (CX + 60, H - RIM_T / 2)]

STACK_X0 = CX - MM_W / 2 - STACK_CLR
STACK_X1 = CX + MM_W / 2 + STACK_CLR
STACK_Y1 = MM_Y0 + MM_D + 2 * STACK_CLR
UNO_X, UNO_Y = W - WALL - 62.0, D - WALL - 6.0     # board corner; USB and power face the back wall


def uno_point(bx, by):
    return UNO_X + by, UNO_Y - bx


def build_body() -> Manifold:
    shell = rounded_box(0, W, 0, D, 0, H, CORNER_R) - box(WALL, W - WALL, -1, D - WALL, WALL, H - WALL)
    rim = box(0, W, 0, RIM_D, 0, H) - box(RIM_T, W - RIM_T, -1, RIM_D + 1, RIM_T, H - RIM_T)
    rim = rim ^ rounded_box(0, W, 0, D, 0, H, CORNER_R)
    parts = [shell, rim]

    # dock + Mac mini cradle: rails under the dock, low guides around it
    rails = [(STACK_X0 + 12, STACK_X0 + 22), (STACK_X1 - 22, STACK_X1 - 12)]
    parts += [box(a, b, MM_Y0, STACK_Y1, WALL, DOCK_Z0) for a, b in rails]
    g = 5.0
    parts += [box(STACK_X0 - g, STACK_X0, MM_Y0, STACK_Y1, WALL, DOCK_Z0 + 16),
              box(STACK_X1, STACK_X1 + g, MM_Y0, STACK_Y1, WALL, DOCK_Z0 + 16),
              box(STACK_X0 - g, STACK_X1 + g, MM_Y0 - g, MM_Y0, WALL, DOCK_Z0 + 8)]

    # Arduino deck over the back half, with standoffs
    deck = box(WALL, W - WALL, 70.0, D - WALL, DECK_Z, DECK_Z + 3)
    deck -= box(WALL + 8, WALL + 50, 80.0, 110.0, DECK_Z - 1, DECK_Z + 4)       # cable pass-through
    parts.append(deck)
    for bx, by in UNO_HOLES:
        x, y = uno_point(bx, by)
        parts.append(cyl_z(x, y, STAND_OD / 2, DECK_Z + 3, DECK_Z + 3 + STAND_H))

    # top bay shelf for the projector and camera, behind the front openings
    parts.append(box(WALL, W - WALL, RIM_D, 120.0, TOP_SHELF_Z, TOP_SHELF_Z + 3))
    parts.append(box(WALL, W - WALL, RIM_D, RIM_D + 3, TOP_SHELF_Z + 3, TOP_SHELF_Z + 8))   # front stop lip

    body = _sum(parts)

    cuts = []
    # floor vents under the stack
    cuts += [box(a, b, MM_Y0 + 8, STACK_Y1 - 8, -1, WALL + 1)
             for a, b in slots(STACK_X0 + 4, STACK_X1 - 4, skip=rails)]
    # top vents
    cuts += [box(a, b, 25.0, D - 20, H - WALL - 1, H + 1) for a, b in slots(30.0, W - 30.0)]
    # side vents: low (stack) and high (projector bay)
    for x0, x1 in ((-1, WALL + 1), (W - WALL - 1, W + 1)):
        cuts += [box(x0, x1, a, b, DOCK_Z0 + 6, MM_Z1 - 6) for a, b in slots(35.0, D - 15.0)]
        cuts += [box(x0, x1, a, b, TOP_SHELF_Z + 10, H - 16) for a, b in slots(25.0, D - 15.0)]
    # back wall: dock window, Mac mini port window, Arduino window, vents
    yb0, yb1 = D - WALL - 1, D + 1
    cuts += [box(CX - 55, CX + 55, yb0, yb1, DOCK_Z0 + 3, DOCK_Z0 + DOCK_H - 3),
             box(CX - 58, CX + 58, yb0, yb1, MM_Z0 + 4, MM_Z0 + 40),
             box(UNO_X - 4, W - WALL - 4, yb0, yb1, DECK_Z + 3 + STAND_H, DECK_Z + 3 + STAND_H + 18)]
    cuts += [box(a, b, yb0, yb1, DECK_Z + 34, H - 16) for a, b in slots(25.0, W - 25.0)]
    # screw pilots in the front rim, Uno screw holes in the standoffs
    cuts += [cyl_y(x, z, SCREW_PILOT / 2, -1, RIM_D - 2) for x, z in SCREWS]
    for bx, by in UNO_HOLES:
        x, y = uno_point(bx, by)
        cuts.append(cyl_z(x, y, STAND_ID / 2, DECK_Z - 1, DECK_Z + 3 + STAND_H + 1))
    return body - _sum(cuts)


def build_cover() -> Manifold:
    """Front panel, in the body's frame: Y from -COVER_T (outside) to 0 (against the body)."""
    y0 = -COVER_T
    plate = rounded_box(0, W, y0, 0, 0, H, CORNER_R)
    pw0, pw1 = CX - DISP_W / 2 - DISP_CLR, CX + DISP_W / 2 + DISP_CLR
    pz0, pz1 = DISP_Z0 - DISP_CLR, DISP_Z1 + DISP_CLR
    # raised frame around the display opening, so the screen "pops"
    frame = box(pw0 + LIP - POP_W, pw1 - LIP + POP_W, y0 - POP, y0, pz0 + LIP - POP_W, pz1 - LIP + POP_W)
    # raised rings around the projection and camera holes
    rings = [cyl_y(PROJ_X, LENS_Z, PROJ_D / 2 + 4, y0 - POP, y0),
             cyl_y(CAM_X, LENS_Z, CAM_D / 2 + 3, y0 - POP, y0)]
    cover = _sum([plate, frame] + rings)
    cuts = [
        box(pw0, pw1, y0 + COVER_PLATE, 1, pz0, pz1),                                # display pocket
        box(pw0 + LIP, pw1 - LIP, y0 - POP - 1, 1, pz0 + LIP, pz1 - LIP),            # viewing opening
        cyl_y(PROJ_X, LENS_Z, PROJ_D / 2, y0 - POP - 1, 1),
        cyl_y(CAM_X, LENS_Z, CAM_D / 2, y0 - POP - 1, 1),
        box(CX - DOCK_SLOT_W / 2, CX + DOCK_SLOT_W / 2, y0 - 1, 1,
            DOCK_Z0 + 4, DOCK_Z0 + 4 + DOCK_SLOT_H),                                 # dock front ports
    ]
    cuts += [cyl_y(x, z, SCREW_CLR / 2, y0 - 1, 1) for x, z in SCREWS]
    cuts += [cyl_y(x, z, 3.2, y0 - 1, y0 + 1.8) for x, z in SCREWS]                 # screw head recess
    cover -= _sum(cuts)
    # clips that hold the display in the pocket before the cover goes on
    for z in (DISP_Z0 + DISP_H / 2 - 10,):
        cover += box(pw0, pw0 + 2.0, -1.0, 0, z, z + 20) + box(pw1 - 2.0, pw1, -1.0, 0, z, z + 20)
    return cover


def write_stl(m: Manifold, path: Path, name: str) -> None:
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(name.encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, tri
        f.write(rec.tobytes())


def print_ready(m: Manifold) -> Manifold:
    """Back side down on the bed (body: open front facing up; cover: outside facing up)."""
    m = m.rotate([-90, 0, 0])
    lo = np.asarray(m.bounding_box()[:3])
    return m.translate([-lo[0], -lo[1], -lo[2]])


def main():
    out = Path(__file__).resolve().parent / "stl"
    body, cover = build_body(), build_cover()
    for m, name in ((body, "body"), (cover, "cover")):
        if m.status().name != "NoError" or m.is_empty():
            raise SystemExit(f"{name}: invalid mesh ({m.status()})")
    write_stl(print_ready(body), out / "derma_body.stl", "derma_body")
    write_stl(print_ready(cover), out / "derma_front_cover.stl", "derma_front_cover")
    print(f"Outside size {W:.0f} x {D + COVER_T:.0f} x {H:.0f} mm (W x D x H, with cover)")
    for m, name in ((body, "derma_body.stl"), (cover, "derma_front_cover.stl")):
        bb = np.asarray(m.bounding_box())
        size = bb[3:] - bb[:3]
        print(f"{name:24s} {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm  "
              f"{m.num_tri():6d} triangles  {m.volume() / 1000:6.0f} cm3  ~{m.volume() / 1000 * 1.24:4.0f} g PLA (solid)")
    return body, cover


if __name__ == "__main__":
    main()
