"""Derma bedside unit: parametric enclosure in a clean, Apple-like style.

Holds a Mac mini (M4) on its dock, an Arduino Uno, a GeeekPi 7" 1024x600 capacitive touch display
(with its dual speakers) and a camera behind the front. Optional: a dock on the roof for a TOPTRO TP2
upright mini projector (PROJECTOR_DOCK = True).

Design:
  - one flat front panel; the screen sits flush in it with an even 2 cm border
  - big rounded corners, plain sides, no screws on the outside: the front holds on with 8 magnets
    and lines up on 4 pins
  - perforated hole grids on the back and top for air; air comes in through the recessed base
  - a small camera dot centred above the screen
  - optional: the projector stands in a shallow dock on the roof, held by its own 1/4" tripod thread, with its
    cables going down through the roof; its head turns freely to aim at the bed

Writes hardware/stl/derma_body.stl and hardware/stl/derma_front_cover.stl.
Units are mm. X = width, Y = depth (0 = front face of the body, + towards the back), Z = height.

    pip install manifold3d numpy
    python hardware/enclosure.py
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold, OpType

# ============================== PARAMETERS ==============================
WALL = 3.0
CORNER_R = 22.0          # front-view corner radius of the whole unit
SEG = 64

# GeeekPi 7" capacitive touch display (measure yours: these are the listed sizes)
DISP_W, DISP_H = 169.0, 100.0      # glass / module outline
DISP_T = 12.0                      # module thickness incl. driver board and speakers
ACTIVE_W, ACTIVE_H = 154.2, 85.9   # viewable area
DISP_CLR = 0.5
BORDER = 20.0                      # even border around the screen (the "2 cm bezel")
LEDGE = 4.0                        # ledge behind the glass; stick the display on with VHB tape

# Mac mini M4 and the UGREEN Mac mini dock (with M.2 NVMe slot) under it
MM_W, MM_D, MM_H = 127.0, 127.0, 50.0
DOCK_W, DOCK_D = 128.0, 128.0      # UGREEN dock footprint, matches the Mac mini (measure yours)
DOCK_H = 26.0                      # UGREEN dock height (measure yours)
STACK_CLR = 1.0
RAIL_H = 4.0

PROJECTOR_DOCK = False             # True adds the projector dock to the roof
# Projector: TOPTRO TP2 upright mini projector, listed 3.54" x 5.31" x 7" (90 x 135 x 178 mm).
# At 178 mm tall it can't go inside without making the box too big for a printer bed, so it stands
# in a dock on the roof. The dock is square, so the projector fits either way round.
PROJ_A, PROJ_B = 90.0, 135.0       # projector footprint
DOCK_CLR = 1.5                     # clearance around the projector's base in the dock
DOCK_DEPTH = 5.0                   # how deep the dock is
TRIPOD_D = 7.0                     # hole for a 1/4"-20 screw into the projector's tripod thread
CAM_D = 8.0                        # camera dot (the lens sits right behind it)

# Arduino Uno
UNO_HOLES = [(13.97, 2.54), (15.24, 50.80), (66.04, 35.56), (66.04, 7.62)]
STAND_OD, STAND_ID, STAND_H = 7.0, 2.7, 6.0

# Front panel attachment
MAGNET_D, MAGNET_T = 8.0, 3.0      # 8 x 3 mm disc magnets, 8 pairs
PIN_D, PIN_L = 4.0, 4.0
RIM_T, RIM_D = 11.0, 14.0          # body front rim width and depth

# Base
FOOT = 6.0                         # recessed base height (gives the "floating" shadow line)
FOOT_INSET = 14.0
# ========================================================================

PAD = max(PROJ_A, PROJ_B) + 2 * DOCK_CLR          # square dock on the roof
STACK_W = max(MM_W, DOCK_W)
W = round(max(DISP_W + 2 * DISP_CLR + 2 * BORDER, PAD + 2 * 22.0 if PROJECTOR_DOCK else 0))
CX = W / 2
COVER_T = DISP_T + LEDGE                           # front panel thickness
MM_Y0 = 30.0
D = max(MM_Y0 + max(MM_D, DOCK_D) + 2 * STACK_CLR + 6.0, PAD + 2 * 10.0 if PROJECTOR_DOCK else 0)
DOCK_Z0 = WALL + RAIL_H
MM_Z0 = DOCK_Z0 + DOCK_H
MM_Z1 = MM_Z0 + MM_H
DISP_Z0 = BORDER                                   # screen sits BORDER above the bottom edge
DISP_Z1 = DISP_Z0 + DISP_H + 2 * DISP_CLR
DECK_Z = MM_Z1 + 9.0
UNO_TOP = DECK_Z + 3 + STAND_H + 20.0                # board + headers + wires
ROOF_T = DOCK_DEPTH + 3.0 if PROJECTOR_DOCK else WALL   # roof is thicker where the dock is
H = round(max(DISP_Z1 + BORDER, UNO_TOP + ROOF_T + 4.0))   # even 2 cm border above the screen too
CAM_Z = DISP_Z1 + BORDER / 2
CAM_X = CX
PAD_X0, PAD_Y0 = CX - PAD / 2, (D + RIM_D) / 2 - PAD / 2
UNO_X, UNO_Y = W - WALL - 62.0, D - WALL - 6.0

# magnet + pin positions on the rim face (x, z), shared by body and cover
MAGNETS = [(RIM_T / 2, 30.0), (RIM_T / 2, H - 30.0), (W - RIM_T / 2, 30.0), (W - RIM_T / 2, H - 30.0),
           (CX - 55, RIM_T / 2), (CX + 55, RIM_T / 2), (CX - 55, H - RIM_T / 2), (CX + 55, H - RIM_T / 2)]
PINS = [(RIM_T / 2, H / 2), (W - RIM_T / 2, H / 2), (CX, RIM_T / 2), (CX, H - RIM_T / 2)]


# ---------------------------------------------------------------------------
def box(x0, x1, y0, y1, z0, z1) -> Manifold:
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(x, y, r, z0, z1, seg=SEG) -> Manifold:
    return Manifold.cylinder(z1 - z0, r, r, seg).translate([x, y, z0])


def cyl_y(x, z, r, y0, y1, seg=SEG) -> Manifold:
    return Manifold.cylinder(y1 - y0, r, r, seg).rotate([-90, 0, 0]).translate([x, y0, z])


def rbox_y(x0, x1, y0, y1, z0, z1, r) -> Manifold:
    """Box with its edges along Y rounded (round corners seen from the front/back)."""
    r = min(r, (x1 - x0) / 2 - 1e-3, (z1 - z0) / 2 - 1e-3)
    return Manifold.batch_hull([cyl_y(x, z, r, y0, y1) for x in (x0 + r, x1 - r) for z in (z0 + r, z1 - r)])


def rbox_z(x0, x1, y0, y1, z0, z1, r) -> Manifold:
    """Box with its edges along Z rounded (round corners seen from above)."""
    r = min(r, (x1 - x0) / 2 - 1e-3, (y1 - y0) / 2 - 1e-3)
    return Manifold.batch_hull([cyl_z(x, y, r, z0, z1) for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)])


def union(parts) -> Manifold:
    return Manifold.batch_boolean(parts, OpType.Add)


def holes(parts) -> Manifold:
    """All cutters as one solid."""
    return Manifold.batch_boolean(parts, OpType.Add)


def hole_grid(a0, a1, b0, b1, d=4.0, pitch=7.0):
    """Centres of a staggered round-hole grid filling the rectangle [a0,a1] x [b0,b1]."""
    pts, row = [], 0
    b = b0 + d / 2
    while b <= b1 - d / 2:
        a = a0 + d / 2 + (pitch / 2 if row % 2 else 0)
        while a <= a1 - d / 2:
            pts.append((a, b))
            a += pitch
        b += pitch * 0.866
        row += 1
    return pts


def uno_point(bx, by):
    return UNO_X + by, UNO_Y - bx


STACK_X0 = CX - STACK_W / 2 - STACK_CLR
STACK_X1 = CX + STACK_W / 2 + STACK_CLR
STACK_Y1 = MM_Y0 + max(MM_D, DOCK_D) + 2 * STACK_CLR


# ---------------------------------------------------------------------------
def build_body() -> Manifold:
    outer = rbox_y(0, W, 0, D, 0, H, CORNER_R)
    inner = rbox_y(WALL, W - WALL, -1, D - WALL, WALL, H - WALL, CORNER_R - WALL)
    rim = outer - rbox_y(RIM_T, W - RIM_T, -1, RIM_D, RIM_T, H - RIM_T, CORNER_R - RIM_T)
    rim = rim - box(-1, W + 1, RIM_D, D + 1, -1, H + 1)
    parts = [outer - inner, rim]

    rails = [(STACK_X0 + 12, STACK_X0 + 22), (STACK_X1 - 22, STACK_X1 - 12)]
    parts += [box(a, b, MM_Y0, STACK_Y1, WALL - 0.5, DOCK_Z0) for a, b in rails]
    g = 5.0
    parts += [box(STACK_X0 - g, STACK_X0, MM_Y0, STACK_Y1, WALL - 0.5, DOCK_Z0 + 16),
              box(STACK_X1, STACK_X1 + g, MM_Y0, STACK_Y1, WALL - 0.5, DOCK_Z0 + 16),
              box(STACK_X0 - g, STACK_X1 + g, MM_Y0 - g, MM_Y0, WALL - 0.5, DOCK_Z0 + 8)]

    deck = box(WALL - 0.5, W - WALL + 0.5, 70.0, D - WALL + 0.5, DECK_Z, DECK_Z + 3)
    deck -= box(WALL + 8, WALL + 50, 80.0, 110.0, DECK_Z - 1, DECK_Z + 4)
    parts.append(deck)
    for bx, by in UNO_HOLES:
        x, y = uno_point(bx, by)
        parts.append(cyl_z(x, y, STAND_OD / 2, DECK_Z + 3, DECK_Z + 3 + STAND_H))

    # thicker roof under the projector dock
    if PROJECTOR_DOCK:
        parts.append(rbox_z(PAD_X0 - 6, PAD_X0 + PAD + 6, PAD_Y0 - 6, PAD_Y0 + PAD + 6, H - ROOF_T, H - 1, 12))

    # recessed base: hollow plinth with round intake holes around its sides
    foot = rbox_z(FOOT_INSET, W - FOOT_INSET, FOOT_INSET, D - FOOT_INSET, -FOOT, 0.5, 12)
    foot -= rbox_z(FOOT_INSET + WALL, W - FOOT_INSET - WALL, FOOT_INSET + WALL, D - FOOT_INSET - WALL,
                   -FOOT + WALL, 1, 9)
    parts.append(foot)
    body = union(parts)

    cuts = []
    # floor intake slots under the stack (inside the plinth, not visible)
    x = STACK_X0 + 6
    while x + 5 <= STACK_X1 - 6:
        if not any(x < b and x + 5 > a for a, b in rails):
            cuts.append(box(x, x + 5, MM_Y0 + 10, STACK_Y1 - 10, -1, WALL + 0.2))
        x += 10
    # plinth intake holes, all around its sides
    cz = -FOOT / 2 + WALL / 2 - 0.5
    for xx, _ in hole_grid(FOOT_INSET + 18, W - FOOT_INSET - 18, 0, 3.0, d=2.6, pitch=6.0):
        cuts += [cyl_y(xx, cz, 1.0, FOOT_INSET - 1, FOOT_INSET + WALL + 1, 16),
                 cyl_y(xx, cz, 1.0, D - FOOT_INSET - WALL - 1, D - FOOT_INSET + 1, 16)]
    # back: rounded port windows + perforated grid
    yb0, yb1 = D - WALL - 1, D + 1
    windows = [(CX - 55, CX + 55, DOCK_Z0 + 3, DOCK_Z0 + DOCK_H - 3),                       # dock
               (CX - 58, CX + 58, MM_Z0 + 4, MM_Z0 + 38),                                   # Mac mini
               (UNO_X - 2, W - WALL - 8, DECK_Z + 3 + STAND_H, DECK_Z + 3 + STAND_H + 18)]  # Arduino
    cuts += [rbox_y(a, b, yb0, yb1, c, d, 4) for a, b, c, d in windows]
    grid = hole_grid(24.0, UNO_X - 10, DECK_Z + 3, H - 22.0)
    cuts += [cyl_y(a, b, 2.0, yb0, yb1, 16) for a, b in grid]
    if PROJECTOR_DOCK:
        # roof: the projector dock (shallow rounded pocket), tripod screw hole, cable hole, slim vent strips
        cuts.append(rbox_z(PAD_X0, PAD_X0 + PAD, PAD_Y0, PAD_Y0 + PAD, H - DOCK_DEPTH, H + 1, 10))
        cuts.append(cyl_z(CX, PAD_Y0 + PAD / 2, TRIPOD_D / 2, H - ROOF_T - 1, H + 1, 32))
        cuts.append(rbox_z(CX - 28, CX + 28, PAD_Y0 + PAD - 34, PAD_Y0 + PAD - 12, H - ROOF_T - 1, H + 1, 8))
        strips = ((24.0, PAD_X0 - 10), (PAD_X0 + PAD + 10, W - 24.0))
    else:
        # roof: perforated grid over the back two thirds (exhaust)
        strips = ((28.0, W - 28.0),)
    for x0, x1 in strips:
        if x1 - x0 > 8:
            cuts += [cyl_z(a, b, 2.0, H - WALL - 1, H + 1, 16) for a, b in hole_grid(x0, x1, 40.0, D - 22.0)]
    # magnets and alignment holes in the rim face
    cuts += [cyl_y(x, z, MAGNET_D / 2 + 0.15, -1, MAGNET_T + 0.2) for x, z in MAGNETS]
    cuts += [cyl_y(x, z, PIN_D / 2 + 0.25, -1, PIN_L + 1) for x, z in PINS]
    for bx, by in UNO_HOLES:
        x, y = uno_point(bx, by)
        cuts.append(cyl_z(x, y, STAND_ID / 2, DECK_Z - 1, DECK_Z + 3 + STAND_H + 1, 24))
    return body - holes(cuts)


def build_cover() -> Manifold:
    """Front panel in the body frame: Y from -COVER_T (front face) to 0 (against the body)."""
    y0 = -COVER_T
    plate = rbox_y(0, W, y0, 0, 0, H, CORNER_R)
    sx0, sx1 = CX - DISP_W / 2 - DISP_CLR, CX + DISP_W / 2 + DISP_CLR
    cuts = [
        box(sx0, sx1, y0 - 1, y0 + DISP_T, DISP_Z0, DISP_Z1),                                # screen recess, flush
        box(sx0 + LEDGE, sx1 - LEDGE, y0 - 1, 1, DISP_Z0 + LEDGE, DISP_Z1 - LEDGE),            # cables through the ledge
        cyl_y(CAM_X, CAM_Z, CAM_D / 2, y0 - 1, 1, 32),
        cyl_y(CAM_X, CAM_Z, 9.0, y0 + 2.0, 1, 32),                                            # camera lens pocket
    ]
    cuts += [cyl_y(x, z, MAGNET_D / 2 + 0.15, -MAGNET_T - 0.2, 1) for x, z in MAGNETS]
    cover = plate - holes(cuts)
    # alignment pins on the back
    cover += union([cyl_y(x, z, PIN_D / 2, -0.5, PIN_L) for x, z in PINS])
    return cover


# ---------------------------------------------------------------------------
def write_stl(m: Manifold, path: Path, name: str) -> None:
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with path.open("wb") as f:
        f.write(name.encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        f.write(rec.tobytes())


def print_ready(m: Manifold, angle: float) -> Manifold:
    m = m.rotate([angle, 0, 0])
    lo = np.asarray(m.bounding_box()[:3])
    return m.translate([-lo[0], -lo[1], -lo[2]])


def main():
    out = Path(__file__).resolve().parent / "stl"
    body, cover = build_body(), build_cover()
    for m, name in ((body, "body"), (cover, "cover")):
        if m.status().name != "NoError" or m.is_empty():
            raise SystemExit(f"{name}: invalid mesh ({m.status()})")
    write_stl(print_ready(body, -90), out / "derma_body.stl", "derma_body")       # back on the bed, front up
    write_stl(print_ready(cover, 90), out / "derma_front_cover.stl", "derma_front_cover")  # front face on the bed
    print(f"Outside size {W:.0f} x {D + COVER_T:.0f} x {H + FOOT:.0f} mm (W x D x H, with front and base)")
    for m, name in ((body, "derma_body.stl"), (cover, "derma_front_cover.stl")):
        bb = np.asarray(m.bounding_box())
        size = bb[3:] - bb[:3]
        print(f"{name:24s} {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm  {m.num_tri():6d} triangles  "
              f"~{m.volume() / 1000 * 1.24:4.0f} g PLA if solid")


if __name__ == "__main__":
    main()
