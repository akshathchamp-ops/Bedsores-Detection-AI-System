import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_landmarks(points: dict, default_vis=0.95):
    """Build a (33, 4) landmark array; unspecified points are invisible."""
    lm = np.zeros((33, 4), np.float32)
    for i, v in points.items():
        x, y, *rest = v
        z = rest[0] if len(rest) > 0 else 0.0
        vis = rest[1] if len(rest) > 1 else default_vis
        lm[i] = (x, y, z, vis)
    return lm


def body(view="front", lying=True, sh_half=0.12, face_vis=0.95, z_left=0.0, z_right=0.0, sit=False):
    """Synthetic body, head at the top of the image, viewed from above (overhead camera).

    view='front': patient's right side appears on image left (facing the camera).
    view='back': mirrored.
    """
    s = 1 if view == "front" else -1
    cx = 0.5
    pts = {
        0: (cx, 0.12, 0, face_vis), 2: (cx + s * 0.02, 0.10, 0, face_vis), 5: (cx - s * 0.02, 0.10, 0, face_vis),
        7: (cx + s * 0.05, 0.12), 8: (cx - s * 0.05, 0.12),
        11: (cx + s * sh_half, 0.25, z_left), 12: (cx - s * sh_half, 0.25, z_right),
        13: (cx + s * (sh_half + 0.03), 0.38), 14: (cx - s * (sh_half + 0.03), 0.38),
        23: (cx + s * sh_half * 0.7, 0.55, z_left), 24: (cx - s * sh_half * 0.7, 0.55, z_right),
    }
    if sit:  # thighs come back toward the camera/up the image: trunk-thigh angle ~ 90 deg
        pts.update({25: (cx + s * 0.06 + 0.25, 0.56), 26: (cx - s * 0.06 + 0.25, 0.56)})
    else:
        pts.update({25: (cx + s * 0.06, 0.75), 26: (cx - s * 0.06, 0.75),
                    27: (cx + s * 0.06, 0.92), 28: (cx - s * 0.06, 0.92),
                    29: (cx + s * 0.06, 0.95), 30: (cx - s * 0.06, 0.95),
                    31: (cx + s * 0.07, 0.97), 32: (cx - s * 0.07, 0.97)})
    return make_landmarks(pts)


@pytest.fixture
def clock():
    class Clock:
        t = 1000.0

        def __call__(self):
            return self.t
    return Clock()
