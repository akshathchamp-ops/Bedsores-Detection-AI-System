"""Correct lying positions for bedsore prevention, with automatic checks where the camera can measure.

Based on the NPIAP/EPUAP 2019 international guideline on positioning. Each posture
has a short step list for the projector and the monitor. check_position() grades
what the overhead camera can actually see (side tilt, head-of-bed angle, trunk
twist); everything else is shown as a reminder to check by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .posture import (L_HIP, L_SH, LEFT, PRONE, R_HIP, R_SH, RIGHT, SITTING, SUPINE, VIS)

TILT_GOOD = (20.0, 40.0)   # target about 30 degrees
TILT_MAX = 60.0            # beyond this the trochanter carries the weight
HOB_MAX = 30.0             # head of bed
TWIST_MAX = 20.0           # shoulder line vs hip line, degrees

STEPS = {
    SUPINE: [
        "Head of bed 30 deg or lower",
        "Float heels: pillow under calves, heels off the mattress",
        "Knees slightly bent (5-10 deg)",
        "Shoulders and hips in line, arms supported",
        "Nothing under the sacrum; no creased sheets",
    ],
    LEFT: [
        "Tilt about 30 deg onto the left side, wedge or pillow behind the back",
        "Not a full 90 deg: keep weight off the left hip bone",
        "Pillow between knees and between ankles",
        "Lower leg straight, upper leg bent slightly forward",
        "Left shoulder eased forward; ear not folded",
    ],
    RIGHT: [
        "Tilt about 30 deg onto the right side, wedge or pillow behind the back",
        "Not a full 90 deg: keep weight off the right hip bone",
        "Pillow between knees and between ankles",
        "Lower leg straight, upper leg bent slightly forward",
        "Right shoulder eased forward; ear not folded",
    ],
    PRONE: [
        "Only if tolerated and allowed",
        "Face turned, cushioned forehead/cheek; check face often",
        "Pillow under shins so toes hang free",
        "Check knees, chest and pelvis for redness",
    ],
    SITTING: [
        "Limit time with head raised; lower to 30 deg when allowed",
        "Raise the knee section so the patient does not slide down",
        "Feet supported, heels floated",
        "Check sacrum and sitting bones for redness",
    ],
}


@dataclass
class Check:
    ok: bool
    text: str


def trunk_twist(lm: np.ndarray | None, aspect: float = 1.0) -> float | None:
    """Angle in degrees between the shoulder line and the hip line (0 = aligned)."""
    if lm is None:
        return None
    lm = np.asarray(lm, np.float64)
    if min(lm[[L_SH, R_SH, L_HIP, R_HIP], 3]) < VIS:
        return None
    sh = (lm[L_SH, :2] - lm[R_SH, :2]) * [aspect, 1]
    hp = (lm[L_HIP, :2] - lm[R_HIP, :2]) * [aspect, 1]
    if np.linalg.norm(sh) < 1e-6 or np.linalg.norm(hp) < 1e-6:
        return None
    cos = np.dot(sh, hp) / (np.linalg.norm(sh) * np.linalg.norm(hp))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def check_position(posture: str, geom: dict, twist: float | None = None) -> list[Check]:
    """Automatic checks of the current position. Only what the camera measures."""
    out: list[Check] = []
    tilt, hob = geom.get("tilt_deg"), geom.get("head_of_bed_deg")
    if posture in (LEFT, RIGHT) and tilt is not None:
        lo, hi = TILT_GOOD
        if tilt > TILT_MAX:
            out.append(Check(False, f"Tilt {tilt:.0f} deg: too far, ease back toward 30 deg"))
        elif tilt > hi:
            out.append(Check(False, f"Tilt {tilt:.0f} deg: a bit far, aim for 30 deg"))
        elif tilt < lo:
            out.append(Check(False, f"Tilt {tilt:.0f} deg: add a wedge to reach about 30 deg"))
        else:
            out.append(Check(True, f"Tilt {tilt:.0f} deg: good (about 30)"))
    if hob is not None and posture != PRONE:
        out.append(Check(hob <= HOB_MAX, f"Head of bed ~{hob:.0f} deg" + ("" if hob <= HOB_MAX else ": lower to 30 or less")))
    if twist is not None and posture in (SUPINE, SITTING, PRONE):
        out.append(Check(twist <= TWIST_MAX, f"Trunk twist {twist:.0f} deg" +
                         ("" if twist <= TWIST_MAX else ": line up shoulders and hips")))
    return out


def guide_for(posture: str) -> list[str]:
    return STEPS.get(posture, [])
