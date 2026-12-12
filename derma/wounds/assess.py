"""Wound bed assessment from an outline: tissue composition, periwound redness, PUSH score.

Tissue colours follow the red-yellow-black wound bed scheme:
  granulation  beefy red          healthy healing tissue
  epithelial   pale pink          new skin closing the wound
  slough       yellow / cream     devitalised tissue that slows healing
  necrotic     black / dark brown eschar, needs clinical review
Colour rules are approximate and lighting-dependent; use a colour card and
fixed lighting for measurements you compare over time. Redness (erythema) is
harder to see on darker skin, so a low erythema index does not rule it out.
"""

from __future__ import annotations

import cv2
import numpy as np

TISSUES = ("granulation", "epithelial", "slough", "necrotic", "other")
TISSUE_BGR = {"granulation": (40, 40, 220), "epithelial": (190, 170, 255), "slough": (60, 220, 240),
              "necrotic": (30, 30, 30), "other": (150, 150, 150)}


def _mask(shape, poly) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(poly).astype(np.int32)], 255)
    return m


def tissue_map(bgr: np.ndarray) -> np.ndarray:
    """Per-pixel tissue index into TISSUES."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    reddish = (h <= 10) | (h >= 165)
    out = np.full(h.shape, TISSUES.index("other"), np.uint8)
    out[reddish & (s >= 25) & (s < 90) & (v >= 150)] = TISSUES.index("epithelial")
    out[reddish & (s >= 90) & (v >= 60)] = TISSUES.index("granulation")
    # slough is a saturated yellow; normal skin tones (hue ~5-20, lower saturation) stay "other"
    out[(h >= 18) & (h <= 35) & (s >= 90) & (v >= 100)] = TISSUES.index("slough")
    out[v < 60] = TISSUES.index("necrotic")
    return out


def tissue_composition(bgr: np.ndarray, poly) -> dict[str, float]:
    """Fraction of the wound area (0..1) for each tissue type."""
    m = _mask(bgr.shape, poly) > 0
    n = int(m.sum())
    if n == 0:
        return {t: 0.0 for t in TISSUES}
    idx = tissue_map(bgr)[m]
    return {t: float((idx == i).sum() / n) for i, t in enumerate(TISSUES)}


def erythema_index(bgr: np.ndarray, poly) -> float:
    """Redness of the skin just around the wound minus skin further away (Lab a*, ~0..40).

    Above ~8 suggests periwound erythema (possible inflammation / infection / Stage I).
    """
    m = _mask(bgr.shape, poly)
    size = max(3, int(np.sqrt(max(1, cv2.countNonZero(m))) * 0.25))
    near = cv2.dilate(m, np.ones((size, size), np.uint8)) & ~m
    far_outer = cv2.dilate(m, np.ones((size * 4, size * 4), np.uint8))
    far = far_outer & ~cv2.dilate(m, np.ones((size * 2, size * 2), np.uint8))
    a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    if cv2.countNonZero(near) == 0 or cv2.countNonZero(far) == 0:
        return 0.0
    return float(a[near > 0].mean() - a[far > 0].mean())


# PUSH Tool 3.0 (NPIAP): length x width subscore, exudate, tissue type -> 0..17
_AREA_BINS = [(0.6, 2), (1.0, 3), (2.0, 4), (3.0, 5), (4.0, 6), (8.0, 7), (12.0, 8), (24.0, 9)]
_EXUDATE = {"none": 0, "light": 1, "moderate": 2, "heavy": 3}


def push_area_score(length_cm: float, width_cm: float) -> int:
    """0: none, 1: <0.3 cm2, 2: 0.3-0.6, 3: 0.7-1.0, 4: 1.1-2.0, ... 9: 12.1-24.0, 10: >24."""
    lw = length_cm * width_cm
    if lw <= 0:
        return 0
    if lw < 0.3:
        return 1
    for upper, score in _AREA_BINS:
        if lw <= upper + 1e-9:
            return score
    return 10


def push_tissue_score(comp: dict[str, float], closed: bool = False) -> int:
    """PUSH scores the most severe tissue present (small specks below the thresholds ignored)."""
    if closed:
        return 0
    if comp.get("necrotic", 0) >= 0.05:
        return 4
    if comp.get("slough", 0) >= 0.10:
        return 3
    if comp.get("granulation", 0) >= 0.10:
        return 2
    return 1


def push_score(length_cm: float, width_cm: float, exudate: str, comp: dict[str, float]) -> dict:
    a = push_area_score(length_cm, width_cm)
    e = _EXUDATE.get(str(exudate).lower(), 0)
    t = push_tissue_score(comp, closed=a == 0)
    return {"area": a, "exudate": e, "tissue": t, "total": a + e + t}


def assess(bgr: np.ndarray, poly, px_per_cm: float | None = None, exudate: str = "none") -> dict:
    """All measurements for one wound outline."""
    from .detect import wound_metrics
    out = wound_metrics(poly, px_per_cm)
    out["tissue"] = tissue_composition(bgr, poly)
    out["erythema_index"] = erythema_index(bgr, poly)
    out["periwound_erythema"] = out["erythema_index"] > 8.0
    if px_per_cm:
        out["push"] = push_score(out["length_cm"], out["width_cm"], exudate, out["tissue"])
    return out
