"""Wound detection: bedsores (pressure injuries) and other open wounds.

- YOLO ensemble + flip test-time augmentation: pressure-sore presence and stage
- Gemma (via Ollama): wound type (pressure injury, surgical, diabetic foot ulcer, venous,
  arterial, burn, laceration, abrasion, skin tear), stage, open/intact, exudate, outline
- GrabCut refinement and optical-flow tracking of the outline between scans
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .prompts import STAGES, label_of

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
BINARY_WEIGHTS = ["yolo/Binary_YOLOv11s.pt"]
STAGE_WEIGHTS = ["yolo/Multiclass_YOLOv8n.pt"]
ALL_BINARY = ["yolo/Binary_YOLOv8x.pt", "yolo/Binary_YOLOv11s.pt", "yolo/Binary_YOLOv26x.pt"]
ALL_STAGE = ["yolo/Multiclass_YOLOv8n.pt", "yolo/Multiclass_YOLOv8x.pt", "yolo/Multiclass_YOLOv26m.pt"]

COLORS = {
    "Stage I": (200, 200, 255), "Stage II": (160, 230, 120), "Stage III": (120, 60, 90),
    "Stage IV": (200, 90, 230), "DTI": (255, 80, 80), "Unstageable": (230, 230, 40),
    "pressure injury": (200, 90, 230), "surgical wound": (255, 200, 0), "diabetic foot ulcer": (0, 140, 255),
    "venous leg ulcer": (255, 120, 60), "arterial ulcer": (60, 60, 255), "burn": (0, 90, 255),
    "laceration": (0, 200, 255), "abrasion": (120, 200, 255), "skin tear": (180, 120, 255),
    "other open wound": (255, 255, 255),
}


@dataclass
class WoundFinding:
    poly: np.ndarray          # outline in camera pixels (N, 2) float32
    wound_type: str = "unknown"
    stage: str = "n/a"        # pressure injuries only
    is_open: bool = True
    exudate: str = "none"
    confidence: float = 0.0

    @property
    def label(self) -> str:
        return label_of({"stage": self.stage, "wound_type": self.wound_type})

    @property
    def is_pressure_injury(self) -> bool:
        return self.wound_type == "pressure injury" or self.stage in STAGES

    def moved(self, poly: np.ndarray) -> "WoundFinding":
        return WoundFinding(poly, self.wound_type, self.stage, self.is_open, self.exudate, self.confidence)


def is_negative_label(name: str) -> bool:
    n = name.lower().replace("-", "_").replace(" ", "_")
    return any(k in n for k in ("not", "no_", "normal", "healthy", "negative", "intact"))


class YoloEnsemble:
    """Averages class probabilities over several YOLO classifiers and a horizontal flip."""

    def __init__(self, files: list[str], tta: bool = True):
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        self.models = [YOLO(hf_hub_download(REPO, f)) for f in files]
        self.tta = tta
        self.names = None

    def probs(self, bgr: np.ndarray) -> np.ndarray:
        views = [bgr, cv2.flip(bgr, 1)] if self.tta else [bgr]
        out = []
        for m in self.models:
            for v in views:
                r = m(v, verbose=False)[0]
                self.names = self.names or r.names
                out.append(r.probs.data.cpu().numpy())
        return np.mean(out, axis=0)

    def top(self, bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        p = self.probs(bgr)
        i = int(np.argmax(p))
        return self.names[i], float(p[i]), p

    def positive_score(self, bgr: np.ndarray) -> float:
        """Probability mass on the 'pressure sore present' classes."""
        p = self.probs(bgr)
        return float(sum(p[i] for i, n in self.names.items() if not is_negative_label(n)))


def parse_finding(res: dict, shape, min_area: float = 2000) -> WoundFinding | None:
    """Turn the model's JSON answer into a WoundFinding in pixel coordinates."""
    h, w = shape[:2]
    poly = res.get("polygon") or []
    if not res.get("present") or len(poly) < 3:
        return None
    try:
        pts = np.array([[float(x) * w, float(y) * h] for x, y in poly], np.float32)
    except (TypeError, ValueError):
        return None
    if cv2.contourArea(pts) < min_area:
        return None
    stage = res.get("stage") or "n/a"
    wtype = res.get("wound_type") or ("pressure injury" if stage in STAGES else "unknown")
    is_open = bool(res.get("open", stage not in ("Stage I", "DTI")))
    try:
        conf = float(res.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0.0
    return WoundFinding(pts, wtype, stage, is_open, str(res.get("exudate") or "none"), conf)


def gemma_outline(bgr: np.ndarray, min_area: float = 2000) -> WoundFinding | None:
    """Ask the local Gemma model to find, type and outline a wound."""
    from .llm import ask_ollama
    return parse_finding(ask_ollama(bgr), bgr.shape, min_area)


def track(prev_gray, gray, poly):
    """Move a polygon with the skin under it (sparse optical flow + similarity transform)."""
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.01, minDistance=5, mask=mask)
    if p0 is None or len(p0) < 6:
        return poly
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.flatten() == 1
    good0, good1 = p0[ok], p1[ok]
    if len(good0) < 6:
        return poly
    M, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return poly
    return cv2.transform(poly.reshape(-1, 1, 2), M.astype(np.float32)).reshape(-1, 2).astype(np.float32)


def _grabcut(frame, poly):
    h, w = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(poly.astype(np.int32))
    pad = int(max(bw, bh) * 0.3) + 5
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    roi = frame[y0:y1, x0:x1]
    if roi.shape[0] < 20 or roi.shape[1] < 20:
        return poly

    scale = min(1.0, 300 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=scale, fy=scale)
    local = ((poly - np.array([x0, y0], np.float32)) * scale).astype(np.int32)

    inside = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(inside, [local], 255)
    outer = cv2.dilate(inside, np.ones((25, 25), np.uint8))
    eroded = cv2.erode(inside, np.ones((9, 9), np.uint8))

    gc_mask = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    gc_mask[outer > 0] = cv2.GC_PR_BGD
    gc_mask[inside > 0] = cv2.GC_PR_FGD
    gc_mask[eroded > 0] = cv2.GC_FGD

    # GrabCut needs both wound and background pixels, or it crashes
    has_fg = np.count_nonzero((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) > 0
    has_bg = np.count_nonzero((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)) > 0
    if not (has_fg and has_bg):
        return poly

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)

    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return poly
    c = max(cnts, key=cv2.contourArea)
    # Reject refinements that changed the size a lot (likely a bad grab)
    ratio = cv2.contourArea(c) / max(1.0, cv2.contourArea(local.reshape(-1, 1, 2)))
    if not (0.5 < ratio < 2.0):
        return poly
    approx = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(approx) < 3:
        return poly
    return (approx / scale + np.array([x0, y0])).astype(np.float32)


def refine(frame, poly):
    """Snap a rough outline to the wound edge with GrabCut; keeps the input on failure."""
    try:
        return _grabcut(frame, poly)
    except cv2.error:
        return poly


def draw_outline(img, poly, stage, conf, font=cv2.FONT_HERSHEY_SIMPLEX):
    """stage: any display label (stage or wound type)."""
    pts = poly.astype(np.int32)
    color = COLORS.get(stage, (255, 255, 255))
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    img[:] = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    cv2.polylines(img, [pts], True, color, 3)
    label = f"{stage} {conf:.2f}"
    x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
    (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
    cv2.rectangle(img, (x, max(0, y - th - 14)), (x + tw + 12, y), color, -1)
    cv2.putText(img, label, (x + 6, max(th, y - 7)), font, 0.7, (255, 255, 255), 2)


def wound_metrics(poly: np.ndarray, px_per_cm: float | None = None) -> dict:
    """Area, perimeter and longest length/perpendicular width of a wound outline."""
    pts = poly.astype(np.float32)
    area = float(cv2.contourArea(pts))
    perim = float(cv2.arcLength(pts.reshape(-1, 1, 2), True))
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    out = {"area_px": area, "perimeter_px": perim, "length_px": float(max(rw, rh)), "width_px": float(min(rw, rh))}
    if px_per_cm:
        out.update(area_cm2=area / px_per_cm ** 2, length_cm=out["length_px"] / px_per_cm,
                   width_cm=out["width_px"] / px_per_cm)
    return out


def draw_result(img: np.ndarray, result: dict) -> np.ndarray:
    """Draw a raw model answer (normalised polygon JSON) on an image; used by the examples."""
    f = parse_finding(result, img.shape, min_area=0)
    if f is None:
        cv2.putText(img, "No wound detected", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        return img
    draw_outline(img, f.poly, f.label, f.confidence)
    return img
