"""Drawing for the clinician monitor (camera view) and the projector canvas."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..wounds.assess import TISSUE_BGR
from ..patient.guidance import guide_for
from ..patient.posture import LEFT, RIGHT, UNKNOWN, RepositionMonitor, risk_color
from .calibration import Calibration
from ..wounds.detect import COLORS, WoundFinding, draw_outline

FONT = cv2.FONT_HERSHEY_SIMPLEX
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32)]
OUTLINE_COLOR = (255, 255, 0)  # cyan in BGR
WARN = (40, 40, 255)


@dataclass
class Scene:
    frame_shape: tuple[int, int]
    landmarks: np.ndarray | None = None
    outline: np.ndarray | None = None              # camera px
    posture: str = "unknown"
    posture_conf: float = 0.0
    zones: list = field(default_factory=list)      # [(name, (x, y) normalized)]
    wound: WoundFinding | None = None
    wound_zone: str | None = None
    assessment: dict | None = None                 # derma.assess.assess() output
    trend: dict | None = None                      # derma.history trend for the wound site
    geometry: dict = field(default_factory=dict)   # tilt_deg, head_of_bed_deg
    still_min: float = 0.0
    warnings: list = field(default_factory=list)
    presence: str = ""
    status: str = ""
    show_outline: bool = True
    show_zones: bool = True
    flash: bool = False
    checks: list = field(default_factory=list)     # guidance.Check results for the current position
    show_guide: bool = True


def _panel(img, lines, origin=(10, 10), scale=0.6, color=(255, 255, 255)):
    if not lines:
        return
    lh = int(28 * scale / 0.6)
    w = max(cv2.getTextSize(t, FONT, scale, 2)[0][0] for t, *_ in lines) + 20
    x, y = origin
    roi = img[y:y + lh * len(lines) + 12, x:x + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    for i, (text, *c) in enumerate(lines):
        cv2.putText(img, text, (x + 10, y + lh * (i + 1)), FONT, scale, c[0] if c else color, 2)


def suggestion_text(mon: RepositionMonitor) -> str:
    nxt = mon.suggest_next()
    return f"{nxt} (30 deg tilt)" if nxt in (LEFT, RIGHT) else nxt


def tissue_bar(img, comp: dict, origin, size=(220, 16)):
    """Horizontal stacked bar of tissue fractions."""
    x, y = origin
    w, h = size
    for name, frac in comp.items():
        dx = int(round(frac * w))
        if dx:
            cv2.rectangle(img, (x, y), (x + dx, y + h), TISSUE_BGR[name], -1)
            x += dx
    cv2.rectangle(img, origin, (origin[0] + w, y + h), (255, 255, 255), 1)


def wound_lines(s: Scene) -> list[tuple]:
    if s.wound is None:
        return []
    f = s.wound
    where = f" at {s.wound_zone}" if s.wound_zone else ""
    kind = "open" if f.is_open else "intact skin"
    out = [(f"Wound: {f.label}{where} ({kind}, {f.confidence:.2f})", COLORS.get(f.label, (255, 255, 255)))]
    if f.label != f.wound_type and f.wound_type != "unknown":
        out.append((f"  type: {f.wound_type}",))
    a = s.assessment or {}
    if "area_cm2" in a:
        out.append((f"  {a['length_cm']:.1f} x {a['width_cm']:.1f} cm, area {a['area_cm2']:.1f} cm2",))
    if "tissue" in a:
        t = a["tissue"]
        out.append((f"  gran {t['granulation']:.0%} slough {t['slough']:.0%} necrotic {t['necrotic']:.0%}",))
    if "push" in a:
        out.append((f"  PUSH {a['push']['total']}/17, exudate {f.exudate}",))
    if a.get("periwound_erythema"):
        out.append(("  periwound redness - check for infection", WARN))
    if s.trend and s.trend.get("status") != "insufficient data":
        tr = s.trend
        c = (80, 200, 80) if tr["status"] == "improving" else WARN
        out.append((f"  trend: {tr['status']} ({tr['area_change_pct_per_week']:+.0f}%/wk)", c))
    return out


def draw_monitor(frame: np.ndarray, s: Scene, mon: RepositionMonitor) -> np.ndarray:
    view = frame.copy()
    h, w = view.shape[:2]
    if s.show_outline and s.outline is not None:
        cv2.polylines(view, [s.outline.astype(np.int32)], True, OUTLINE_COLOR, 2)
    if s.landmarks is not None:
        lm = s.landmarks
        for a, b in SKELETON:
            if lm[a, 3] > 0.5 and lm[b, 3] > 0.5:
                cv2.line(view, (int(lm[a, 0] * w), int(lm[a, 1] * h)), (int(lm[b, 0] * w), int(lm[b, 1] * h)),
                         (200, 200, 200), 1)
    if s.show_zones:
        for name, (x, y) in s.zones:
            c = risk_color(mon.risk(name))
            cv2.circle(view, (int(x * w), int(y * h)), 12, c, 2)
            if name in mon.wound_zones:
                cv2.circle(view, (int(x * w), int(y * h)), 18, WARN, 2)
            cv2.putText(view, name, (int(x * w) + 14, int(y * h) + 5), FONT, 0.4, c, 1)
    if s.wound is not None:
        draw_outline(view, s.wound.poly, s.wound.label, s.wound.confidence)

    left = mon.minutes_until_turn
    g = s.geometry
    geo = " ".join(f"{k} {g[v]:.0f}deg" for k, v in (("tilt", "tilt_deg"), ("HOB", "head_of_bed_deg")) if v in g)
    lines = [(f"Posture: {s.posture} ({s.posture_conf:.2f}) {geo}",),
             (f"In posture {mon.minutes_in_posture:5.1f} min | still {s.still_min:4.1f} min",),
             (f"Turn due in: {left:5.1f} min" if left > 0 else f"TURN OVERDUE by {-left:.1f} min",
              (255, 255, 255) if left > 0 else WARN),
             (f"Suggest next: {suggestion_text(mon)}",)]
    if s.presence:
        lines.append((s.presence, (0, 255, 0)))
    lines += wound_lines(s)
    lines += [(f"! {wmsg}", WARN) for wmsg in s.warnings]
    lines += [(("[ok] " if c.ok else "[!!] ") + c.text, (80, 200, 80) if c.ok else (0, 170, 255)) for c in s.checks]
    if s.status:
        lines.append((s.status, (200, 200, 200)))
    _panel(view, lines)
    if s.assessment and "tissue" in s.assessment:
        tissue_bar(view, s.assessment["tissue"], (w - 240, 20))
    cv2.putText(view, "Research prototype - not for diagnosis", (10, h - 12), FONT, 0.5, (180, 180, 180), 1)
    return view


def draw_projector(s: Scene, mon: RepositionMonitor, calib: Calibration) -> np.ndarray:
    """Black = no light. Everything is mapped from camera pixels through the calibration."""
    pw, ph = calib.proj_size
    canvas = np.zeros((ph, pw, 3), np.uint8)
    fh, fw = s.frame_shape
    thick = max(2, pw // 400)

    if s.show_outline and s.outline is not None and len(s.outline) >= 3:
        pts = calib.cam_to_proj(s.outline).astype(np.int32)
        cv2.polylines(canvas, [pts], True, OUTLINE_COLOR, thick * 2)

    if s.show_zones and s.zones:
        cam = np.array([[x * fw, y * fh] for _, (x, y) in s.zones], np.float32)
        r = max(14, pw // 60)
        for (name, _), p in zip(s.zones, calib.cam_to_proj(cam)):
            risk = mon.risk(name)
            c = risk_color(risk)
            centre = (int(p[0]), int(p[1]))
            cv2.circle(canvas, centre, r, c, thick)
            # filled arc shows the zone's load toward the turn interval
            cv2.ellipse(canvas, centre, (r - thick * 2, r - thick * 2), -90, 0, int(360 * min(1.0, risk)), c, -1)
            if name in mon.wound_zones and s.flash:
                cv2.circle(canvas, centre, int(r * 1.6), WARN, thick)

    if s.wound is not None:
        pts = calib.cam_to_proj(s.wound.poly).astype(np.int32)
        cv2.polylines(canvas, [pts], True, COLORS.get(s.wound.label, (255, 255, 255)), thick * 2)

    urgent = mon.turn_due or mon.loaded_wounds
    if urgent and s.flash:
        msg = (f"OFF-LOAD WOUND ({', '.join(mon.loaded_wounds)})" if mon.loaded_wounds else "REPOSITION PATIENT")
        msg += f"  ->  {suggestion_text(mon).upper()}"
        scale = pw / 1400
        (tw, th), _ = cv2.getTextSize(msg, FONT, scale, 3)
        scale = min(scale, scale * (pw - 40) / max(tw, 1))
        (tw, th), _ = cv2.getTextSize(msg, FONT, scale, 3)
        cv2.rectangle(canvas, (0, 0), (pw, th + 30), (0, 0, 180), -1)
        cv2.putText(canvas, msg, ((pw - tw) // 2, th + 15), FONT, scale, (255, 255, 255), 3)

    if s.show_guide:
        draw_guide(canvas, s, mon)

    info = f"{s.posture} | {mon.minutes_in_posture:.0f} min | turn in {max(0, mon.minutes_until_turn):.0f} min"
    cv2.putText(canvas, info, (20, ph - 20), FONT, pw / 2400, (180, 180, 180), 2)
    return canvas


def draw_guide(canvas: np.ndarray, s: Scene, mon: RepositionMonitor) -> None:
    """Projected panel on the left edge: how to position the patient correctly.

    Shows the target posture when a turn is due (or a wound is loaded), else the current one.
    """
    turning = mon.turn_due or bool(mon.loaded_wounds)
    target = mon.suggest_next() if turning else s.posture
    steps = guide_for(target)
    if target == UNKNOWN or not steps:
        return
    ph, pw = canvas.shape[:2]
    scale = pw / 2600
    lh = int(46 * scale / 0.75)
    title = ("Turn to: " if turning else "Correct position: ") + (suggestion_text(mon) if turning else target)
    lines = [(title, (0, 220, 255))] + [("- " + t, (230, 230, 230)) for t in steps]
    lines += [(("OK  " if c.ok else "FIX ") + c.text, (80, 200, 80) if c.ok else (0, 170, 255))
              for c in (s.checks if not turning else [])]
    width = int(pw * 0.30)
    wrapped = []
    for text, color in lines:
        indent = "  " if text.startswith("- ") else ""
        words, cur = text.split(" "), ""
        for wd in words:
            trial = f"{cur} {wd}" if cur else wd
            if cur and cv2.getTextSize(trial, FONT, scale, 2)[0][0] > width - 20:
                wrapped.append((cur, color))
                cur = indent + wd
            else:
                cur = trial
        wrapped.append((cur, color))
    x, y = int(pw * 0.01), int(ph * 0.12)
    bottom = y + lh * len(wrapped) + lh // 2
    cv2.rectangle(canvas, (x, y), (x + width, bottom), (35, 35, 35), -1)
    cv2.rectangle(canvas, (x, y), (x + width, bottom), (0, 220, 255), 2)
    for i, (text, color) in enumerate(wrapped):
        cv2.putText(canvas, text, (x + 10, y + lh * (i + 1)), FONT, scale, color, 2)
