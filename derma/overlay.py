"""Drawing for the clinician monitor (camera view) and the projector canvas."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .posture import RepositionMonitor, risk_color
from .projector import Calibration
from .wound import COLORS

FONT = cv2.FONT_HERSHEY_SIMPLEX
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32)]
OUTLINE_COLOR = (255, 255, 0)  # cyan in BGR


@dataclass
class Scene:
    frame_shape: tuple[int, int]
    landmarks: np.ndarray | None = None
    outline: np.ndarray | None = None              # camera px
    posture: str = "unknown"
    posture_conf: float = 0.0
    zones: list = field(default_factory=list)      # [(name, (x, y) normalized)]
    wound: tuple | None = None                     # (poly cam px, stage, conf)
    wound_zone: str | None = None
    wound_size: dict | None = None
    presence: str = ""
    status: str = ""
    show_outline: bool = True
    show_zones: bool = True
    flash: bool = False


def _panel(img, lines, origin=(10, 10), scale=0.6, color=(255, 255, 255)):
    lh = int(28 * scale / 0.6)
    w = max(cv2.getTextSize(t, FONT, scale, 2)[0][0] for t, *_ in lines) + 20 if lines else 0
    x, y = origin
    roi = img[y:y + lh * len(lines) + 12, x:x + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    for i, (text, *c) in enumerate(lines):
        cv2.putText(img, text, (x + 10, y + lh * (i + 1)), FONT, scale, c[0] if c else color, 2)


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
            cv2.putText(view, name, (int(x * w) + 14, int(y * h) + 5), FONT, 0.4, c, 1)
    if s.wound is not None:
        from .wound import draw_outline
        draw_outline(view, *s.wound)

    left = mon.minutes_until_turn
    lines = [(f"Posture: {s.posture} ({s.posture_conf:.2f})",),
             (f"In posture: {mon.minutes_in_posture:5.1f} min",),
             (f"Turn due in: {left:5.1f} min" if left > 0 else f"TURN OVERDUE by {-left:.1f} min",
              (255, 255, 255) if left > 0 else (40, 40, 255)),
             (f"Suggest next: {mon.suggest_next()}",)]
    if s.presence:
        lines.append((s.presence, (0, 255, 0)))
    if s.wound is not None:
        where = f" near {s.wound_zone}" if s.wound_zone else ""
        lines.append((f"Wound: {s.wound[1]}{where}", COLORS.get(s.wound[1], (255, 255, 255))))
        if s.wound_size and "area_cm2" in s.wound_size:
            z = s.wound_size
            lines.append((f"  {z['length_cm']:.1f} x {z['width_cm']:.1f} cm, {z['area_cm2']:.1f} cm2",))
    if s.status:
        lines.append((s.status, (200, 200, 200)))
    _panel(view, lines)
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

    if s.wound is not None:
        poly, stage, _ = s.wound
        pts = calib.cam_to_proj(poly).astype(np.int32)
        cv2.polylines(canvas, [pts], True, COLORS.get(stage, (255, 255, 255)), thick * 2)

    if mon.turn_due and s.flash:
        msg = f"REPOSITION PATIENT  ->  {mon.suggest_next().upper()}"
        scale = pw / 1400
        (tw, th), _ = cv2.getTextSize(msg, FONT, scale, 3)
        cv2.rectangle(canvas, (0, 0), (pw, th + 30), (0, 0, 180), -1)
        cv2.putText(canvas, msg, ((pw - tw) // 2, th + 15), FONT, scale, (255, 255, 255), 3)

    info = f"{s.posture} | {mon.minutes_in_posture:.0f} min | turn in {max(0, mon.minutes_until_turn):.0f} min"
    cv2.putText(canvas, info, (20, ph - 20), FONT, pw / 2400, (180, 180, 180), 2)
    return canvas
