"""Touch-screen behaviour on the projection.

An RGB camera has no depth, so "touch" is a deliberate gesture on a projected
button: hold the index fingertip still on it (dwell) or pinch thumb and index
while over it. Each button fires once per visit, so a resting hand cannot
repeat-trigger. A depth camera could replace this with true surface contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# MediaPipe hand landmark indices
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
PINCH_RATIO = 0.35  # thumb-index distance / hand size below this = pinch


def fingertip_and_pinch(hand: np.ndarray) -> tuple[np.ndarray, bool]:
    """hand: (21, 2+) landmark array in any pixel space. Returns (index tip xy, pinching)."""
    hand = np.asarray(hand, np.float64)
    size = np.linalg.norm(hand[MIDDLE_MCP, :2] - hand[WRIST, :2])
    gap = np.linalg.norm(hand[THUMB_TIP, :2] - hand[INDEX_TIP, :2])
    return hand[INDEX_TIP, :2].copy(), bool(size > 1e-6 and gap / size < PINCH_RATIO)


@dataclass
class Button:
    key: str
    label: str
    rect: tuple[int, int, int, int]  # x, y, w, h in projector pixels
    toggled: bool = False

    def contains(self, p) -> bool:
        x, y, w, h = self.rect
        return x <= p[0] <= x + w and y <= p[1] <= y + h


@dataclass
class _Track:
    button: str | None = None
    since: float = 0.0
    fired: bool = False
    was_pinching: bool = False
    smooth: np.ndarray | None = None


@dataclass
class TouchController:
    buttons: list[Button]
    dwell_s: float = 0.8
    smoothing: float = 0.5
    tracks: dict[int, _Track] = field(default_factory=dict)
    hover: dict[str, float] = field(default_factory=dict)  # button key -> dwell progress 0..1

    def update(self, hands: list[tuple[np.ndarray, bool]], now: float) -> list[str]:
        """hands: [(fingertip xy in projector px, pinching)]. Returns keys of clicked buttons."""
        clicks: list[str] = []
        self.hover = {}
        for i in list(self.tracks):
            if i >= len(hands):
                del self.tracks[i]
        for i, (tip, pinching) in enumerate(hands):
            t = self.tracks.setdefault(i, _Track())
            tip = np.asarray(tip, np.float64)
            t.smooth = tip if t.smooth is None else self.smoothing * t.smooth + (1 - self.smoothing) * tip
            over = next((b for b in self.buttons if b.contains(t.smooth)), None)
            key = over.key if over else None
            if key != t.button:
                t.button, t.since, t.fired = key, now, False
            if key is not None and not t.fired:
                progress = (now - t.since) / self.dwell_s
                self.hover[key] = max(self.hover.get(key, 0.0), min(1.0, progress))
                if progress >= 1.0 or (pinching and not t.was_pinching):
                    t.fired = True
                    clicks.append(key)
            t.was_pinching = pinching
        for key in clicks:
            b = next(b for b in self.buttons if b.key == key)
            b.toggled = not b.toggled
        return clicks

    def cursors(self) -> list[np.ndarray]:
        return [t.smooth for t in self.tracks.values() if t.smooth is not None]

    def draw(self, canvas: np.ndarray) -> None:
        for b in self.buttons:
            x, y, w, h = b.rect
            fill = (90, 60, 20) if b.toggled else (40, 40, 40)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 255), 2)
            p = self.hover.get(b.key, 0.0)
            if p > 0:
                cv2.rectangle(canvas, (x, y + h - 8), (x + int(w * p), y + h), (0, 220, 255), -1)
            scale = h / 70
            (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            if tw > w * 0.9:  # shrink long labels to fit the button
                scale *= w * 0.9 / tw
                (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(canvas, b.label, (x + (w - tw) // 2, y + (h + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
        for c in self.cursors():
            cv2.circle(canvas, (int(c[0]), int(c[1])), 18, (0, 220, 255), 3)
            cv2.circle(canvas, (int(c[0]), int(c[1])), 4, (0, 220, 255), -1)


def side_panel(proj_w: int, proj_h: int, items: list[tuple[str, str]], width_frac: float = 0.14) -> list[Button]:
    """Stack buttons down the right edge, away from where the patient lies."""
    w = int(proj_w * width_frac)
    gap = int(proj_h * 0.02)
    h = min(int(proj_h * 0.12), (proj_h - gap * (len(items) + 1)) // max(1, len(items)))
    x = proj_w - w - gap
    return [Button(k, label, (x, gap + i * (h + gap), w, h)) for i, (k, label) in enumerate(items)]
