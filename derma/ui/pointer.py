"""Hand pointer for the web UI: the index fingertip becomes a cursor on the page.

touch mode: the camera can see the screen (ScreenGuard found it), so the fingertip is mapped through
            the screen's homography. Touch something on the TV and the page sees a tap there.
            Hands that are not over the screen are ignored.
air mode:   the screen isn't in view, so the camera frame is used like a big touchpad.

The page does the clicking: hold a pointing finger still on a button (dwell), or pinch.
A relaxed or open hand moves the cursor but never clicks, so standing in front of the
screen does not press things by accident.

The same hand is kept from one frame to the next (no jumping between two hands), pinch has
hysteresis (no flicker between pinched and open), and an open hand reports its palm position so
the page can see a wave (waving at the camera calls the nurse).
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..projection.touch import fingertip_and_pinch

WRIST = 0
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}   # (PIP, TIP)


def finger_states(hand) -> dict[str, bool]:
    """True for each finger that is straight (tip well beyond the middle joint, seen from the wrist)."""
    hand = np.asarray(hand, np.float64)
    w = hand[WRIST, :2]
    return {k: bool(np.linalg.norm(hand[t, :2] - w) > 1.12 * np.linalg.norm(hand[p, :2] - w))
            for k, (p, t) in FINGERS.items()}


def is_pointing(hand) -> bool:
    """Index finger out, and either two of the other three curled or the index clearly the longest."""
    f = finger_states(hand)
    if not f["index"]:
        return False
    if sum(not f[k] for k in ("middle", "ring", "pinky")) >= 2:
        return True
    hand = np.asarray(hand, np.float64)
    w = hand[WRIST, :2]
    reach = {k: np.linalg.norm(hand[t, :2] - w) for k, (_, t) in FINGERS.items()}
    return all(reach["index"] > 1.15 * reach[k] for k in ("ring", "pinky")) and reach["index"] > 1.05 * reach["middle"]


def is_open(hand) -> bool:
    """All four fingers straight: an open palm (waving)."""
    return all(finger_states(hand).values())


def pinch_ratio(hand) -> float:
    hand = np.asarray(hand, np.float64)
    size = np.linalg.norm(hand[9, :2] - hand[WRIST, :2])
    return float(np.linalg.norm(hand[4, :2] - hand[8, :2]) / size) if size > 1e-6 else 9.0


class HandPointer:
    """Runs the MediaPipe hand model in the background on the newest frame.

    state: off | loading | ready | unavailable
    """

    def __init__(self, enabled: bool, tracker_factory=None, interval: float = 0.0):
        self.lock = threading.Lock()
        self.frame = None
        self.guard = None
        self.pointer: dict | None = None
        self.seen_at = 0.0
        self.state = "loading" if enabled else "off"
        self.detail = ""
        self.enabled = enabled
        self.running = True
        self.interval = interval
        self._prev: tuple[float, float] | None = None
        self.palms: list[dict] = []             # every hand in view: palm position and open or not
        self.palms_at = 0.0
        self._pinch = False
        if enabled:
            threading.Thread(target=self._loop, args=(tracker_factory,), daemon=True, name="HandPointer").start()

    def push(self, frame, guard_snapshot) -> None:
        with self.lock:
            self.frame, self.guard = frame, guard_snapshot

    def latest(self) -> dict | None:
        with self.lock:
            if self.pointer is not None and time.time() - self.seen_at > 0.4:
                self.pointer = None
            return None if self.pointer is None else dict(self.pointer)

    def latest_palms(self) -> dict | None:
        with self.lock:
            if not self.palms or time.time() - self.palms_at > 0.4:
                return None
            return {"t": round(self.palms_at, 3), "hands": [dict(h) for h in self.palms]}

    def _loop(self, factory):
        try:
            if factory is None:
                from ..vision import HandTracker
                tracker = HandTracker(max_hands=2)
            else:
                tracker = factory()
        except Exception as e:  # model download, mediapipe missing, ...
            self.state, self.detail = "unavailable", str(e)
            return
        self.state = "ready"
        t0 = time.time()
        while self.running:
            with self.lock:
                f, g, self.frame = self.frame, self.guard, None
            if f is None:
                time.sleep(0.01)
                continue
            if not self.enabled:
                time.sleep(0.1)
                continue
            try:
                hands = tracker(f, int((time.time() - t0) * 1000))
            except Exception as e:
                self.state, self.detail = "unavailable", str(e)
                return
            palms = palm_list(hands, f.shape)
            p = pick_pointer(hands, f.shape, g, prev=self._prev, was_pinch=self._pinch)
            if p is not None:
                self._prev, self._pinch = (p["cx"], p["cy"]), p["pinch"]
                p["t"] = round(time.time(), 3)
            with self.lock:
                self.palms, self.palms_at = palms, time.time()
                if p is not None:
                    self.pointer, self.seen_at = p, time.time()
            if self.interval:
                time.sleep(self.interval)


def palm_list(hands, shape) -> list[dict]:
    """Every hand: palm centre (0..1 of the camera picture) and whether it is an open hand."""
    fh, fw = shape[:2]
    out = []
    for hand in hands or []:
        palm = np.asarray(hand, np.float64)[[0, 5, 9, 13, 17], :2].mean(axis=0)
        out.append({"px": round(float(palm[0] / fw), 4), "py": round(float(palm[1] / fh), 4), "open": is_open(hand)})
    return sorted(out, key=lambda h: h["px"])


def pick_pointer(hands, shape, guard, prev=None, was_pinch: bool = False) -> dict | None:
    """The pointing hand's fingertip, in page coordinates (touch) or camera coordinates (air).

    prev: the last pointer (cx, cy), to keep following the same hand. was_pinch: pinch hysteresis."""
    if not hands:
        return None
    fh, fw = shape[:2]
    screen = guard is not None and guard.Hinv is not None
    best = None
    for hand in hands:
        tip, pinch = fingertip_and_pinch(hand)
        if was_pinch:
            pinch = pinch_ratio(hand) < 0.5             # stay pinched until the fingers clearly open
        pointing = is_pointing(hand)
        page = guard.to_page(tip) if screen else None
        on_screen = page is not None and -0.02 <= page[0] <= 1.02 and -0.02 <= page[1] <= 1.02
        if screen and not on_screen:
            continue                     # the screen is in view: only hands over it count
        # the hand followed last time first, then a pointing hand, then the one held highest
        near = prev is not None and np.hypot(tip[0] / fw - prev[0], tip[1] / fh - prev[1]) < 0.12
        score = (near, pointing or pinch, -tip[1])
        if best is None or score > best[0]:
            best = (score, tip, pinch, pointing, page, hand)
    if best is None:
        return None
    _, tip, pinch, pointing, page, hand = best
    palm = np.asarray(hand, np.float64)[[0, 5, 9, 13, 17], :2].mean(axis=0)
    cam = {"cx": round(float(tip[0] / fw), 4), "cy": round(float(tip[1] / fh), 4),
           "px": round(float(palm[0] / fw), 4), "py": round(float(palm[1] / fh), 4),
           "open": bool(is_open(hand)) and not pinch}
    if page is not None:
        return {"mode": "touch", "x": round(float(np.clip(page[0], 0, 1)), 4),
                "y": round(float(np.clip(page[1], 0, 1)), 4), "pinch": pinch, "pointing": pointing, **cam}
    return {"mode": "air", "x": cam["cx"], "y": cam["cy"], "pinch": pinch, "pointing": pointing, **cam}


class GuardSnapshot:
    """The screen mapping at one moment, safe to use from another thread."""

    def __init__(self, guard):
        self.Hinv = None if guard is None or not guard.active() else guard.Hinv.copy()

    def to_page(self, pt):
        if self.Hinv is None:
            return None
        v = self.Hinv @ np.array([pt[0], pt[1], 1.0])
        if abs(v[2]) < 1e-9:
            return None
        return float(v[0] / v[2]), float(v[1] / v[2])
