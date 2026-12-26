"""Hand pointer for the web UI: the index fingertip becomes a cursor on the page.

touch mode: the camera can see the screen (ScreenGuard found it), so the fingertip is mapped through
            the screen's homography. Touch something on the TV and the page sees a tap there.
            Hands that are not over the screen are ignored.
air mode:   the screen isn't in view. The cursor follows the hand inside a box in front of the
            body (from the shoulder of that arm, about a shoulder width each way: sx, sy), so a
            small, comfortable arm movement reaches the whole screen from anywhere in the room,
            and it moves the way the hand moves (mirrored when the person faces the camera).
            Without a body in view, the middle of the camera picture is used.

Far-away hands: the hand model looks at the whole picture, where a hand across the room is only a
few dozen pixels. The body pose model still sees the wrists there, so the hand model also looks at a
close-up square around each wrist it missed (FarHands): that finds hands about twice as far away.

The page does the clicking: hold a pointing finger still on a button (dwell), or pinch.
A relaxed or open hand moves the cursor but never clicks, so standing in front of the
screen does not press things by accident.

The same hand is kept from one frame to the next (no jumping between two hands), pinch has
hysteresis (no flicker between pinched and open), and an open hand reports its palm position so
the page can see a wave (waving at the camera calls the nurse). Every hand's 21 points are kept
for drawing on the video.

People only: a "hand" that is really an animal's paw (set_animals) is dropped before anything else
sees it, so an animal can't move the cursor, press anything, call the nurse or stop the alarm.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from ..patient.animal_pose import is_paw
from ..projection.touch import fingertip_and_pinch

WRIST = 0
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}   # (PIP, TIP)
PALM = [0, 5, 9, 13, 17]
POSE_ARMS = ((11, 13, 15, 17, 19), (12, 14, 16, 18, 20))   # pose: shoulder, elbow, wrist, pinky, index (left, right)
CROP_PX = 256                                              # close-up squares are scaled to this size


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
    set_pose() hands it the body pose from the analyzer: for close-ups of far-away hands and the
    body-relative cursor box.
    """

    def __init__(self, enabled: bool, tracker_factory=None, interval: float = 0.0, crop_factory=None):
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
        self.hands_pts: list[list] = []         # every hand's 21 points (0..1), for drawing
        self.far = 0                            # hands found only in a close-up, last frame
        self._pinch = False
        self.pose: tuple[np.ndarray, float] | None = None
        self.zoo: tuple[list, list, float] = ([], [], 0.0)      # animals, people, when an animal was last seen
        self.paws = 0                           # "hands" dropped because they are an animal's, last frame
        self.box = None                         # smoothed cursor box in front of the body
        if enabled:
            threading.Thread(target=self._loop, args=(tracker_factory, crop_factory), daemon=True,
                             name="HandPointer").start()

    def push(self, frame, guard_snapshot) -> None:
        with self.lock:
            self.frame, self.guard = frame, guard_snapshot

    def set_pose(self, landmarks, now: float | None = None) -> None:
        """The body pose of the person in front of the camera (33 x 4, 0..1), or None."""
        with self.lock:
            self.pose = None if landmarks is None else (np.array(landmarks, np.float32),
                                                         time.time() if now is None else now)

    def set_animals(self, animals, people, now: float | None = None) -> None:
        """Animals and people in view. An animal the detector loses is remembered for a second."""
        now = time.time() if now is None else now
        with self.lock:
            if animals:
                self.zoo = (list(animals), list(people), now)
            elif now - self.zoo[2] > 1.0:
                self.zoo = ([], [], self.zoo[2])
            else:
                self.zoo = (self.zoo[0], list(people), self.zoo[2])

    def _human(self, hands, shape) -> list:
        with self.lock:
            animals, people, _ = self.zoo
        if not animals:
            return hands
        fh, fw = shape[:2]
        return [h for h in hands if not is_paw(_palm(h) / (fw, fh), animals, people, fw / fh)]

    def _pose_now(self):
        with self.lock:
            if self.pose is None or time.time() - self.pose[1] > 0.6:
                return None
            return self.pose[0]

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

    def latest_hands(self) -> list | None:
        with self.lock:
            if not self.hands_pts or time.time() - self.palms_at > 0.4:
                return None
            return list(self.hands_pts)

    def _loop(self, factory, crop_factory):
        try:
            if factory is None:
                from ..vision import HandTracker
                tracker = HandTracker(max_hands=2)
                far_hands = FarHands(lambda: HandTracker(max_hands=1, min_conf=0.4))
            else:
                tracker = factory()
                far_hands = FarHands(crop_factory) if crop_factory is not None else None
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
                hands = list(tracker(f, int((time.time() - t0) * 1000)))
                pose = self._pose_now()
                far = far_hands(f, pose, hands) if far_hands is not None and pose is not None else []
            except Exception as e:
                self.state, self.detail = "unavailable", str(e)
                return
            seen = len(hands) + len(far)
            hands, far = self._human(hands, f.shape), self._human(far, f.shape)
            hands += far
            self.paws = seen - len(hands)
            palms = palm_list(hands, f.shape)
            p = pick_pointer(hands, f.shape, g, prev=self._prev, was_pinch=self._pinch, pose=pose, box=self.box)
            if p is not None:
                self._prev, self._pinch = (p["cx"], p["cy"]), p["pinch"]
                self.box = p.pop("_box", None)
                p["t"] = round(time.time(), 3)
            fh, fw = f.shape[:2]
            pts = [[[round(float(x / fw), 4), round(float(y / fh), 4)] for x, y in np.asarray(h)[:, :2]] for h in hands]
            with self.lock:
                self.palms, self.palms_at, self.hands_pts, self.far = palms, time.time(), pts, len(far)
                if p is not None:
                    self.pointer, self.seen_at = p, time.time()
            if self.interval:
                time.sleep(self.interval)


def _palm(hand) -> np.ndarray:
    return np.asarray(hand, np.float64)[PALM, :2].mean(axis=0)


def palm_list(hands, shape) -> list[dict]:
    """Every hand: palm centre (0..1 of the camera picture) and whether it is an open hand."""
    fh, fw = shape[:2]
    out = []
    for hand in hands or []:
        palm = _palm(hand)
        out.append({"px": round(float(palm[0] / fw), 4), "py": round(float(palm[1] / fh), 4), "open": is_open(hand)})
    return sorted(out, key=lambda h: h["px"])


def hand_crops(pose, shape, found=(), min_vis: float = 0.4) -> list[tuple[int, np.ndarray, float]]:
    """Squares (arm 0 = left / 1 = right, centre, side in pixels) around each hand the body pose sees
    but the hand model did not find in the whole picture: usually because it is far away and small."""
    if pose is None:
        return []
    fh, fw = shape[:2]
    lm = np.asarray(pose, np.float64)
    out = []
    for arm, (sh, el, wr, pk, ix) in enumerate(POSE_ARMS):
        if lm[wr, 3] < min_vis:
            continue
        w = lm[wr, :2] * (fw, fh)
        tip = (lm[pk, :2] + lm[ix, :2]) / 2 * (fw, fh)
        fore = np.linalg.norm(w - lm[el, :2] * (fw, fh)) if lm[el, 3] >= 0.3 else 0.0
        side = float(max(64.0, 4.0 * np.linalg.norm(tip - w), 1.2 * fore))
        c = w + 0.6 * (tip - w)
        if not (-0.25 * side <= c[0] <= fw + 0.25 * side and -0.25 * side <= c[1] <= fh + 0.25 * side):
            continue
        if any(np.linalg.norm(_palm(h) - c) < 0.6 * side for h in found):
            continue                                        # the whole picture already has this hand
        out.append((arm, c, side))
    return out


def _square(frame, c, side) -> tuple[np.ndarray, float, float]:
    """The square around c (padded with black at the picture's edges), scaled to CROP_PX."""
    fh, fw = frame.shape[:2]
    s = int(round(side))
    x0, y0 = int(round(c[0] - s / 2)), int(round(c[1] - s / 2))
    out = np.zeros((s, s, 3), frame.dtype)
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(fw, x0 + s), min(fh, y0 + s)
    if ax1 > ax0 and ay1 > ay0:
        out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = frame[ay0:ay1, ax0:ax1]
    return cv2.resize(out, (CROP_PX, CROP_PX), interpolation=cv2.INTER_LINEAR), x0, y0


class FarHands:
    """Hands the body pose sees but the whole-picture hand model missed, found again in a close-up of
    each wrist (hand_crops).

    One hand model per arm, following from frame to frame (video mode), so a hand it found stays cheap
    to follow; the close-up square is eased so it does not jump about with the pose; and an arm whose
    close-up showed no hand (hidden under a blanket, out of view) is looked at again only after
    retry_s, so looking costs little.
    factory() -> tracker(image, ms) -> hands in that image's pixels.
    """

    def __init__(self, factory, retry_s: float = 0.3):
        self.trackers = [factory(), factory()]
        self.retry_s = retry_s
        self.wait = [0.0, 0.0]
        self.square: list = [None, None]        # last (centre, side, time) of each arm's close-up
        self.t0 = time.time()

    def __call__(self, frame, pose, found, now: float | None = None) -> list[np.ndarray]:
        """Returns the extra hands in the frame's pixels."""
        now = time.time() if now is None else now
        found, out = list(found), []
        for arm, c, side in hand_crops(pose, frame.shape, found):
            if now < self.wait[arm]:
                continue
            last = self.square[arm]
            if last is not None and now - last[2] < 0.3 and np.linalg.norm(c - last[0]) < 0.5 * last[1]:
                c, side = 0.5 * (last[0] + c), 0.7 * last[1] + 0.3 * side
            self.square[arm] = (c, side, now)
            img, x0, y0 = _square(frame, c, side)
            hands = list(self.trackers[arm](img, int((now - self.t0) * 1000)))[:1]
            if not hands:
                self.wait[arm] = now + self.retry_s
            for h in hands:
                h = np.asarray(h, np.float32)[:, :2] * (side / CROP_PX) + (x0, y0)
                if all(np.linalg.norm(_palm(h) - _palm(o)) > 0.3 * side for o in found + out):
                    out.append(h.astype(np.float32))
        return out


def body_box(pose, palm, shape):
    """The box in front of the body that the whole screen maps to, for the arm nearest this hand.

    From about head height to the chest, and from the middle of the body to a shoulder width out
    from that arm's shoulder. Returns (x0, y0, x1, y1, facing) in camera pixels, or None without a body.
    facing: the person faces the camera (their left shoulder is on the picture's right)."""
    if pose is None:
        return None
    lm = np.asarray(pose, np.float64)
    if min(lm[11, 3], lm[12, 3]) < 0.4:
        return None
    fh, fw = shape[:2]
    ls, rs = lm[11, :2] * (fw, fh), lm[12, :2] * (fw, fh)
    sw = float(np.linalg.norm(ls - rs))
    if sw < 0.03 * fw:
        return None
    wrists = [(np.linalg.norm(palm - lm[i, :2] * (fw, fh)), i) for i in (15, 16) if lm[i, 3] >= 0.3]
    if wrists:                                          # the arm whose wrist is nearest this hand
        left = min(wrists)[1] == 15
    else:                                               # no wrist seen: the nearest shoulder
        left = np.linalg.norm(palm - ls) <= np.linalg.norm(palm - rs)
    sh = ls if left else rs
    out = 1.0 if (sh[0] - (ls[0] + rs[0]) / 2) >= 0 else -1.0     # away from the body, in picture x
    cx, cy = sh[0] + out * 0.25 * sw, sh[1] - 0.2 * sw
    w, h = 1.4 * sw, 1.2 * sw
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, bool(lm[11, 0] > lm[12, 0]))


def pick_pointer(hands, shape, guard, prev=None, was_pinch: bool = False, pose=None, box=None) -> dict | None:
    """The pointing hand's fingertip, in page coordinates (touch) or camera coordinates (air).

    prev: the last pointer (cx, cy), to keep following the same hand. was_pinch: pinch hysteresis.
    pose: the body pose (prefers that person's hands; air mode then maps a box in front of the body
    to the screen: sx, sy). box: the last box, for smoothing."""
    if not hands:
        return None
    fh, fw = shape[:2]
    screen = guard is not None and guard.Hinv is not None
    wrists = []
    if pose is not None:
        lm = np.asarray(pose, np.float64)
        wrists = [lm[i, :2] * (fw, fh) for i in (15, 16) if lm[i, 3] >= 0.3]
    best = None
    for i, hand in enumerate(hands):
        tip, pinch = fingertip_and_pinch(hand)
        if was_pinch:
            pinch = pinch_ratio(hand) < 0.5             # stay pinched until the fingers clearly open
        pointing = is_pointing(hand)
        page = guard.to_page(tip) if screen else None
        on_screen = page is not None and -0.02 <= page[0] <= 1.02 and -0.02 <= page[1] <= 1.02
        if screen and not on_screen:
            continue                     # the screen is in view: only hands over it count
        # the hand followed last time first, then the person's own hands, then a pointing hand, then the highest
        near = prev is not None and np.hypot(tip[0] / fw - prev[0], tip[1] / fh - prev[1]) < 0.12
        size = np.linalg.norm(np.asarray(hand, np.float64)[9, :2] - np.asarray(hand, np.float64)[0, :2])
        own = any(np.linalg.norm(_palm(hand) - w) < max(60.0, 2.5 * size) for w in wrists)
        score = (near, own, pointing or pinch, -tip[1])
        if best is None or score > best[0]:
            best = (score, tip, pinch, pointing, page, hand, i)
    if best is None:
        return None
    _, tip, pinch, pointing, page, hand, idx = best
    palm = _palm(hand)
    cam = {"cx": round(float(tip[0] / fw), 4), "cy": round(float(tip[1] / fh), 4),
           "px": round(float(palm[0] / fw), 4), "py": round(float(palm[1] / fh), 4),
           "open": bool(is_open(hand)) and not pinch, "hand": idx}
    if page is not None:
        return {"mode": "touch", "x": round(float(np.clip(page[0], 0, 1)), 4),
                "y": round(float(np.clip(page[1], 0, 1)), 4), "pinch": pinch, "pointing": pointing, **cam}
    # air: the index knuckle moves the cursor (steadier than the tip, and still while pinching)
    anchor = np.asarray(hand, np.float64)[5, :2]
    b = body_box(pose, palm, shape)
    if b is not None:
        if box is not None and box[4] == b[4]:          # ease the box: the body sways a little
            b = tuple(0.85 * o + 0.15 * n for o, n in zip(box[:4], b[:4])) + (b[4],)
        x0, y0, x1, y1, facing = b
        bx, by = (anchor[0] - x0) / (x1 - x0), (anchor[1] - y0) / (y1 - y0)
        sx = 1.0 - bx if facing else bx                 # move the hand right, the cursor goes right
        body = True
    else:
        sx, by = 1.0 - (anchor[0] / fw - 0.2) / 0.6, (anchor[1] / fh - 0.15) / 0.55   # a camera facing the room
        body = False
    return {"mode": "air", "x": cam["cx"], "y": cam["cy"], "pinch": pinch, "pointing": pointing,
            "sx": round(float(np.clip(sx, 0, 1)), 4), "sy": round(float(np.clip(by, 0, 1)), 4), "body": body,
            "_box": b, **cam}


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
