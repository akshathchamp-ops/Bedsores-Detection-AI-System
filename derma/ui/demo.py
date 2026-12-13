"""Simulated bedside feed for trying the UI without a camera (derma-ui --demo).

Draws an overhead view of a patient lying on their right side, produces matching
pose landmarks and a person mask, and seeds the session with realistic history.

Scenarios
  normal    lying on the right side for 1 h 44 min, sacral Stage III wound found, 3 weeks of history
  empty     new session: no wound, no history, classifier still loading
  error     wound models failing (Ollama down, YOLO weights unreachable)
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from ..patient.posture import (L_ANK, L_EAR, L_ELB, L_EYE, L_HEEL, L_HIP, L_KNEE, L_SH, L_TOE, NOSE,
                               R_ANK, R_EAR, R_ELB, R_EYE, R_HEEL, R_HIP, R_KNEE, R_SH, R_TOE)
from ..vision import PoseResult
from ..wounds.detect import WoundFinding

W, H = 1280, 720
SCENARIOS = ("normal", "empty", "error")


def _body_points(t: float) -> dict[int, tuple[float, float, float]]:
    """Landmarks in a head-up frame (x right, y down, metres-ish units), with z depth.

    Right-side lying, viewed from above: shoulders and hips nearly stacked, left side up.
    """
    breath = 0.004 * math.sin(t * 2 * math.pi / 4.0)
    sh, hp = 0.055 + breath, 0.045
    return {
        NOSE: (0.035, 0.10, 0.0), L_EYE: (0.03, 0.085, 0.0), R_EYE: (0.045, 0.085, 0.2),
        L_EAR: (-0.01, 0.10, -0.1), R_EAR: (0.03, 0.105, 0.2),
        L_SH: (-sh * 0.4, 0.25, -0.25), R_SH: (sh * 0.6, 0.255, 0.15),
        L_ELB: (0.06, 0.40, -0.2), R_ELB: (0.11, 0.37, 0.1),
        L_HIP: (-hp * 0.4, 0.55, -0.2), R_HIP: (hp * 0.6, 0.555, 0.15),
        L_KNEE: (0.13, 0.73, -0.15), R_KNEE: (0.05, 0.76, 0.1),
        L_ANK: (0.08, 0.93, -0.1), R_ANK: (0.0, 0.95, 0.1),
        L_HEEL: (0.06, 0.955, -0.1), R_HEEL: (-0.015, 0.975, 0.1),
        L_TOE: (0.12, 0.965, -0.1), R_TOE: (0.04, 0.985, 0.1),
    }


def _to_image(pts: dict) -> dict[int, tuple[float, float, float]]:
    """Rotate head-up body so the head points left, scale onto the bed (pixel coords)."""
    out = {}
    scale, cx, cy = 900.0, 640.0, 360.0
    for i, (x, y, z) in pts.items():
        u, v = (x - 0.0) * scale, (y - 0.5) * scale
        out[i] = (cx + v, cy - u, z)   # proper rotation (keeps left/right handedness)
    return out


def _landmarks(t: float) -> np.ndarray:
    lm = np.zeros((33, 4), np.float32)
    for i, (x, y, z) in _to_image(_body_points(t)).items():
        lm[i] = (x / W, y / H, z, 0.97)
    return lm


LIMBS = [(L_SH, L_ELB, 34), (R_SH, R_ELB, 30), (L_HIP, L_KNEE, 52), (R_HIP, R_KNEE, 48),
         (L_KNEE, L_ANK, 38), (R_KNEE, R_ANK, 36), (L_ANK, L_TOE, 22), (R_ANK, R_TOE, 22)]


def _px(lm, i):
    return int(lm[i, 0] * W), int(lm[i, 1] * H)


def _silhouette(lm: np.ndarray) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for a, b, w in LIMBS:
        cv2.line(m, _px(lm, a), _px(lm, b), 255, w)
    torso = np.array([_px(lm, i) for i in (L_SH, R_SH, R_HIP, L_HIP)], np.int32)
    cv2.fillConvexPoly(m, cv2.convexHull(np.vstack([torso, torso + [0, 34], torso - [0, 34]])), 255)
    cv2.ellipse(m, _px(lm, NOSE), (62, 52), 0, 0, 360, 255, -1)
    return m


def wound_center(lm: np.ndarray) -> tuple[int, int]:
    """Over the sacrum (midway between the hips)."""
    x = int((lm[L_HIP, 0] + lm[R_HIP, 0]) / 2 * W)
    y = int((lm[L_HIP, 1] + lm[R_HIP, 1]) / 2 * H)
    return x, y


def wound_poly(lm: np.ndarray) -> np.ndarray:
    cx, cy = wound_center(lm)
    a = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    r = 1 + 0.12 * np.sin(3 * a) + 0.06 * np.cos(5 * a)
    return np.stack([cx + 30 * r * np.cos(a), cy + 21 * r * np.sin(a)], 1).astype(np.float32)


class DemoFeed:
    """Camera stand-in: read() returns (ok, frame) like cv2.VideoCapture."""

    def __init__(self, scenario: str = "normal", fps: float = 15.0):
        self.scenario = scenario
        self.fps = fps
        self.t0 = time.time()
        self.n = 0
        rng = np.random.default_rng(7)
        bed = np.full((H, W, 3), (222, 226, 230), np.uint8)              # sheet, BGR
        cv2.rectangle(bed, (0, 0), (W, 46), (58, 60, 62), -1)            # floor / bed frame
        cv2.rectangle(bed, (0, H - 46), (W, H), (58, 60, 62), -1)
        for k in range(14):                                               # sheet creases
            x = int(rng.uniform(150, 1250))
            cv2.line(bed, (x, 60), (x + int(rng.uniform(-60, 60)), H - 60), (208, 212, 217), 2)
        cv2.rectangle(bed, (40, 150), (230, 570), (238, 240, 242), -1)    # pillow
        noise = rng.normal(0, 3, bed.shape).astype(np.int16)
        self.bed = np.clip(bed.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def isOpened(self):
        return True

    def read(self):
        target = self.t0 + self.n / self.fps
        delay = target - time.time()
        if delay > 0:
            time.sleep(delay)
        self.n += 1
        t = time.time() - self.t0
        lm = _landmarks(t)
        frame = self.bed.copy()
        sil = _silhouette(lm)
        gown = np.zeros_like(frame)
        gown[:] = (196, 178, 150)                                          # pale blue gown
        frame[sil > 0] = gown[sil > 0]
        for i in (L_ANK, R_ANK, L_TOE, R_TOE):
            cv2.circle(frame, _px(lm, i), 16, (122, 150, 190), -1)        # feet
        cv2.ellipse(frame, _px(lm, NOSE), (58, 48), 0, 0, 360, (96, 120, 160), -1)   # head
        cv2.ellipse(frame, _px(lm, NOSE), (58, 48), 0, 180, 300, (40, 44, 52), -1)   # hair
        if self.scenario == "normal":
            cx, cy = wound_center(lm)
            cv2.ellipse(frame, (cx, cy), (52, 40), 0, 0, 360, (128, 152, 196), -1)   # exposed skin
            cv2.fillPoly(frame, [wound_poly(lm).astype(np.int32)], (52, 52, 178))    # granulation
            cv2.ellipse(frame, (cx - 8, cy - 5), (11, 7), 20, 0, 360, (90, 205, 222), -1)  # slough
            cv2.ellipse(frame, (cx + 13, cy + 6), (5, 4), 0, 0, 360, (28, 30, 36), -1)     # eschar
            cv2.ellipse(frame, (cx, cy), (36, 27), 0, 0, 360, (98, 112, 205), 3)           # rim redness
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        return True, frame

    def release(self):
        pass


class DemoPose:
    """Pose model stand-in matching DemoFeed."""

    def __init__(self, feed: DemoFeed):
        self.feed = feed

    def __call__(self, frame, ts_ms=None) -> PoseResult:
        lm = _landmarks(time.time() - self.feed.t0)
        return PoseResult(lm, (_silhouette(lm) / 255.0).astype(np.float32))

    def close(self):
        pass


class DemoWorker:
    """Wound worker stand-in with scripted scan behaviour per scenario."""

    def __init__(self, feed: DemoFeed):
        import threading
        self.feed = feed
        self.lock = threading.Lock()
        self.result = None
        self.running = True
        self.enabled = True
        s = feed.scenario
        if s == "empty":
            self.classifier = {"state": "loading", "label": "", "conf": 0.0, "detail": ""}
        elif s == "error":
            self.classifier = {"state": "unavailable", "label": "", "conf": 0.0, "detail":
                               "Could not reach huggingface.co to download yolo/Binary_YOLOv11s.pt "
                               "(MrCzaro/Pressure_sore_classifier_YOLO). Check the network or copy the "
                               "weights into ~/.cache/huggingface manually."}
        else:
            self.classifier = {"state": "ready", "label": "pressure_sore", "conf": 0.91, "detail": ""}
        self.scan = {"state": "idle", "detail": "", "started": None}
        self._scan_until = None

    @property
    def presence_text(self):
        return self.classifier.get("label", "")

    def push(self, frame):
        if self._scan_until and time.time() >= self._scan_until:
            self._scan_until = None
            if self.feed.scenario == "error":
                self.scan = {"state": "error", "started": None, "detail":
                             "Ollama is not running. Open the Ollama app, or run: ollama serve"}
            elif self.feed.scenario == "empty":
                self.scan = {"state": "none", "detail": "", "started": None}
                with self.lock:
                    self.result = False
            else:
                self.scan = {"state": "found", "detail": "Stage III", "started": None}
                with self.lock:
                    self.result = demo_finding(_landmarks(time.time() - self.feed.t0))

    def take_result(self):
        with self.lock:
            r, self.result = self.result, None
            return r

    def request_scan(self):
        if self.scan["state"] == "scanning":
            return False
        self.scan = {"state": "scanning", "detail": "", "started": time.time()}
        self._scan_until = time.time() + (1.2 if self.feed.scenario == "error" else 3.5)
        return True


def demo_finding(lm) -> WoundFinding:
    return WoundFinding(wound_poly(lm), "pressure injury", "Stage III", True, "moderate", 0.82)


def seed_session(engine, scenario: str) -> None:
    """Back-date the session so the panels show realistic history."""
    if getattr(engine.mat, "simulate", False):
        from ..sensors.mat import simulated_frame
        g = simulated_frame(0.0, engine.mat.w, engine.mat.h)
        engine.pressure.load[:] = (g >= engine.pressure.threshold) * (40 + 70 * g)   # up to ~110 min at the sacrum
    now = time.time()
    mon = engine.monitor
    if scenario == "empty":
        engine.log.write("session", "Session started. Camera 0, 1280 x 720, turn interval 120 min")
        return
    from ..patient.posture import RIGHT, SUPINE
    mon.posture, mon.since = RIGHT, now - 104 * 60
    mon.events = [
        {"time": now - 6.4 * 3600, "from": "unknown", "to": SUPINE, "held_min": 0.0, "source": "auto"},
        {"time": now - 4.2 * 3600, "from": SUPINE, "to": "left lateral", "held_min": 132.0, "source": "manual"},
        {"time": now - 104 * 60, "from": "left lateral", "to": RIGHT, "held_min": 118.3, "source": "auto"},
    ]
    engine._n_events = len(mon.events)
    mon.loads.update({"greater trochanter R": 98.0, "shoulder R": 101.5, "ear R": 87.0, "knee R": 76.2,
                      "ankle R": 64.0, "elbow R": 22.5, "sacrum": 41.0, "heel L": 12.0, "heel R": 14.5})
    mon.wound_zones.add("sacrum")
    engine.movement.last_move = now - 38 * 60
    if scenario == "normal":
        h = engine.history
        h.records = {}
        day = 24 * 3600
        for d, area, push, gran, slough in [(21, 9.8, 13, 0.52, 0.31), (14, 8.9, 12, 0.6, 0.24),
                                            (7, 8.1, 12, 0.66, 0.2)]:
            h.add("sacrum", "Stage III", {"area_cm2": area, "length_cm": area ** 0.5 * 1.3,
                                         "width_cm": area ** 0.5 / 1.3, "push": {"total": push},
                                         "tissue": {"granulation": gran, "slough": slough, "necrotic": 0.05,
                                                    "epithelial": 0.04, "other": 1 - gran - slough - 0.09}},
                  at=now - d * day)
        h.add("heel L", "Stage I", {"area_cm2": 2.2, "push": {"total": 5}}, at=now - 12 * day)
        h.add("heel L", "Stage I", {"area_cm2": 1.1, "push": {"total": 4}}, at=now - 5 * day)
    log = engine.log
    log.recent.clear()
    for ago, kind, text in [
        (6.5 * 3600, "session", "Session started. Camera 0, 1280 x 720, turn interval 120 min"),
        (6.4 * 3600, "posture", "unknown to supine after 0.0 min (auto)"),
        (5.1 * 3600, "alert", "Head of bed above 30 deg: shear on sacrum - lower if allowed"),
        (4.2 * 3600, "posture", "supine to left lateral after 132.0 min (manual)"),
        (4.2 * 3600 - 40, "touch", "turn"),
        (2.9 * 3600, "scan", "No wound found in the frame"),
        (104 * 60, "posture", "left lateral to right lateral after 118.3 min (auto)"),
        (61 * 60, "wound_site", "Marked sacrum as an existing wound site"),
        (38 * 60, "alert", "Side tilt ~71 deg: use a 30 deg tilt to spare the trochanter | No movement for 30 min"),
        (12 * 60, "scan", "Scan not started: Wound models are off (started with --no-wound). Restart without "
                          "--no-wound and make sure Ollama is running with gemma4:e4b pulled."),
    ]:
        log.recent.append({"time": now - ago, "kind": kind, "text": text})
    if scenario == "normal":
        engine.set_finding(demo_finding(_landmarks(0.0)))
