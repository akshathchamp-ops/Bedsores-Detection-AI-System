"""Patient posture, pressure zones and repositioning timer.

Everything here works on a (33, 4) array of MediaPipe pose landmarks:
columns are x, y (normalized 0..1), z (relative depth, smaller = closer to camera)
and visibility (0..1). It has no camera or model dependency, so it is unit-testable.

The default camera placement is overhead (looking down at the bed). Posture rules:
- shoulders/hips not visible            -> unknown
- trunk bent at the hips (< ~135 deg)    -> sitting (head of bed raised or seated)
- shoulder width small vs torso length   -> lateral; the side nearer the camera is up
- otherwise                              -> supine or prone, voted by face visibility and
                                            body chirality (left/right shoulder order)
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

# MediaPipe pose landmark indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 2, 5, 7, 8
L_SH, R_SH, L_ELB, R_ELB = 11, 12, 13, 14
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32

SUPINE, PRONE = "supine", "prone"
LEFT, RIGHT = "left lateral", "right lateral"  # = lying ON the left / right side
SITTING, UNKNOWN = "sitting", "unknown"
POSTURES = (SUPINE, PRONE, LEFT, RIGHT, SITTING)

VIS = 0.5             # landmark visibility needed to trust it
LATERAL_RATIO = 0.42  # shoulder width / torso length below this = on a side
SIT_ANGLE = 135.0     # trunk-thigh angle (degrees) below this = sitting


def _pt(lm, i, aspect):
    return np.array([lm[i, 0] * aspect, lm[i, 1]], np.float64)


def _mid(lm, i, j, aspect):
    return (_pt(lm, i, aspect) + _pt(lm, j, aspect)) / 2


def _angle(a, b, c):
    """Angle at b, in degrees, between b->a and b->c."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


@dataclass
class PostureReading:
    label: str
    confidence: float
    features: dict = field(default_factory=dict)


def classify_posture(lm: np.ndarray | None, aspect: float = 1.0) -> PostureReading:
    """Classify one frame of landmarks. `aspect` = image width / height."""
    if lm is None or len(lm) < 33:
        return PostureReading(UNKNOWN, 0.0)
    lm = np.asarray(lm, np.float64)
    vis = lm[:, 3]
    if min(vis[[L_SH, R_SH, L_HIP, R_HIP]]) < VIS:
        return PostureReading(UNKNOWN, 0.0)

    sh_w = np.linalg.norm(_pt(lm, L_SH, aspect) - _pt(lm, R_SH, aspect))
    mid_sh, mid_hip = _mid(lm, L_SH, R_SH, aspect), _mid(lm, L_HIP, R_HIP, aspect)
    torso = np.linalg.norm(mid_sh - mid_hip)
    if torso < 1e-6:
        return PostureReading(UNKNOWN, 0.0)
    ratio = sh_w / torso
    feats = {"shoulder_torso_ratio": round(ratio, 3)}

    # Sitting: trunk bent relative to the thighs
    if min(vis[[L_KNEE, R_KNEE]]) >= VIS:
        hip_angle = _angle(mid_sh, mid_hip, _mid(lm, L_KNEE, R_KNEE, aspect))
        feats["hip_angle"] = round(hip_angle, 1)
        if hip_angle < SIT_ANGLE:
            conf = min(1.0, 0.6 + (SIT_ANGLE - hip_angle) / 90)
            return PostureReading(SITTING, conf, feats)

    if ratio < LATERAL_RATIO:
        # The shoulder/hip nearer the camera (smaller z) is the upper side.
        z_left = lm[L_SH, 2] + lm[L_HIP, 2]
        z_right = lm[R_SH, 2] + lm[R_HIP, 2]
        feats["z_left_minus_right"] = round(z_left - z_right, 3)
        label = RIGHT if z_left < z_right else LEFT
        conf = min(1.0, 0.55 + (LATERAL_RATIO - ratio) / LATERAL_RATIO * 0.45
                   + min(abs(z_left - z_right), 0.4) * 0.5)
        return PostureReading(label, conf, feats)

    # Supine vs prone. Chirality: facing the camera, the patient's right shoulder
    # (image left) -> left shoulder runs clockwise against the head->hips direction.
    r2l = _pt(lm, L_SH, aspect) - _pt(lm, R_SH, aspect)
    down = mid_hip - mid_sh
    chir = float(np.sign(r2l[0] * down[1] - r2l[1] * down[0]))
    face = float(np.mean(vis[[NOSE, L_EYE, R_EYE]]))
    vote = chir + (1.0 if face >= 0.6 else -1.0 if face < 0.3 else 0.0)
    feats.update(chirality=chir, face_visibility=round(face, 2))
    if vote == 0:
        vote = 1.0 if face >= 0.45 else -1.0
    label = SUPINE if vote > 0 else PRONE
    conf = 0.9 if abs(vote) >= 2 else 0.65
    return PostureReading(label, conf, feats)


class PostureSmoother:
    """Majority vote over recent frames so the label does not flicker."""

    def __init__(self, window: int = 30, min_share: float = 0.6):
        self.buf: deque[str] = deque(maxlen=window)
        self.min_share = min_share
        self.current = UNKNOWN

    def update(self, label: str) -> str:
        self.buf.append(label)
        top, n = Counter(self.buf).most_common(1)[0]
        if n / len(self.buf) >= self.min_share and top != UNKNOWN:
            self.current = top
        elif top == UNKNOWN and n == len(self.buf):
            self.current = UNKNOWN
        return self.current


# --- pressure zones -------------------------------------------------------
# Weight-bearing bony prominences per posture (NPIAP / EPUAP guidance).
# Each zone: (name, landmark indices averaged, optional (index, weight) blend).

def _lateral(side, ear, sh, elb, hip, knee, ank):
    return [(f"ear {side}", [ear]), (f"shoulder {side}", [sh]), (f"elbow {side}", [elb]),
            (f"greater trochanter {side}", [hip]), (f"knee {side}", [knee]), (f"ankle {side}", [ank])]


ZONES = {
    SUPINE: [("occiput", [L_EAR, R_EAR]), ("scapula L", [L_SH], (L_HIP, 0.15)),
             ("scapula R", [R_SH], (R_HIP, 0.15)), ("elbow L", [L_ELB]), ("elbow R", [R_ELB]),
             ("sacrum", [L_HIP, R_HIP]), ("heel L", [L_HEEL]), ("heel R", [R_HEEL])],
    PRONE: [("forehead / face", [NOSE]), ("chest", [L_SH, R_SH], (L_HIP, 0.25)),
            ("iliac crest L", [L_HIP]), ("iliac crest R", [R_HIP]),
            ("knee L", [L_KNEE]), ("knee R", [R_KNEE]), ("toes L", [L_TOE]), ("toes R", [R_TOE])],
    LEFT: _lateral("L", L_EAR, L_SH, L_ELB, L_HIP, L_KNEE, L_ANK),
    RIGHT: _lateral("R", R_EAR, R_SH, R_ELB, R_HIP, R_KNEE, R_ANK),
    SITTING: [("sacrum", [L_HIP, R_HIP]), ("ischial tuberosity L", [L_HIP]),
              ("ischial tuberosity R", [R_HIP]), ("scapula L", [L_SH]), ("scapula R", [R_SH]),
              ("heel L", [L_HEEL]), ("heel R", [R_HEEL])],
}


def pressure_zones(lm: np.ndarray | None, posture: str) -> list[tuple[str, tuple[float, float]]]:
    """Return [(zone name, (x, y) normalized)] for visible zones of this posture."""
    if lm is None or posture not in ZONES:
        return []
    lm = np.asarray(lm, np.float64)
    out = []
    for zone in ZONES[posture]:
        name, idx = zone[0], zone[1]
        if min(lm[idx, 3]) < VIS * 0.6:
            continue
        p = lm[idx, :2].mean(axis=0)
        if len(zone) > 2:
            j, w = zone[2]
            p = p * (1 - w) + lm[j, :2] * w
        out.append((name, (float(p[0]), float(p[1]))))
    return out


def nearest_zone(point, lm: np.ndarray | None, max_dist: float = 0.15, posture: str | None = None) -> str | None:
    """Name the body zone nearest a normalized point (e.g. a wound centre).

    With a posture, only that posture's zones plus the back-lying (supine) anatomy are
    considered, so a sacral wound is not labelled with a front-only zone such as the
    iliac crest. Several zones share the hip landmark; the supine names win ties.
    """
    if lm is None:
        return None
    best, best_d = None, max_dist
    search = POSTURES if posture is None or posture not in ZONES else (SUPINE, posture)
    for posture in search:
        for name, (x, y) in pressure_zones(lm, posture):
            d = float(np.hypot(point[0] - x, point[1] - y))
            if d < best_d:
                best, best_d = name, d
    return best


# --- repositioning ----------------------------------------------------------

class RepositionMonitor:
    """Tracks time in the current posture and per-zone pressure load.

    Load rises 1 unit per minute while a zone bears weight and recovers at
    `recovery` units per minute when off-loaded. Risk = load / turn interval.
    A posture change counts as a turn once held for `confirm_s` seconds.
    """

    def __init__(self, turn_interval_min: float = 120.0, recovery: float = 2.0,
                 confirm_s: float = 60.0, clock=time.time):
        self.interval = turn_interval_min
        self.recovery = recovery
        self.confirm_s = confirm_s
        self.clock = clock
        self.posture = UNKNOWN
        self.since = clock()
        self.loads: dict[str, float] = {}
        self.events: list[dict] = []
        self._pending: tuple[str, float] | None = None
        self._last = clock()
        self.wound_zones: set[str] = set()  # zones with an existing pressure injury / wound

    def update(self, posture: str) -> None:
        now = self.clock()
        dt_min = max(0.0, now - self._last) / 60.0
        self._last = now

        loaded = {z[0] for z in ZONES.get(self.posture, [])}
        for name in loaded:
            self.loads[name] = self.loads.get(name, 0.0) + dt_min
        for name in list(self.loads):
            if name not in loaded:
                self.loads[name] = max(0.0, self.loads[name] - self.recovery * dt_min)

        if posture == UNKNOWN or posture == self.posture:
            self._pending = None
            return
        if self._pending is None or self._pending[0] != posture:
            self._pending = (posture, now)
        elif now - self._pending[1] >= self.confirm_s:
            self._commit(posture, self._pending[1], "auto")

    def _commit(self, posture: str, at: float, source: str) -> None:
        self.events.append({"time": at, "from": self.posture, "to": posture,
                            "held_min": round((at - self.since) / 60.0, 1), "source": source})
        self.posture, self.since, self._pending = posture, at, None

    def log_manual_turn(self, posture: str | None = None) -> None:
        self._commit(posture or self.posture, self.clock(), "manual")

    @property
    def minutes_in_posture(self) -> float:
        return (self.clock() - self.since) / 60.0

    @property
    def minutes_until_turn(self) -> float:
        return self.interval - self.minutes_in_posture

    @property
    def turn_due(self) -> bool:
        return self.posture != UNKNOWN and self.minutes_until_turn <= 0

    def risk(self, zone: str) -> float:
        """Load relative to the turn interval; a zone that already has a wound counts double."""
        r = self.loads.get(zone, 0.0) / self.interval
        return r * 2.0 if zone in self.wound_zones else r

    @property
    def loaded_wounds(self) -> list[str]:
        """Existing wounds the patient is lying on right now (should be off-loaded)."""
        return sorted(self.wound_zones & {z[0] for z in ZONES.get(self.posture, [])})

    def suggest_next(self) -> str:
        """Next posture: never one that loads an existing wound; then least accumulated load."""
        options = [p for p in (SUPINE, LEFT, RIGHT, PRONE) if p != self.posture]
        safe = [p for p in options if not self.wound_zones & {z[0] for z in ZONES[p]}]
        if safe:
            options = safe
        # prone is a last resort (poorly tolerated, face/chest load)
        return min(options, key=lambda p: (p == PRONE, sum(self.loads.get(z[0], 0.0) for z in ZONES[p])))


def risk_color(risk: float) -> tuple[int, int, int]:
    """BGR colour: green below 60 %, amber below 100 %, red at or above."""
    if risk < 0.6:
        return (80, 200, 80)
    if risk < 1.0:
        return (0, 170, 255)
    return (40, 40, 255)


# --- bedsore-specific geometry --------------------------------------------

class BodyGeometry:
    """Estimates side-tilt and head-of-bed elevation from an overhead camera.

    Viewed from above, a body tilted by angle t shows shoulders narrowed by cos(t),
    and a trunk raised by angle e appears shortened by cos(e). The flat-lying
    reference ratios are learned as a high percentile of what has been seen,
    starting from typical adult proportions.

    Guidance this supports (NPIAP/EPUAP 2019):
      - side-lying at about 30 degrees tilt, not 90 (which loads the trochanter)
      - head of bed at or below 30 degrees unless contraindicated (shear on the sacrum)
    """

    def __init__(self, flat_shoulder_ratio: float = 0.85, flat_trunk_thigh: float = 1.25, history: int = 900):
        self.sh_hist: deque[float] = deque([flat_shoulder_ratio], maxlen=history)
        self.tt_hist: deque[float] = deque([flat_trunk_thigh], maxlen=history)

    def update(self, lm: np.ndarray | None, aspect: float = 1.0, posture: str | None = None) -> dict:
        """With a posture, the flat-lying references only learn from flat positions
        (shoulder width from supine/prone, trunk length from anything but sitting)."""
        if lm is None:
            return {}
        lm = np.asarray(lm, np.float64)
        if min(lm[[L_SH, R_SH, L_HIP, R_HIP], 3]) < VIS:
            return {}
        mid_sh, mid_hip = _mid(lm, L_SH, R_SH, aspect), _mid(lm, L_HIP, R_HIP, aspect)
        torso = np.linalg.norm(mid_sh - mid_hip)
        if torso < 1e-6:
            return {}
        out = {}
        ratio = np.linalg.norm(_pt(lm, L_SH, aspect) - _pt(lm, R_SH, aspect)) / torso
        if posture is None or posture in (SUPINE, PRONE):
            self.sh_hist.append(ratio)
        ref = float(np.percentile(self.sh_hist, 95))
        out["tilt_deg"] = float(np.degrees(np.arccos(np.clip(ratio / ref, 0, 1))))
        if min(lm[[L_KNEE, R_KNEE], 3]) >= VIS:
            thigh = np.linalg.norm(mid_hip - _mid(lm, L_KNEE, R_KNEE, aspect))
            if thigh > 1e-6:
                tt = torso / thigh
                if posture is None or posture in (SUPINE, PRONE, LEFT, RIGHT):
                    self.tt_hist.append(tt)
                ref_tt = float(np.percentile(self.tt_hist, 95))
                out["head_of_bed_deg"] = float(np.degrees(np.arccos(np.clip(tt / ref_tt, 0, 1))))
        return out


def posture_warnings(posture: str, geom: dict, mon: "RepositionMonitor | None" = None,
                     still_min: float | None = None) -> list[str]:
    """Bedsore-prevention warnings for the current position."""
    w = []
    if posture in (LEFT, RIGHT) and geom.get("tilt_deg", 0) > 60:
        w.append(f"Side tilt ~{geom['tilt_deg']:.0f} deg: use a 30 deg tilt to spare the trochanter")
    if geom.get("head_of_bed_deg", 0) > 30 or posture == SITTING:
        w.append("Head of bed above 30 deg: shear on sacrum - lower if allowed")
    if mon is not None:
        for z in mon.loaded_wounds:
            w.append(f"Lying on existing wound at {z} - off-load now")
        if mon.turn_due:
            w.append(f"Turn overdue: reposition to {mon.suggest_next()}")
    if still_min is not None and still_min >= 30:
        w.append(f"No movement for {still_min:.0f} min")
    return w


class MovementTracker:
    """Minutes since the patient last moved noticeably (immobility is a major bedsore risk)."""

    def __init__(self, threshold: float = 0.04, clock=time.time):
        self.threshold = threshold  # mean landmark shift, in torso lengths
        self.clock = clock
        self.prev: np.ndarray | None = None
        self.last_move = clock()
        self.moves = 0

    def update(self, lm: np.ndarray | None) -> float:
        if lm is not None:
            lm = np.asarray(lm, np.float64)
            vis = lm[:, 3] >= VIS
            torso = np.linalg.norm(lm[[L_SH, R_SH], :2].mean(0) - lm[[L_HIP, R_HIP], :2].mean(0))
            if self.prev is not None and torso > 1e-6:
                both = vis & (self.prev[:, 3] >= VIS)
                if both.sum() >= 6:
                    shift = np.linalg.norm(lm[both, :2] - self.prev[both, :2], axis=1).mean() / torso
                    if shift >= self.threshold:
                        self.last_move = self.clock()
                        self.moves += 1
            self.prev = lm
        return self.minutes_still

    @property
    def minutes_still(self) -> float:
        return (self.clock() - self.last_move) / 60.0
