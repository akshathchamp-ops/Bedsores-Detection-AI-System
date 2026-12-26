"""The per-frame pipeline shared by the projector app (derma) and the web UI (derma-ui).

Engine.step(frame) runs pose, posture, outline, pressure zones, repositioning,
bedsore checks and wound tracking, and returns a FrameState. Models are injected,
so a demo source can stand in for the camera and the pose model.
"""

from __future__ import annotations

import csv
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .patient.animals import PRESSURE_POINTS, TURN_MINUTES, AnimalTracker, AnimalWorker, animal_warnings
from .patient.body import OutlineExtractor
from .sensors.mat import MatReader, PressureModel, estimate_grid, load_warnings
from .vision import PoseResult
from .patient.guidance import check_position, guide_for, trunk_twist
from .patient.posture import (UNKNOWN, ZONES, BodyGeometry, MovementTracker, PostureReading,
                              PostureSmoother, RepositionMonitor, classify_posture, nearest_zone,
                              posture_warnings, pressure_zones)
from .wounds.assess import assess
from .wounds.detect import BINARY_WEIGHTS, WoundFinding, refine, track
from .wounds.history import WoundHistory


class SessionLog:
    """CSV session log plus the recent events kept in memory for the UI."""

    def __init__(self, folder: str | Path = "logs", keep: int = 200):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with self.path.open("w", newline="") as f:
            csv.writer(f).writerow(["time", "event", "detail"])
        self.recent: deque[dict] = deque(maxlen=keep)

    def write(self, event: str, detail: str = "", at: float | None = None) -> None:
        t = at if at is not None else time.time()
        self.recent.append({"time": t, "kind": event, "text": detail})
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([datetime.fromtimestamp(t).isoformat(timespec="seconds"), event, detail])


class WoundWorker:
    """Background YOLO presence checks and on-demand Gemma scans.

    classifier: off | loading | ready | unavailable      scan: idle | scanning | found | none | error
    """

    def __init__(self, enabled: bool):
        self.lock = threading.Lock()
        self.frame = None
        self.result = None        # None: nothing new, False: no wound, WoundFinding: new finding
        self.classifier = {"state": "loading" if enabled else "off", "label": "", "conf": 0.0, "detail": ""}
        self.scan = {"state": "idle", "detail": "", "started": None}
        self.scan_requested = False
        self.running = True
        self.enabled = enabled
        if enabled:
            threading.Thread(target=self._presence_loop, daemon=True).start()
            threading.Thread(target=self._scan_loop, daemon=True).start()

    def push(self, frame):
        with self.lock:
            self.frame = frame

    def take_result(self):
        with self.lock:
            r, self.result = self.result, None
            return r

    def request_scan(self) -> bool:
        if not self.enabled:
            self.scan = {"state": "error", "detail": "Wound models are off (started with --no-wound).",
                         "started": None}
            return False
        if self.scan["state"] == "scanning":
            return False
        self.scan_requested = True
        return True

    def _get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    @property
    def presence_text(self) -> str:
        c = self.classifier
        if c["state"] == "ready" and c["label"]:
            return f"Bedsore classifier: {c['label']} {c['conf']:.2f}"
        return {"off": "Wound models off", "loading": "Bedsore classifier loading",
                "unavailable": f"Bedsore classifier unavailable: {c['detail'][:50]}"}.get(c["state"], "")

    def _presence_loop(self):
        try:
            from .wounds.detect import YoloEnsemble
            model = YoloEnsemble(BINARY_WEIGHTS, tta=False)
        except Exception as e:
            self.classifier = {"state": "unavailable", "label": "", "conf": 0.0, "detail": str(e)}
            return
        while self.running:
            f = self._get()
            if f is None:
                time.sleep(0.05)
                continue
            label, conf, _ = model.top(f)
            self.classifier = {"state": "ready", "label": label, "conf": conf, "detail": ""}
            time.sleep(0.2)

    def _scan_loop(self):
        from .wounds.detect import gemma_outline
        while self.running:
            if not self.scan_requested:
                time.sleep(0.05)
                continue
            self.scan_requested = False
            f = self._get()
            if f is None:
                continue
            self.scan = {"state": "scanning", "detail": "", "started": time.time()}
            try:
                res = gemma_outline(f)
                with self.lock:
                    self.result = res if res else False
                self.scan = {"state": "found" if res else "none", "detail": res.label if res else "",
                             "started": None}
            except (Exception, SystemExit) as e:
                self.scan = {"state": "error", "detail": str(e), "started": None}


@dataclass
class FrameState:
    shape: tuple[int, int]
    time: float
    landmarks: np.ndarray | None = None
    outline: np.ndarray | None = None
    reading: PostureReading = field(default_factory=lambda: PostureReading(UNKNOWN, 0.0))
    posture: str = UNKNOWN
    geometry: dict = field(default_factory=dict)
    still_min: float = 0.0
    zones: list = field(default_factory=list)
    wound: WoundFinding | None = None
    wound_zone: str | None = None
    assessment: dict | None = None
    trend: dict | None = None
    warnings: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    animals: list = field(default_factory=list)
    animal_species: str | None = None
    animal_still_min: float = 0.0
    mat_regions: list = field(default_factory=list)


class Engine:
    def __init__(self, pose, worker=None, turn_minutes: float = 120.0, px_per_cm: float | None = None,
                 wound_sites=(), log_dir: str | Path = "logs", clock=time.time, animals=None, mat=None):
        self.pose = pose
        self.worker = worker or WoundWorker(False)
        self.animals = animals or AnimalWorker(False)
        self.animal_tracker = AnimalTracker(clock=clock)
        self._animal_seq = -1
        self._animal_logged: str | None = None
        self._animal_list: list = []
        self.mat = mat or MatReader(None)
        self.pressure = PressureModel(self.mat.w, self.mat.h, lower_only=getattr(self.mat, "lower_only", True))
        self._mat_seq = -1
        self._mat_status = self.mat.status
        self._load_posture: str | None = None   # one-sensor mat: the last position the camera saw
        self._in_bed: bool | None = None
        self._load_shape: np.ndarray | None = None   # its map at full load, easing from one position to the next
        self._load_shape_at = 0.0
        self.clock = clock
        self.smoother = PostureSmoother()
        self.monitor = RepositionMonitor(turn_minutes, clock=clock)
        self.monitor.wound_zones.update(wound_sites)
        self.geometry = BodyGeometry()
        self.movement = MovementTracker(clock=clock)
        self.outliner = OutlineExtractor()
        self.log = SessionLog(log_dir)
        self.history = WoundHistory(Path(log_dir) / "wound_history.json", clock=clock)
        self.px_per_cm = px_per_cm
        self.wound: WoundFinding | None = None
        self.assessment = self.trend = None
        self.prev_gray = None
        self.n = 0
        self.t0 = clock()
        self._n_events = 0
        self._alert_times: dict[str, float] = {}
        self.last: FrameState | None = None
        self.pose_filter = None      # optional: picks the real person among several poses (screen guard)
        self.reflection = None       # optional: f(points 0..1) -> True if they lie on the TV showing Derma
        self.last_mask = None        # person mask of the last frame (frame size, 0..1)
        self.last_landmarks = None   # the real person's pose landmarks of the last frame

    # --- actions -----------------------------------------------------------
    def request_scan(self) -> bool:
        ok = self.worker.request_scan()
        self.log.write("scan", "Wound scan requested" if ok else "Scan not started: " + self.worker.scan["detail"])
        return ok

    def log_turn(self) -> None:
        posture = self.last.posture if self.last else UNKNOWN
        self.monitor.log_manual_turn(posture)

    def add_wound_site(self, site: str) -> None:
        self.monitor.wound_zones.add(site)
        self.log.write("wound_site", f"Marked {site} as an existing wound site")

    def clear_wound(self) -> None:
        self.wound = self.assessment = self.trend = None

    def set_finding(self, finding: WoundFinding | None) -> None:
        """Hand a finding to the engine as if a scan had just returned it."""
        with self.worker.lock:
            self.worker.result = finding if finding is not None else False

    # --- per frame ---------------------------------------------------------
    def step(self, frame: np.ndarray, now: float | None = None) -> FrameState:
        now = self.clock() if now is None else now
        self.n += 1
        fh, fw = frame.shape[:2]
        aspect = fw / fh
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.worker.push(frame)
        self.animals.push(frame)

        res = self.pose(frame, int((now - self.t0) * 1000))
        if self.pose_filter is not None and res.landmarks is not None:
            cands = getattr(res, "candidates", None) or [(res.landmarks, res.mask)]
            pick = self.pose_filter(cands, (fh, fw))
            res = PoseResult(*cands[pick], cands) if pick is not None else PoseResult(None, None, cands)
        self.last_mask, self.last_landmarks = res.mask, res.landmarks
        reading = classify_posture(res.landmarks, aspect)
        posture = self.smoother.update(reading.label)
        self.monitor.update(posture)
        geom = self.geometry.update(res.landmarks, aspect, posture)
        still = self.movement.update(res.landmarks)
        outline = self.outliner.update(res.mask)
        zones = pressure_zones(res.landmarks, posture)

        pending = self.worker.take_result()
        new_scan = False
        if pending is False:
            self.clear_wound()
            self.log.write("scan", "No wound found in the frame")
        elif pending is not None:
            self.wound = pending.moved(refine(frame, pending.poly))
            new_scan = True
        elif self.wound is not None and self.prev_gray is not None:
            poly = track(self.prev_gray, gray, self.wound.poly)
            if self.n % 15 == 0:
                poly = refine(frame, poly)
            self.wound = self.wound.moved(poly)
        self.prev_gray = gray

        wound_zone = None
        if self.wound is not None:
            c = self.wound.poly.mean(axis=0)
            wound_zone = nearest_zone((c[0] / fw, c[1] / fh), res.landmarks, posture=posture)
            if new_scan or self.n % 15 == 0:
                self.assessment = assess(frame, self.wound.poly, self.px_per_cm, self.wound.exudate)
            if new_scan:
                site = wound_zone or "unspecified site"
                if wound_zone and (self.wound.is_pressure_injury or self.wound.is_open):
                    self.monitor.wound_zones.add(wound_zone)
                self.history.add(site, self.wound.label, self.assessment)
                self.trend = self.history.trend(site)
                push = self.assessment.get("push", {}).get("total")
                self.log.write("scan", f"{self.wound.label} ({self.wound.wound_type}) at {site}, "
                                       f"confidence {self.wound.confidence:.2f}" + (f", PUSH {push}" if push else ""))

        seq, found = self.animals.latest()
        if seq != self._animal_seq:
            self._animal_seq = seq
            if self.reflection is not None:      # an animal on the TV picture is not in the room
                found = [a for a in found if not self.reflection(np.array(
                    [[a.box[0], a.box[1]], [a.box[2], a.box[1]], [a.box[2], a.box[3]], [a.box[0], a.box[3]]]))]
            self._animal_list = found
            species = self.animal_tracker.update(found, now)
            if species != self._animal_logged:
                if species:
                    a = self.animal_tracker.main
                    conf = f", confidence {a.confidence:.2f}" if a and a.species == species else ""
                    self.log.write("animal", f"{species.capitalize()} detected{conf}", now)
                elif self._animal_logged:
                    self.log.write("animal", f"{self._animal_logged.capitalize()} out of view", now)
                self._animal_logged = species
        animal_species = self.animal_tracker.species
        animal_still = self.animal_tracker.still_minutes(now)

        warnings = posture_warnings(posture, geom, self.monitor, still)
        warnings += animal_warnings(animal_species, animal_still)

        seq, grid = self.mat.latest()
        load_mode = getattr(self.mat, "mode", "grid") == "load"
        if load_mode:                            # one load sensor: where its weight presses comes from the position
            if posture != UNKNOWN:
                self._load_posture = posture
            sensor = self.mat.load_now
            if seq != self._mat_seq:
                shape = estimate_grid(1.0, self._load_posture or "supine", self.pressure.w, self.pressure.h)
                old = self._load_shape
                if old is not None and old.shape == shape.shape and sensor.in_bed:   # glide over about a second
                    k = 1.0 - float(np.exp(-max(0.0, now - self._load_shape_at) / 0.5))
                    shape = old + (shape - old) * k
                self._load_shape, self._load_shape_at = shape, now
                grid = shape * float(sensor.level)
            if self._in_bed is not None and sensor.in_bed != self._in_bed:
                self.log.write("mat", "Bed sensor: someone is in the bed" if sensor.in_bed
                               else "Bed sensor: the bed is empty", now)
            self._in_bed = sensor.in_bed
        if grid is not None and grid.shape != (self.pressure.h, self.pressure.w):
            self.pressure = PressureModel(grid.shape[1], grid.shape[0],     # the mat turned out another size
                                          lower_only=getattr(self.mat, "lower_only", True))
        if grid is not None and seq != self._mat_seq:
            self._mat_seq = seq
            self.pressure.update(grid, now)
        status = self.mat.status
        if status != self._mat_status:
            if status in ("live", "simulated", "disconnected"):
                self.log.write("mat", {"live": f"Pressure mat connected on {self.mat.port}"
                                               + (f" ({self.mat.fmt})" if getattr(self.mat, "fmt", "") else ""),
                                       "simulated": "Pressure mat simulator running",
                                       "disconnected": f"Pressure mat not connected: {self.mat.detail}"}[status], now)
            self._mat_status = status
        mat_regions = []
        if status in ("live", "simulated", "stale"):
            mat_regions = self.pressure.summary(self.monitor.interval)
            warnings += self.pressure.warnings(self.monitor.interval, estimated=load_mode)
            if load_mode and posture == UNKNOWN:     # the camera can't see the patient: the bed sensor still can
                warnings += load_warnings(self.mat.load_now, self.monitor.interval, now)
        checks = check_position(posture, geom, trunk_twist(res.landmarks, aspect))

        for e in self.monitor.events[self._n_events:]:
            self.log.write("posture", f"{e['from']} to {e['to']} after {e['held_min']} min ({e['source']})", e["time"])
        self._n_events = len(self.monitor.events)
        # Log each distinct alert once (numbers ignored, so 77 vs 78 deg is the same alert),
        # and remind every 10 minutes while it stays active.
        active = {re.sub(r"[\d.~]+", "#", w): w for w in warnings}
        for key, text in active.items():
            last = self._alert_times.get(key)
            if last is None or now - last >= 600:
                self.log.write("alert", text, now)
                self._alert_times[key] = now
        for key in list(self._alert_times):
            if key not in active:
                del self._alert_times[key]

        self.last = FrameState((fh, fw), now, res.landmarks, outline, reading, posture, geom, still, zones,
                               self.wound, wound_zone, self.assessment, self.trend, warnings, checks,
                               self._animal_list, animal_species, animal_still, mat_regions)
        return self.last

    def close(self):
        self.worker.running = False
        self.animals.running = False
        self.mat.running = False
        if hasattr(self.pose, "close"):
            self.pose.close()


def _r(v, n=4):
    return None if v is None else round(float(v), n)


def state_dict(s: FrameState, eng: Engine) -> dict:
    """JSON-ready snapshot for the web UI. Coordinates are normalised to 0..1."""
    fh, fw = s.shape
    mon = eng.monitor
    lm = None
    if s.landmarks is not None:
        lm = [[_r(p[0]), _r(p[1]), _r(p[3], 2)] for p in s.landmarks]
    outline = None if s.outline is None else [[_r(x / fw), _r(y / fh)] for x, y in s.outline]
    zones = [{"name": n, "x": _r(x), "y": _r(y), "risk": _r(mon.risk(n), 3),
              "load_min": _r(mon.loads.get(n, 0.0), 1), "wound": n in mon.wound_zones} for n, (x, y) in s.zones]
    wound = None
    if s.wound is not None:
        f = s.wound
        wound = {"label": f.label, "type": f.wound_type, "stage": f.stage, "open": f.is_open,
                 "exudate": f.exudate, "confidence": _r(f.confidence, 2), "site": s.wound_zone,
                 "poly": [[_r(x / fw), _r(y / fh)] for x, y in f.poly],
                 "assessment": _clean(s.assessment), "trend": _clean(s.trend),
                 "history": [{"time": r["time"], "area": r.get("area_cm2", r.get("area_px"))}
                             for r in eng.history.records.get(s.wound_zone or "unspecified site", [])
                             if r.get("area_cm2", r.get("area_px")) is not None]}
    turning = mon.turn_due or bool(mon.loaded_wounds)
    target = mon.suggest_next() if turning else s.posture
    all_zone_loads = sorted(((n, l) for n, l in mon.loads.items() if l > 0.05), key=lambda t: -t[1])
    return {
        "frame": {"w": fw, "h": fh, "n": eng.n, "time": s.time},
        "posture": {"label": s.posture, "raw": s.reading.label, "confidence": _r(s.reading.confidence, 2),
                    "features": _clean(s.reading.features), "minutes": _r(mon.minutes_in_posture, 2),
                    "until_turn": _r(mon.minutes_until_turn, 2), "interval": mon.interval,
                    "turn_due": mon.turn_due, "next": mon.suggest_next(),
                    "loaded_wounds": mon.loaded_wounds, "still_min": _r(s.still_min, 2)},
        "geometry": _clean(s.geometry),
        "landmarks": lm, "outline": outline, "zones": zones,
        "zone_loads": [{"name": n, "load_min": _r(l, 1), "risk": _r(mon.risk(n), 3), "wound": n in mon.wound_zones}
                       for n, l in all_zone_loads],
        "wound_sites": sorted(mon.wound_zones),
        "wound": wound,
        "scan": dict(eng.worker.scan, elapsed=_r(time.time() - eng.worker.scan["started"], 1)
                     if eng.worker.scan.get("started") else None),
        "classifier": dict(eng.worker.classifier, conf=_r(eng.worker.classifier.get("conf", 0), 2)),
        "warnings": s.warnings,
        "checks": [{"ok": c.ok, "text": c.text} for c in s.checks],
        "guide": {"posture": target, "turning": turning, "steps": guide_for(target)},
        "animals": {
            "state": eng.animals.state, "detail": eng.animals.detail,
            "joints": {"state": eng.animals.joints_state, "detail": eng.animals.joints_detail},
            "species": s.animal_species,
            "still_min": _r(s.animal_still_min, 2),
            "turn_minutes": TURN_MINUTES.get(s.animal_species or "", None),
            "points": PRESSURE_POINTS.get(s.animal_species or "", []),
            "items": [{"species": a.species, "label": a.label, "confidence": _r(a.confidence, 2),
                       "box": [_r(v) for v in a.box],
                       "joints": None if a.joints is None else [[_r(x), _r(y), _r(c, 2)] for x, y, c in a.joints],
                       "poly": None if a.poly is None else [[_r(x), _r(y)] for x, y in a.poly]}
                      for a in s.animals],
        },
        "mat": _mat_state(s, eng),
        "events": list(eng.log.recent)[-60:][::-1],
        "known_sites": sorted({z[0] for zs in ZONES.values() for z in zs}),
    }


def _mat_state(s: FrameState, eng: Engine) -> dict:
    mat, pm = eng.mat, eng.pressure
    load = getattr(mat, "load_now", None) if getattr(mat, "mode", "grid") == "load" else None
    has = mat.status in ("live", "simulated", "stale") and (mat.grid is not None or load is not None)
    regions = []
    if has:
        for r in s.mat_regions:
            mask = next(m for n, m in pm.regions if n == r["name"])
            ys, xs = np.nonzero(mask)
            regions.append(dict({k: _r(v, 3) if k != "name" else v for k, v in r.items()},
                                box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))
    return {
        "status": mat.status, "detail": mat.detail, "port": mat.port, "format": getattr(mat, "fmt", ""),
        "fallback": getattr(mat, "fallback", False),
        "w": mat.w, "h": mat.h, "threshold": pm.threshold,
        "grid": [[round(float(v), 2) for v in row] for row in pm.grid] if has else None,
        "load": [[round(float(v), 1) for v in row] for row in pm.load] if has else None,
        "regions": regions,
        "contact": _r(float((pm.grid > 0.05).mean()), 3) if has else None,
        "calibration": mat.calib.state() if hasattr(mat, "calib") else None,
        "lower_only": pm.lower_only, "counted_from": pm.start,
        "peak": _r(float(pm.grid[pm.start:].max(initial=0)), 3) if has else None,
        "load_limit": eng.monitor.interval,
        "mode": getattr(mat, "mode", "grid"),
        "sensor": load.state() if load is not None else None,          # one load sensor
        "estimated": load is not None,                                  # the map is worked out, not measured
        "estimated_from": (eng._load_posture or "supine") if load is not None else None,
    }


def _clean(v):
    """Make numpy values JSON-safe."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 3)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v
