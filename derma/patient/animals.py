"""Animal patients: find animals in the frame, name the species, outline them, and track stillness.

Uses a YOLO segmentation model trained on COCO, which knows 10 animals:
bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe.
The weights (yolo11n-seg.pt, about 6 MB) download once into the models folder.

Each mammal also gets 17 joints (animal_pose.py). Posture and pressure-zone placement are human-only
(MediaPipe). For animals we give the species-specific pressure points to check and pad, and a turn reminder based on how long
the animal has stayed still.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from .animal_pose import NO_JOINTS, match, smooth

COCO_ANIMALS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
                20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe"}

MAX_JOINTS = 3         # joints for the three largest animals in view
WEIGHTS = "yolo11n-seg.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt"

# Where pressure sores (decubitus ulcers) form when the animal lies down: bony points.
_SMALL = ["elbow", "hip (greater trochanter)", "hock", "shoulder", "ischium", "stifle", "carpus"]
_HOOFED = ["hip (tuber coxae)", "hock", "carpus (knee)", "stifle", "shoulder", "elbow", "fetlock"]
PRESSURE_POINTS = {
    "dog": _SMALL,
    "cat": _SMALL,
    "horse": ["hip (tuber coxae)", "shoulder (point)", "elbow", "hock", "fetlock", "face and eye (when down)"],
    "cow": _HOOFED,
    "sheep": _HOOFED,
    "zebra": ["hip (tuber coxae)", "shoulder (point)", "elbow", "hock", "fetlock"],
    "giraffe": ["hip", "shoulder", "carpus", "hock", "sternum"],
    "elephant": ["hip", "shoulder", "elbow", "cheek and temple (side lying)", "ear edge"],
    "bear": ["elbow", "hip", "hock", "shoulder", "ischium"],
    "bird": ["keel", "hock", "foot pads (bumblefoot)", "wing tips"],
}

# How often to turn an animal that cannot change position itself.
TURN_MINUTES = {"bird": 0, "cat": 240, "dog": 240, "horse": 120, "cow": 120, "sheep": 120,
                "elephant": 120, "bear": 240, "zebra": 120, "giraffe": 120}


@dataclass
class Animal:
    species: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the frame
    poly: np.ndarray | None = None          # (N, 2) outline, fractions of the frame
    joints: np.ndarray | None = None        # (17, 3) x, y, score: see animal_pose.JOINTS

    @property
    def label(self) -> str:
        return self.species.capitalize()

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


def simplify(poly: np.ndarray, max_points: int = 80) -> np.ndarray:
    """Fewer points along the same outline (normalised coordinates in and out)."""
    if poly is None or len(poly) < 3:
        return poly
    pts = (np.asarray(poly, np.float32) * 10000).astype(np.int32).reshape(-1, 1, 2)
    eps = 5.0
    out = cv2.approxPolyDP(pts, eps, True)
    while len(out) > max_points:
        eps *= 1.5
        out = cv2.approxPolyDP(pts, eps, True)
    return out.reshape(-1, 2).astype(np.float32) / 10000


def parse_results(result, frame_shape) -> list[Animal]:
    """Animals from one ultralytics Results object, largest first."""
    h, w = frame_shape[:2]
    animals = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return animals
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    polys = result.masks.xyn if getattr(result, "masks", None) is not None else [None] * len(cls)
    for c, p, b, poly in zip(cls, conf, xyxy, polys):
        if c not in COCO_ANIMALS:
            continue
        box = (b[0] / w, b[1] / h, b[2] / w, b[3] / h)
        animals.append(Animal(COCO_ANIMALS[c], float(p), tuple(float(v) for v in box),
                              simplify(poly) if poly is not None and len(poly) >= 3 else None))
    animals.sort(key=lambda a: -a.area)
    return animals


def parse_people(result, frame_shape, min_conf: float = 0.4) -> list[Animal]:
    """People (COCO class 0) from one ultralytics Results object, largest first."""
    h, w = frame_shape[:2]
    people = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return people
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    polys = result.masks.xyn if getattr(result, "masks", None) is not None else [None] * len(cls)
    for c, p, b, poly in zip(cls, conf, xyxy, polys):
        if c != 0 or p < min_conf:
            continue
        box = (b[0] / w, b[1] / h, b[2] / w, b[3] / h)
        people.append(Animal("person", float(p), tuple(float(v) for v in box),
                             simplify(poly, 120) if poly is not None and len(poly) >= 3 else None))
    people.sort(key=lambda a: -a.area)
    return people


def weights_path() -> str:
    from ..vision import models_dir
    path = models_dir() / WEIGHTS
    if not path.exists():
        print(f"Downloading {WEIGHTS} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        tmp.rename(path)
    return str(path)


def _best_device() -> str:
    """The Mac GPU (mps) or an NVIDIA GPU when there is one, else the CPU."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


class AnimalDetector:
    """YOLO11n-seg: animals for the animal alerts, and people as a second outline that keeps
    working when the pose model loses the person (blanket, odd angle, half out of view)."""

    def __init__(self, conf: float = 0.35, imgsz: int = 640, animals: bool = True, people: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights_path())
        self.conf = conf
        self.imgsz = imgsz
        self.classes = ([0] if people else []) + (list(COCO_ANIMALS) if animals else [])
        self.last_people: list[Animal] = []
        self.device = _best_device()

    def __call__(self, bgr: np.ndarray) -> list[Animal]:
        try:
            res = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, classes=self.classes or None,
                                     verbose=False, device=self.device)
        except Exception:
            if self.device == "cpu":
                raise
            self.device = "cpu"                   # the GPU path failed once: stay on the CPU
            res = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, classes=self.classes or None,
                                     verbose=False, device="cpu")
        self.last_people = parse_people(res[0], bgr.shape) if 0 in self.classes else []
        return parse_results(res[0], bgr.shape)


class AnimalWorker:
    """Runs the animal model in the background on the newest frame.

    state: off | loading | ready | unavailable
    """

    def __init__(self, enabled: bool, detector_factory=AnimalDetector, interval: float = 0.25,
                 joints_factory=None, busy_interval: float = 0.03):
        self.lock = threading.Lock()
        self.frame = None
        self.animals: list[Animal] = []
        self.people: list[Animal] = []
        self.people_ts = 0.0
        self.seq = 0
        self.state = "loading" if enabled else "off"
        self.detail = ""
        self.running = True
        self.interval = interval
        self.busy_interval = busy_interval      # with an animal in view: more often, so the joints follow
        self.joints_state = "loading" if enabled and joints_factory is not None else "off"
        self.joints_detail = ""
        self.joints = None
        if enabled:
            threading.Thread(target=self._loop, args=(detector_factory,), daemon=True).start()
            if joints_factory is not None:
                threading.Thread(target=self._load_joints, args=(joints_factory,), daemon=True).start()

    def push(self, frame):
        with self.lock:
            self.frame = frame

    def latest(self) -> tuple[int, list[Animal]]:
        with self.lock:
            return self.seq, list(self.animals)

    def latest_people(self, max_age: float = 1.0) -> list[Animal]:
        """People from the newest frame the model finished (empty when that is too old)."""
        with self.lock:
            return list(self.people) if time.time() - self.people_ts <= max_age else []

    def _load_joints(self, factory):
        """In its own thread: finding animals does not wait for this download, or need it."""
        try:
            self.joints = factory()
            self.joints_state = "ready"
        except Exception as e:
            self.joints_state, self.joints_detail = "unavailable", str(e)

    def _add_joints(self, frame, found: list[Animal], before: list[Animal]) -> None:
        if self.joints is None:
            return
        try:
            for a in [a for a in found if a.species not in NO_JOINTS][:MAX_JOINTS]:
                i = match(a.box, [b.box for b in before])
                a.joints = smooth(self.joints(frame, a.box), before[i].joints if i is not None else None,
                                  max(a.box[2] - a.box[0], a.box[3] - a.box[1]))
        except Exception as e:
            self.joints, self.joints_state, self.joints_detail = None, "unavailable", str(e)

    def _loop(self, factory):
        try:
            detector = factory()
        except Exception as e:  # missing ultralytics, no network for the weights, ...
            self.state, self.detail = "unavailable", str(e)
            return
        self.state = "ready"
        while self.running:
            with self.lock:
                f, self.frame = self.frame, None
            if f is None:
                time.sleep(0.02)
                continue
            try:
                found = detector(f)
            except Exception as e:
                self.state, self.detail = "unavailable", str(e)
                return
            self._add_joints(f, found, self.animals)
            with self.lock:
                self.animals = found
                self.people = list(getattr(detector, "last_people", []))
                self.people_ts = time.time()
                self.seq += 1
            time.sleep(self.busy_interval if found else self.interval)


class AnimalTracker:
    """Follows the main (largest) animal: steady species label and how long it has stayed still."""

    def __init__(self, clock=time.time, votes: int = 9, move_tol: float = 0.04):
        self.clock = clock
        self.votes: deque[str | None] = deque(maxlen=votes)
        self.move_tol = move_tol
        self.species: str | None = None
        self.anchor = None
        self.still_since = None
        self.main: Animal | None = None

    def update(self, animals: list[Animal], now: float | None = None) -> str | None:
        now = self.clock() if now is None else now
        self.main = animals[0] if animals else None
        self.votes.append(self.main.species if self.main else None)
        top, n = Counter(self.votes).most_common(1)[0]
        if n > len(self.votes) // 2:
            self.species = top
        if self.main is None:
            self.anchor = self.still_since = None
            return self.species
        c = np.array(self.main.center)
        size = np.sqrt(self.main.area)
        if (self.anchor is None or np.linalg.norm(c - self.anchor[0]) > self.move_tol
                or abs(size - self.anchor[1]) > self.move_tol):
            self.anchor = (c, size)
            self.still_since = now
        return self.species

    def still_minutes(self, now: float | None = None) -> float:
        now = self.clock() if now is None else now
        return 0.0 if self.still_since is None else (now - self.still_since) / 60


def animal_warnings(species: str | None, still_min: float) -> list[str]:
    if not species:
        return []
    limit = TURN_MINUTES.get(species, 120)
    if limit and still_min >= limit:
        pts = ", ".join(p.split(" (")[0] for p in PRESSURE_POINTS.get(species, [])[:3])
        return [f"{species.capitalize()} has not moved for {still_min:.0f} min. "
                f"Turn to the other side and pad {pts}."]
    return []
