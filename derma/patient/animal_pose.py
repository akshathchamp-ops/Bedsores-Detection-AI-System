"""Animal joints: 17 points on each animal (eyes, nose, neck, tail, shoulders, elbows, hips, knees, paws).

RTMPose-m trained on AP-10K (54 kinds of mammals, among them every COCO mammal), run with
onnxruntime. It looks at a square around each animal the detector found. Birds have no joints
here: AP-10K has mammals only.

Also decides which "hands" belong to an animal. The hand model sometimes sees a hand in a paw;
a paw must never move the cursor, press a button, call the nurse or stop the alarm.
"""

from __future__ import annotations

import urllib.request
import zipfile

import cv2
import numpy as np

JOINTS = ["left eye", "right eye", "nose", "neck", "tail", "left shoulder", "left elbow", "left front paw",
          "right shoulder", "right elbow", "right front paw", "left hip", "left knee", "left back paw",
          "right hip", "right knee", "right back paw"]
PAWS = (7, 10, 13, 16)
NO_JOINTS = {"bird"}

MODEL = "rtmpose-m-ap10k.onnx"
MODEL_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip")
SIZE = 256                      # the model's square input
PADDING = 1.25
MEAN = np.array([123.675, 116.28, 103.53], np.float32)      # RGB
STD = np.array([58.395, 57.12, 57.375], np.float32)


def model_path() -> str:
    from ..vision import models_dir
    path = models_dir() / MODEL
    if not path.exists():
        print("Downloading the animal joints model ...")
        part = path.with_suffix(".zip.part")
        urllib.request.urlretrieve(MODEL_URL, part)
        with zipfile.ZipFile(part) as z:
            name = next(n for n in z.namelist() if n.endswith(".onnx"))
            tmp = path.with_suffix(".part")
            tmp.write_bytes(z.read(name))
        tmp.rename(path)
        part.unlink()
    return str(path)


def crop(bgr: np.ndarray, box) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The square around a box (0..1 of the frame), as model input, and (x0, y0, side) in pixels."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = max(x2 - x1, y2 - y1, 8.0) * PADDING
    x0, y0 = (x1 + x2 - side) / 2, (y1 + y2 - side) / 2
    s = SIZE / side
    img = cv2.warpAffine(bgr, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    x = (img[:, :, ::-1].astype(np.float32) - MEAN) / STD
    return x.transpose(2, 0, 1)[None], (x0, y0, side)


def decode(simcc_x: np.ndarray, simcc_y: np.ndarray, square, frame_shape) -> np.ndarray:
    """(17, 3): x, y (0..1 of the frame) and score, from the model's per-axis scores of one animal."""
    h, w = frame_shape[:2]
    x0, y0, side = square
    x = simcc_x.argmax(axis=1) / simcc_x.shape[1] * side + x0
    y = simcc_y.argmax(axis=1) / simcc_y.shape[1] * side + y0
    score = np.clip(np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1)), 0, 1)
    return np.stack([x / w, y / h, score], axis=1).astype(np.float32)


class AnimalPose:
    def __init__(self, path: str | None = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2           # leave the other cores to the camera and the hands
        self.net = ort.InferenceSession(path or model_path(), opts, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def __call__(self, bgr: np.ndarray, box) -> np.ndarray:
        x, square = crop(bgr, box)
        sx, sy = self.net.run(None, {self.input: x})[:2]
        return decode(sx[0], sy[0], square, bgr.shape)


def smooth(new: np.ndarray, old: np.ndarray | None, size: float) -> np.ndarray:
    """Steady joints: small jitter is averaged away, a real movement is followed at once."""
    if old is None:
        return new
    d = np.linalg.norm(new[:, :2] - old[:, :2], axis=1) / max(size, 1e-6)
    k = np.clip(d / 0.05, 0.35, 1.0)[:, None]
    out = new.copy()
    out[:, :2] = old[:, :2] + k * (new[:, :2] - old[:, :2])
    return out


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])      # noqa: E731
    return w * h / (area(a) + area(b) - w * h)


def match(box, others) -> int | None:
    """The one of `others` (boxes) that is the same animal as `box`, or None."""
    best = max(range(len(others)), key=lambda i: _iou(box, others[i]), default=None)
    return best if best is not None and _iou(box, others[best]) > 0.3 else None


def _distance(pt, a, aspect: float) -> float:
    """How far pt is outside an outline (negative inside), as a fraction of the frame height."""
    poly = a.poly
    if poly is None or len(poly) < 3:
        x1, y1, x2, y2 = a.box
        poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    pts = (np.asarray(poly, np.float32) * (aspect, 1.0)).astype(np.float32).reshape(-1, 1, 2)
    return -cv2.pointPolygonTest(pts, (float(pt[0] * aspect), float(pt[1])), True)


def is_paw(palm, animals, people, aspect: float = 16 / 9) -> bool:
    """True when the "hand" with this palm (0..1 of the frame) is really part of an animal.

    On an animal, or just beside it: a paw, unless the spot belongs to a person's outline (someone
    stroking the animal keeps their own hands). Right on an animal's paw joint: always a paw."""
    for a in animals:
        if any(_iou(a.box, p.box) > 0.7 for p in people):
            continue                                        # one person seen as both: not an animal
        x1, y1, x2, y2 = a.box
        size = max((x2 - x1) * aspect, y2 - y1)
        if a.joints is not None and a.confidence >= 0.5:
            for i in PAWS:
                jx, jy, s = a.joints[i]
                if s >= 0.4 and np.hypot((palm[0] - jx) * aspect, palm[1] - jy) < 0.06 * size:
                    return True
        if _distance(palm, a, aspect) < 0.04 * size and not any(_distance(palm, p, aspect) < 0 for p in people):
            return True
    return False
