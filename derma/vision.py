"""MediaPipe Tasks wrappers: body pose + person segmentation, and hand landmarks.

Model files download once from Google's MediaPipe model bucket into ./models
(override with DERMA_MODELS=/some/dir).
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

BUCKET = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_full": f"{BUCKET}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_heavy": f"{BUCKET}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "pose_lite": f"{BUCKET}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand": f"{BUCKET}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def models_dir() -> Path:
    folder = Path(os.environ.get("DERMA_MODELS", Path(__file__).resolve().parent.parent / "models"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def model_path(name: str) -> str:
    path = models_dir() / Path(MODELS[name]).name
    if not path.exists():
        print(f"Downloading {path.name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODELS[name], tmp)
        tmp.rename(path)
    return str(path)


def _mp():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    return mp, BaseOptions, vision


@dataclass
class PoseResult:
    landmarks: np.ndarray | None  # (33, 4): x, y, z, visibility
    mask: np.ndarray | None       # HxW float 0..1, person segmentation
    candidates: list = field(default_factory=list)   # every pose found: [(landmarks, mask), ...]


class PoseSegmenter:
    """Pose landmarks and a person mask from one model call."""

    def __init__(self, variant: str = "pose_full", video: bool = True, min_conf: float = 0.5,
                 num_poses: int = 1):
        mp, BaseOptions, vision = _mp()
        self._mp = mp
        self.video = video
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(variant)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=num_poses, output_segmentation_masks=True,
            min_pose_detection_confidence=min_conf, min_pose_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.model = vision.PoseLandmarker.create_from_options(opts)
        self._ts = 0

    def __call__(self, bgr: np.ndarray, ts_ms: int | None = None) -> PoseResult:
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if self.video:
            self._ts = max(self._ts + 1, ts_ms if ts_ms is not None else self._ts + 33)
            res = self.model.detect_for_video(img, self._ts)
        else:
            res = self.model.detect(img)
        if not res.pose_landmarks:
            return PoseResult(None, None)
        masks = res.segmentation_masks or []
        cands = []
        for i, pose in enumerate(res.pose_landmarks):
            lm = np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0]
                           for p in pose], np.float32)
            mask = masks[i].numpy_view().astype(np.float32).squeeze() if i < len(masks) else None
            cands.append((lm, mask))
        return PoseResult(cands[0][0], cands[0][1], cands)

    def close(self):
        self.model.close()


class HandTracker:
    def __init__(self, max_hands: int = 2, video: bool = True, min_conf: float = 0.5):
        mp, BaseOptions, vision = _mp()
        self._mp = mp
        self.video = video
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("hand")),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=max_hands, min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf, min_tracking_confidence=min_conf)
        self.model = vision.HandLandmarker.create_from_options(opts)
        self._ts = 0

    def __call__(self, bgr: np.ndarray, ts_ms: int | None = None) -> list[np.ndarray]:
        """Returns a list of (21, 2) hand landmark arrays in camera pixels."""
        h, w = bgr.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if self.video:
            self._ts = max(self._ts + 1, ts_ms if ts_ms is not None else self._ts + 33)
            res = self.model.detect_for_video(img, self._ts)
        else:
            res = self.model.detect(img)
        return [np.array([[p.x * w, p.y * h] for p in hand], np.float32) for hand in res.hand_landmarks]

    def close(self):
        self.model.close()
