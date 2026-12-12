"""Camera <-> projector calibration and projector-space drawing.

Calibration projects a chessboard, finds it in the camera image, and solves the
homography H that maps camera pixels to projector pixels. A bright disk is drawn
beside the board's first corner so a 180-degree flip in the detected corner order
is caught and corrected.

H is exact for a flat surface (the bed). On the curved body the projected outline
can be off by a few millimetres where the body is far above the bed plane.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)  # inner corners (cols, rows)


@dataclass
class Board:
    image: np.ndarray        # projector-sized BGR image to show
    corners: np.ndarray      # (N, 2) inner corner positions in projector pixels
    marker: tuple[int, int]  # centre of the orientation disk, projector pixels
    pattern: tuple[int, int]


def make_chessboard(proj_w: int, proj_h: int, pattern=PATTERN, margin_frac: float = 0.12) -> Board:
    cols, rows = pattern
    sq = int(min(proj_w * (1 - 2 * margin_frac) / (cols + 1), proj_h * (1 - 2 * margin_frac) / (rows + 1)))
    bw, bh = sq * (cols + 1), sq * (rows + 1)
    x0, y0 = (proj_w - bw) // 2, (proj_h - bh) // 2
    img = np.zeros((proj_h, proj_w, 3), np.uint8)
    # white quiet zone around the board helps detection
    q = sq // 2
    cv2.rectangle(img, (x0 - q, y0 - q), (x0 + bw + q, y0 + bh + q), (255, 255, 255), -1)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                cv2.rectangle(img, (x0 + c * sq, y0 + r * sq), (x0 + (c + 1) * sq - 1, y0 + (r + 1) * sq - 1),
                              (0, 0, 0), -1)
    corners = np.array([[x0 + (c + 1) * sq, y0 + (r + 1) * sq] for r in range(rows) for c in range(cols)],
                       np.float32)
    marker = (max(sq // 2, x0 - q - sq // 2 - 4), max(sq // 2, y0 - q - sq // 2 - 4))
    cv2.circle(img, marker, max(6, sq // 3), (255, 255, 255), -1)
    return Board(img, corners, marker, pattern)


def detect_board(cam_bgr: np.ndarray, pattern=PATTERN) -> np.ndarray | None:
    gray = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY) if cam_bgr.ndim == 3 else cam_bgr
    ok, pts = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok, pts = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
        if not ok:
            return None
        pts = cv2.cornerSubPix(gray, pts, (11, 11), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return pts.reshape(-1, 2).astype(np.float32)


def _sample(gray, pt, r=3):
    x, y = int(round(pt[0])), int(round(pt[1]))
    h, w = gray.shape
    if not (0 <= x < w and 0 <= y < h):
        return 0.0
    return float(gray[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].mean())


def solve_homography(cam_bgr: np.ndarray, board: Board) -> tuple[np.ndarray, float] | None:
    """Return (H camera->projector, mean reprojection error in projector px) or None."""
    cam_pts = detect_board(cam_bgr, board.pattern)
    if cam_pts is None:
        return None
    gray = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY) if cam_bgr.ndim == 3 else cam_bgr
    best = None
    for order in (cam_pts, cam_pts[::-1].copy()):
        H, _ = cv2.findHomography(order, board.corners, cv2.RANSAC, 3.0)
        if H is None:
            continue
        # Where would the orientation disk appear in the camera under this H?
        disk_cam = cv2.perspectiveTransform(np.array([[board.marker]], np.float32), np.linalg.inv(H))[0, 0]
        score = _sample(gray, disk_cam)
        if best is None or score > best[0]:
            best = (score, H, order)
    if best is None:
        return None
    _, H, order = best
    proj = cv2.perspectiveTransform(order.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.linalg.norm(proj - board.corners, axis=1).mean())
    return H, err


class Calibration:
    def __init__(self, H: np.ndarray | None = None, proj_size=(1920, 1080), error: float = float("nan")):
        self.H = None if H is None else np.asarray(H, np.float64)
        self.proj_size = tuple(int(v) for v in proj_size)
        self.error = error

    @property
    def ok(self) -> bool:
        return self.H is not None

    @classmethod
    def identity_scaled(cls, cam_size, proj_size) -> "Calibration":
        """Fallback when uncalibrated: stretch the camera frame over the projector."""
        sx, sy = proj_size[0] / cam_size[0], proj_size[1] / cam_size[1]
        return cls(np.diag([sx, sy, 1.0]), proj_size)

    def cam_to_proj(self, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        if self.H is None or len(pts) == 0:
            return pts.reshape(-1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def warp_to_projector(self, cam_img: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(cam_img, self.H, self.proj_size)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"H": self.H.tolist(), "proj_size": self.proj_size,
                                          "reprojection_error_px": self.error}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration | None":
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return cls(np.array(d["H"]), d["proj_size"], d.get("reprojection_error_px", float("nan")))

    @classmethod
    def from_four_points(cls, cam_pts, proj_size) -> "Calibration":
        """Manual fallback: camera clicks on the projection's TL, TR, BR, BL corners."""
        w, h = proj_size
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        H = cv2.getPerspectiveTransform(np.asarray(cam_pts, np.float32), dst)
        return cls(H, proj_size, 0.0)
