"""Screen guard: find the screen that shows Derma in the camera view.

If the camera can see the TV that shows its own feed, the picture repeats inside itself forever
(video feedback). The web UI puts a small ArUco marker in each corner of the page. Every frame we
look for them, fit the screen's outline in the camera image with a homography, and black out
that area, except where a person stands in front of it.

The same homography turns a fingertip in the camera image into a point on the page. Touching the
TV then works like a touchscreen.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)          # top-left, top-right, bottom-right, bottom-left of the page
MODULE_PX = 60                     # a 4x4 ArUco marker is 6 x 6 modules including its black border
QUIET = 1                          # white modules around it
QUIET_FRAC = QUIET / (6 + 2 * QUIET)   # inner (black) square starts this far into the image


def marker_bits(marker_id: int) -> list[list[int]]:
    """The 6x6 module pattern (1 = black), border included, for the page to draw crisp markers."""
    d = cv2.aruco.getPredefinedDictionary(DICT)
    img = cv2.aruco.generateImageMarker(d, int(marker_id), 6)
    return [[int(v < 128) for v in row] for row in img]


def marker_png(marker_id: int) -> bytes:
    """The marker as a PNG with a white quiet zone, for the page corners."""
    d = cv2.aruco.getPredefinedDictionary(DICT)
    img = cv2.aruco.generateImageMarker(d, int(marker_id), 6 * MODULE_PX)
    q = QUIET * MODULE_PX
    img = cv2.copyMakeBorder(img, q, q, q, q, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _box(points: np.ndarray) -> tuple[float, float, float, float]:
    return (float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max()))


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside_frac(points: np.ndarray, quad: np.ndarray) -> float:
    """Share of points (N, 2, camera px) inside the quad."""
    if points is None or len(points) == 0:
        return 0.0
    q = quad.reshape(-1, 1, 2).astype(np.float32)
    return float(np.mean([cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0 for x, y in points]))


class ScreenGuard:
    """Tracks the page in the camera image.

    layout: marker squares in page coordinates (0..1), sent by the browser.
    H maps page (0..1) -> camera pixels; quad is the page outline in camera pixels.
    """

    def __init__(self, hold_s: float = 4.0, margin: float = 0.012, reflection_frac: float = 0.93):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.01          # small markers on a TV across the room
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)
        self.enabled = True
        self.hold_s = hold_s
        self.margin = margin
        self.reflection_frac = reflection_frac
        self.layout: dict[int, tuple[float, float, float, float]] = {}
        self.H: np.ndarray | None = None
        self.Hinv: np.ndarray | None = None
        self.quad: np.ndarray | None = None
        self.seen_at = 0.0
        self.ids_seen: list[int] = []
        self.module_px = 0.0               # size of one marker module in the camera image
        self.shape: tuple[int, int] | None = None
        self.track_box = None              # the real person's last box (camera px), to follow them
        self.track_t = 0.0                 # in front of the screen without mistaking them for the copy

    # --- page layout from the browser --------------------------------------
    def set_layout(self, w: float, h: float, markers) -> None:
        """markers: [[id, x, y, size], ...] of the marker images in CSS px (quiet zone included)."""
        out = {}
        for m in markers or []:
            try:
                i, x, y, s = int(m[0]), float(m[1]), float(m[2]), float(m[3])
            except (TypeError, ValueError, IndexError):
                continue
            if i in MARKER_IDS and s > 0 and w > 0 and h > 0:
                inset, inner = s * QUIET_FRAC, s * (1 - 2 * QUIET_FRAC)
                out[i] = ((x + inset) / w, (y + inset) / h, inner / w, inner / h)
        self.layout = out

    # --- per frame ------------------------------------------------------------
    def detect(self, frame: np.ndarray, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        self.shape = frame.shape[:2]
        if not self.enabled or not self.layout:
            return False
        fh, fw = frame.shape[:2]
        scale = 1.0 if fw <= 1600 else 1600.0 / fw
        gray = cv2.cvtColor(frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale,
                                                                   interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return False
        best: dict[int, np.ndarray] = {}
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            if i not in self.layout:
                continue
            c = c.reshape(4, 2) / scale
            # the same marker can show up smaller inside a feedback copy: keep the biggest
            if i not in best or cv2.contourArea(c.astype(np.float32)) > cv2.contourArea(best[i].astype(np.float32)):
                best[i] = c
        if not best:
            return False
        src, dst = [], []
        for i, c in best.items():
            x, y, sw, sh = self.layout[i]
            src += [(x, y), (x + sw, y), (x + sw, y + sh), (x, y + sh)]
            dst += list(map(tuple, c))
        src, dst = np.float32(src), np.float32(dst)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC if len(best) >= 2 else 0, 4.0)
        if H is None:
            return False
        page = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        c0 = page.mean(axis=0)
        page = c0 + (page - c0) * (1 + 2 * self.margin)
        quad = cv2.perspectiveTransform(page.reshape(-1, 1, 2), H).reshape(4, 2)
        if not self._sane(quad, fw, fh):
            return False
        if self.quad is not None and np.abs(quad - self.quad).max() < 0.05 * max(fw, fh):
            quad = 0.5 * self.quad + 0.5 * quad          # steady, but quick to follow a moved camera
        self.quad = quad
        self.H = cv2.getPerspectiveTransform(page, quad.astype(np.float32))
        self.Hinv = np.linalg.inv(self.H)
        self.seen_at = now
        self.ids_seen = sorted(best)
        self.module_px = float(np.mean([np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1).mean()
                                        for c in best.values()])) / 6
        return True

    @staticmethod
    def _sane(quad: np.ndarray, fw: int, fh: int) -> bool:
        if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
            return False
        area = cv2.contourArea(quad.astype(np.float32))
        if area < 0.005 * fw * fh:
            return False
        return bool(np.all(quad > -2 * max(fw, fh)) and np.all(quad < 3 * max(fw, fh)))

    def active(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return self.enabled and self.quad is not None and now - self.seen_at < self.hold_s

    # --- uses -------------------------------------------------------------------
    def is_reflection(self, points: np.ndarray, now: float | None = None) -> bool:
        """True if a person's points (camera px) sit inside the screen: it's the TV's copy.

        Someone standing in front of the screen can also end up inside its outline. They walked in
        from outside it, so a person who overlaps the real person's last box stays real."""
        if not self.active(now) or points is None or len(points) == 0:
            return False
        if _inside_frac(points, self.quad) < self.reflection_frac:
            return False
        now = time.time() if now is None else now
        return not (self.track_box is not None and now - self.track_t < 1.5
                    and _iou(_box(points), self.track_box) >= 0.3)

    def reflection_norm(self, points) -> bool:
        """is_reflection for points as fractions of the frame."""
        if self.shape is None:
            return False
        fh, fw = self.shape
        return self.is_reflection(np.asarray(points, np.float32).reshape(-1, 2) * (fw, fh))

    def track(self, points: np.ndarray | None, now: float | None = None) -> None:
        """Remember where the real person is (camera px)."""
        if points is not None and len(points):
            self.track_box, self.track_t = _box(points), time.time() if now is None else now

    def pose_filter(self, candidates, shape) -> int | None:
        """Pick the real person among MediaPipe poses: biggest one that isn't the TV's copy."""
        fh, fw = shape[:2]
        best, best_area, best_pts = None, -1.0, None
        for i, (lm, _mask) in enumerate(candidates):
            if lm is None:
                continue
            vis = lm[lm[:, 3] >= 0.5] if lm.shape[1] > 3 else lm
            if len(vis) < 4:
                vis = lm
            pts = vis[:, :2] * (fw, fh)
            if self.is_reflection(pts):
                continue
            area = float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]))
            if area > best_area:
                best, best_area, best_pts = i, area, pts
        self.track(best_pts)
        return best

    def keep_mask(self, shape, person_mask=None, polys=(), points=(), radius: float = 0.035) -> np.ndarray:
        """Where real people are (uint8 0/255, frame size), grown a little so hands and hair stay.

        points: extra spots to keep (fractions of the frame), e.g. the wrists and hands from the pose,
        so a hand touching the screen stays visible even if the outline missed the arm."""
        fh, fw = shape[:2]
        sw, sh = max(1, fw // 4), max(1, fh // 4)
        small = np.zeros((sh, sw), np.uint8)
        if person_mask is not None:
            m = cv2.resize(person_mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
            small[m > 0.35] = 255
        for poly in polys:
            p = (np.asarray(poly, np.float32) * (sw, sh)).astype(np.int32)
            if len(p) >= 3:
                cv2.fillPoly(small, [p], 255)
        for x, y in points:
            cv2.circle(small, (int(x * sw), int(y * sh)), max(2, int(radius * sw)), 255, -1)
        if small.any():
            k = max(3, int(0.014 * sw) | 1)
            small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return cv2.resize(small, (fw, fh), interpolation=cv2.INTER_NEAREST)

    def apply(self, frame: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
        """A copy of the frame with the screen area black, people in front left as they are."""
        quad = self.quad                          # read once: the analyzer thread may replace it
        if quad is None:
            return frame
        fh, fw = frame.shape[:2]
        hide = np.zeros((fh, fw), np.uint8)
        cv2.fillConvexPoly(hide, np.round(quad).astype(np.int32), 255)
        if keep is not None and keep.shape == hide.shape:
            hide[keep > 0] = 0
        return cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(hide))

    def to_page(self, pt) -> tuple[float, float] | None:
        """Camera pixel -> page coordinates (0..1), or None if the screen isn't known."""
        if self.Hinv is None:
            return None
        p = cv2.perspectiveTransform(np.float32([[pt]]), self.Hinv)[0, 0]
        return float(p[0]), float(p[1])

    def state(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        on = self.active(now)
        fh, fw = self.shape or (1, 1)
        return {
            "enabled": self.enabled,
            "active": on,
            "markers": self.ids_seen if on else [],
            "layout": bool(self.layout),
            "quad": [[round(float(x) / fw, 4), round(float(y) / fh, 4)] for x, y in self.quad] if on else None,
            "module_px": round(self.module_px, 1) if on else None,
        }
