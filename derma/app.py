"""Derma bedside app: camera + projector assistant for bedsores (pressure injuries) and open wounds.

What it does each frame
- tracks the patient's pose, classifies posture (supine / prone / left / right lateral / sitting)
- estimates side tilt and head-of-bed angle, and how long the patient has not moved
- outlines the patient's body and projects that outline back onto them
- marks the weight-bearing pressure zones for the current posture, coloured by accumulated load
- remembers where existing wounds are, warns if the patient lies on one, and never suggests
  a turn onto it; flashes a reposition alert when a turn is due
- watches the clinician's hands so the projection works like a touch screen
  (hold a fingertip on a projected button, or pinch over it)
- on request, finds, types and outlines a wound (bedsore stage, or surgical / diabetic / venous /
  arterial / burn / laceration / abrasion / skin tear), measures it (size, tissue mix, periwound
  redness, PUSH score) and tracks its healing trend per body site
- projects a guide for the correct lying position (30 deg side tilt, heels floated, head of bed
  30 deg or lower, ...) and checks tilt, head-of-bed angle and trunk twist automatically

Keys (monitor window): q quit | c calibrate projector | s scan wound | o outline | z zones
                       g position guide | t log a manual turn | f freeze projection
                       m manual 4-click calibration

Research prototype. Not clinically validated. Not for diagnosis or treatment decisions.
"""

from __future__ import annotations

import argparse
import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from derma.wounds.assess import assess
from derma.patient.body import OutlineExtractor
from derma.patient.guidance import check_position, trunk_twist
from derma.wounds.history import WoundHistory
from derma.projection.overlay import Scene, draw_monitor, draw_projector
from derma.patient.posture import (BodyGeometry, MovementTracker, PostureSmoother, RepositionMonitor,
                           classify_posture, nearest_zone, posture_warnings, pressure_zones)
from derma.projection.calibration import Calibration, make_chessboard, solve_homography
from derma.projection.touch import TouchController, fingertip_and_pinch, side_panel
from derma.wounds.detect import BINARY_WEIGHTS, refine, track

MONITOR, PROJECTOR = "Derma monitor", "Derma projector"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="0", help="camera index or a video file path")
    p.add_argument("--projector", default="1920x1080", help="projector resolution WxH")
    p.add_argument("--projector-x", type=int, default=1920, help="x offset of the projector display")
    p.add_argument("--no-projector", action="store_true", help="monitor window only")
    p.add_argument("--calibration", default="calibration.json")
    p.add_argument("--calibrate", action="store_true", help="run projector calibration at start")
    p.add_argument("--turn-minutes", type=float, default=120.0, help="repositioning interval")
    p.add_argument("--px-per-cm", type=float, default=None, help="scale for wound size in cm")
    p.add_argument("--wound-site", action="append", default=[],
                   help="known existing wound site to keep off-loaded, e.g. sacrum or 'heel L' (repeatable)")
    p.add_argument("--pose-model", default="pose_full", choices=["pose_lite", "pose_full", "pose_heavy"])
    p.add_argument("--no-wound", action="store_true", help="skip YOLO / Gemma wound models")
    p.add_argument("--no-hands", action="store_true", help="disable hand touch control")
    p.add_argument("--headless", action="store_true", help="no windows; save last frames to --out")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", default="out")
    return p.parse_args()


class WoundWorker:
    """Background YOLO presence checks and on-demand Gemma outlines."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.frame = None
        self.presence = "" if enabled else "Wound models off"
        self.result = None        # None: nothing new, False: no wound, tuple: (poly, stage, conf)
        self.status = ""
        self.scan_requested = False
        self.running = True
        if enabled:
            threading.Thread(target=self._presence_loop, daemon=True).start()
            threading.Thread(target=self._scan_loop, daemon=True).start()

    def push(self, frame):
        with self.lock:
            self.frame = frame

    def _get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def _presence_loop(self):
        try:
            from derma.wounds.detect import YoloEnsemble
            model = YoloEnsemble(BINARY_WEIGHTS, tta=False)
        except Exception as e:
            self.presence = f"YOLO unavailable: {str(e)[:50]}"
            return
        while self.running:
            f = self._get()
            if f is None:
                time.sleep(0.05)
                continue
            label, conf, _ = model.top(f)
            self.presence = f"Bedsore classifier: {label} {conf:.2f}"
            time.sleep(0.2)

    def _scan_loop(self):
        from derma.wounds.detect import gemma_outline
        while self.running:
            if not self.scan_requested:
                time.sleep(0.05)
                continue
            self.scan_requested = False
            f = self._get()
            if f is None:
                continue
            self.status = "Scanning wound with Gemma..."
            try:
                res = gemma_outline(f)
                with self.lock:
                    self.result = res if res else False
                self.status = f"Found: {res.label}" if res else "No wound found"
            except (Exception, SystemExit) as e:
                self.status = f"Gemma error: {str(e)[:60]}"


def open_camera(src: str):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Check camera permissions, or try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def calibrate_auto(cap, proj_size, path, timeout_s=15.0) -> Calibration | None:
    board = make_chessboard(*proj_size)
    cv2.imshow(PROJECTOR, board.image)
    cv2.waitKey(500)  # let the projector and camera exposure settle
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        ok, frame = cap.read()
        if not ok:
            break
        found = solve_homography(frame, board)
        preview = frame.copy()
        cv2.putText(preview, "Calibrating: keep the chessboard visible to the camera", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(MONITOR, preview)
        cv2.waitKey(1)
        if found and found[1] < 3.0:
            calib = Calibration(found[0], proj_size, found[1])
            calib.save(path)
            print(f"Calibrated (mean error {found[1]:.2f} px) -> {path}")
            return calib
    print("Calibration failed: chessboard not found. Try dimmer room light, or press m for manual.")
    return None


def calibrate_manual(cap, proj_size, path) -> Calibration | None:
    """Project a white frame; clinician clicks its 4 corners (TL, TR, BR, BL) in the monitor."""
    w, h = proj_size
    frame_img = np.zeros((h, w, 3), np.uint8)
    cv2.rectangle(frame_img, (0, 0), (w - 1, h - 1), (255, 255, 255), 12)
    cv2.imshow(PROJECTOR, frame_img)
    clicks = []
    cv2.setMouseCallback(MONITOR, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    names = ["top-left", "top-right", "bottom-right", "bottom-left"]
    while len(clicks) < 4:
        ok, frame = cap.read()
        if not ok:
            return None
        for c in clicks:
            cv2.circle(frame, c, 6, (0, 255, 255), -1)
        cv2.putText(frame, f"Click the projected {names[len(clicks)]} corner (Esc cancels)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(MONITOR, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            return None
    calib = Calibration.from_four_points(clicks, proj_size)
    calib.save(path)
    return calib


class SessionLog:
    def __init__(self, folder="logs"):
        Path(folder).mkdir(exist_ok=True)
        self.path = Path(folder) / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with self.path.open("w", newline="") as f:
            csv.writer(f).writerow(["time", "event", "detail"])

    def write(self, event, detail=""):
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), event, detail])


def main():
    args = parse_args()
    from derma.vision import HandTracker, PoseSegmenter

    proj_size = tuple(int(v) for v in args.projector.lower().split("x"))
    use_projector = not args.no_projector and not args.headless
    cap = open_camera(args.camera)
    pose = PoseSegmenter(args.pose_model)
    hands = None if args.no_hands else HandTracker()
    worker = WoundWorker(not args.no_wound)
    smoother = PostureSmoother()
    monitor = RepositionMonitor(args.turn_minutes)
    monitor.wound_zones.update(args.wound_site)
    geometry = BodyGeometry()
    movement = MovementTracker()
    outliner = OutlineExtractor()
    log = SessionLog()
    history = WoundHistory(Path(log.path).parent / "wound_history.json")
    buttons = side_panel(*proj_size, [("scan", "Scan wound"), ("outline", "Outline"), ("zones", "Pressure"),
                                      ("guide", "Guide"), ("turn", "Log turn"), ("freeze", "Freeze"),
                                      ("calib", "Calibrate")])
    for b in buttons:
        b.toggled = b.key in ("outline", "zones", "guide")
    touch = TouchController(buttons)

    if not args.headless:
        cv2.namedWindow(MONITOR, cv2.WINDOW_NORMAL)
    if use_projector:
        cv2.namedWindow(PROJECTOR, cv2.WINDOW_NORMAL)
        cv2.moveWindow(PROJECTOR, args.projector_x, 0)
        cv2.setWindowProperty(PROJECTOR, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    calib = None if args.calibrate else Calibration.load(args.calibration)
    if calib is None and use_projector:
        calib = calibrate_auto(cap, proj_size, args.calibration)

    wound, assessment, trend, prev_gray = None, None, None, None
    frozen = None
    n_events, n, t_start = 0, 0, time.time()
    view = canvas = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        now = time.time()
        fh, fw = frame.shape[:2]
        if calib is None:
            calib = Calibration.identity_scaled((fw, fh), proj_size)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        worker.push(frame)

        # Pose, posture, outline
        res = pose(frame, int((now - t_start) * 1000))
        reading = classify_posture(res.landmarks, fw / fh)
        posture = smoother.update(reading.label)
        monitor.update(posture)
        geom = geometry.update(res.landmarks, fw / fh)
        still = movement.update(res.landmarks)
        outline = outliner.update(res.mask)
        zones = pressure_zones(res.landmarks, posture)

        # Wound: new result from the worker, else track the last outline
        with worker.lock:
            pending, worker.result = worker.result, None
        new_scan = False
        if pending is False:
            wound, assessment, trend = None, None, None
        elif pending is not None:
            wound = pending.moved(refine(frame, pending.poly))
            new_scan = True
        elif wound is not None and prev_gray is not None:
            poly = track(prev_gray, gray, wound.poly)
            if n % 15 == 0:
                poly = refine(frame, poly)
            wound = wound.moved(poly)
        prev_gray = gray
        wound_zone = None
        if wound is not None:
            c = wound.poly.mean(axis=0)
            wound_zone = nearest_zone((c[0] / fw, c[1] / fh), res.landmarks)
            if new_scan or n % 15 == 0:
                assessment = assess(frame, wound.poly, args.px_per_cm, wound.exudate)
            if new_scan:
                site = wound_zone or "unspecified site"
                if wound_zone and (wound.is_pressure_injury or wound.is_open):
                    monitor.wound_zones.add(wound_zone)
                history.add(site, wound.label, assessment)
                trend = history.trend(site)
                log.write("wound_scan", f"{wound.label} type={wound.wound_type} site={site} "
                          f"conf={wound.confidence:.2f} push={assessment.get('push', {}).get('total', '')}")
        warnings = posture_warnings(posture, geom, monitor, still)
        checks = check_position(posture, geom, trunk_twist(res.landmarks, fw / fh))

        # Hands -> projector-space touch
        tips = []
        if hands is not None:
            for hand in hands(frame, int((now - t_start) * 1000)):
                tip, pinch = fingertip_and_pinch(hand)
                tips.append((calib.cam_to_proj([tip])[0], pinch))
        for key in touch.update(tips, now):
            log.write("touch", key)
            if key == "scan":
                worker.scan_requested = True
            elif key == "turn":
                monitor.log_manual_turn(posture)
            elif key == "calib" and use_projector:
                calib = calibrate_auto(cap, proj_size, args.calibration) or calib
            if key in ("scan", "turn", "calib"):
                next(b for b in buttons if b.key == key).toggled = False
        show = {b.key: b.toggled for b in buttons}

        for e in monitor.events[n_events:]:
            log.write("posture", f"{e['from']} -> {e['to']} after {e['held_min']} min ({e['source']})")
        n_events = len(monitor.events)

        scene = Scene((fh, fw), res.landmarks, outline, posture, reading.confidence, zones, wound,
                      wound_zone, assessment, trend, geom, still, warnings, worker.presence, worker.status,
                      show["outline"], show["zones"], flash=int(now * 2) % 2 == 0,
                      checks=checks, show_guide=show["guide"])
        view = draw_monitor(frame, scene, monitor)
        if show["freeze"] and frozen is not None:
            canvas = frozen.copy()
        else:
            canvas = draw_projector(scene, monitor, calib)
            frozen = canvas.copy()
        touch.draw(canvas)
        if warnings and n % 300 == 1:
            log.write("alert", " | ".join(warnings))

        if args.headless:
            if args.max_frames and n >= args.max_frames:
                break
            continue
        cv2.imshow(MONITOR, view)
        if use_projector:
            cv2.imshow(PROJECTOR, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            worker.scan_requested = True
        elif key == ord("t"):
            monitor.log_manual_turn(posture)
        elif key in (ord("o"), ord("z"), ord("f"), ord("g")):
            names = {"o": "outline", "z": "zones", "f": "freeze", "g": "guide"}
            b = next(b for b in buttons if b.key == names[chr(key)])
            b.toggled = not b.toggled
        elif key == ord("c") and use_projector:
            calib = calibrate_auto(cap, proj_size, args.calibration) or calib
        elif key == ord("m") and use_projector:
            calib = calibrate_manual(cap, proj_size, args.calibration) or calib

    worker.running = False
    cap.release()
    pose.close()
    if hands is not None:
        hands.close()
    if args.headless and view is not None:
        Path(args.out).mkdir(exist_ok=True)
        cv2.imwrite(str(Path(args.out) / "monitor.jpg"), view)
        cv2.imwrite(str(Path(args.out) / "projector.jpg"), canvas)
        print(f"Processed {n} frames in {time.time() - t_start:.1f}s; posture={posture}; log={log.path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
