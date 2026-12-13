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
                       m manual 4-click calibration | x mirror the camera

TV mode (--tv): a TV is the only display; everything is drawn straight from the camera view.

Research prototype. Not clinically validated. Not for diagnosis or treatment decisions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from derma.engine import Engine, WoundWorker
from derma.projection.calibration import Calibration, make_chessboard, solve_homography
from derma.projection.overlay import Scene, draw_monitor, draw_projector
from derma.projection.touch import TouchController, fingertip_and_pinch, side_panel

MONITOR, PROJECTOR = "Derma monitor", "Derma projector"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="0", help="camera index or a video file path")
    p.add_argument("--projector", default="1920x1080", help="projector resolution WxH")
    p.add_argument("--projector-x", type=int, default=None,
                   help="x offset of the projector / TV display (default: just right of the main screen)")
    p.add_argument("--no-projector", action="store_true", help="monitor window only")
    p.add_argument("--single", action="store_true",
                   help="the projector is the only display: no monitor window, camera only for hand touch")
    p.add_argument("--tv", action="store_true",
                   help="TV on the extended display, drawn straight (no projector calibration); the main screen "
                        "shows the camera feed with the tracked fingertip and the buttons")
    p.add_argument("--mirror", action="store_true", help="flip the camera left-right (camera facing you)")
    p.add_argument("--mat", default="auto", help="pressure mat: auto | serial port | sim (demo values) | off")
    p.add_argument("--mat-baud", type=int, default=115200)
    p.add_argument("--mat-protocol", choices=["binary", "ascii"], default="binary")
    p.add_argument("--mat-size", default="18x18", help="sensor columns x rows")
    p.add_argument("--mat-flip", action="store_true", help="the mat's head end is at the last row")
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


def open_camera(src: str):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Check camera permissions, or try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main_screen_width(default: int = 1920) -> int:
    """Width of the main screen in points, so a window can be put on the extended display to its right."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        w = root.winfo_screenwidth()
        root.destroy()
        return int(w) if w > 0 else default
    except Exception:
        return default


def draw_mat_panel(canvas, engine, x, y, h):
    """Pressure mat heatmap + the riskiest regions, drawn into the projection."""
    _, grid = engine.mat.latest()
    if grid is None:
        return
    gh, gw = grid.shape
    w = int(h * gw / gh)
    img = cv2.resize((np.clip(grid, 0, 1) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
    canvas[y:y + h, x:x + w] = heat
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (200, 200, 200), 2)
    tag = "PRESSURE MAT (DEMO)" if engine.mat.status == "simulated" else "PRESSURE MAT"
    cv2.putText(canvas, tag, (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
    rows = engine.pressure.summary(engine.monitor.interval)[:4]
    for i, r in enumerate(rows):
        risk = r["risk"]
        c = (80, 200, 80) if risk < 0.75 else (0, 170, 255) if risk < 1.0 else (60, 60, 255)
        txt = f"{r['name']}: {r['load_min']:.0f} min"
        cv2.putText(canvas, txt, (x + w + 24, y + 34 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, c, 2)


def calibrate_auto(cap, proj_size, path, timeout_s=15.0, preview=True) -> Calibration | None:
    show_preview = preview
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
        if show_preview:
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


def main():
    args = parse_args()
    from derma.vision import HandTracker, PoseSegmenter

    proj_size = tuple(int(v) for v in args.projector.lower().split("x"))
    use_projector = not args.no_projector and not args.headless
    single = args.single and not args.tv and use_projector
    if args.projector_x is None:
        if args.single and not args.tv:
            args.projector_x = 0                   # the projector is the Mac's only screen
        else:
            args.projector_x = main_screen_width()  # extended display, to the right of the main screen
    cap = open_camera(args.camera)
    from derma.sensors.mat import MatReader, simulated_frame
    msize = tuple(int(v) for v in args.mat_size.lower().split("x"))
    if args.mat == "off":
        mat = MatReader(None, size=msize)
    else:
        mat = MatReader(None if args.mat == "sim" else args.mat, args.mat_baud, args.mat_protocol, msize,
                        simulate=args.mat == "sim", flip=args.mat_flip)
    engine = Engine(PoseSegmenter(args.pose_model), WoundWorker(not args.no_wound), args.turn_minutes,
                    args.px_per_cm, args.wound_site, mat=mat)
    if args.mat == "sim":
        # demo values: start as if the patient has already been lying still for a while
        g = simulated_frame(0.0, mat.w, mat.h)
        engine.pressure.load[:] = (g >= engine.pressure.threshold) * (40 + 70 * g)
    hands = None if args.no_hands else HandTracker()
    buttons = side_panel(*proj_size, [("scan", "Scan wound"), ("outline", "Outline"), ("zones", "Pressure"),
                                      ("guide", "Guide"), ("turn", "Log turn"), ("freeze", "Freeze"),
                                      ("calib", "Calibrate")])
    for b in buttons:
        b.toggled = b.key in ("outline", "zones", "guide")
    touch = TouchController(buttons)

    if not args.headless and not single:
        cv2.namedWindow(MONITOR, cv2.WINDOW_NORMAL)
    if use_projector:
        cv2.namedWindow(PROJECTOR, cv2.WINDOW_NORMAL)
        cv2.imshow(PROJECTOR, np.zeros((proj_size[1], proj_size[0], 3), np.uint8))
        cv2.waitKey(1)
        # land well inside the target display, then go fullscreen there
        cv2.moveWindow(PROJECTOR, args.projector_x + (40 if args.projector_x else 0), 40 if args.projector_x else 0)
        cv2.waitKey(200)
        cv2.setWindowProperty(PROJECTOR, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    calib = None if (args.calibrate or args.tv) else Calibration.load(args.calibration)
    mirror = args.mirror
    if calib is None and use_projector and not single and not args.tv:
        calib = calibrate_auto(cap, proj_size, args.calibration)

    frozen = None
    n, t_start = 0, time.time()
    view = canvas = None
    posture = "unknown"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        n += 1
        now = time.time()
        fh, fw = frame.shape[:2]
        if calib is None:
            calib = Calibration.identity_scaled((fw, fh), proj_size)

        st = engine.step(frame, now)
        posture = st.posture

        # Hands -> projector-space touch
        tips = []
        if hands is not None:
            for hand in hands(frame, int((now - t_start) * 1000)):
                tip, pinch = fingertip_and_pinch(hand)
                tips.append((calib.cam_to_proj([tip])[0], pinch))
        for key in touch.update(tips, now):
            engine.log.write("touch", key)
            if key == "scan":
                engine.request_scan()
            elif key == "turn":
                engine.log_turn()
            elif key == "calib" and use_projector and not args.tv:
                calib = calibrate_auto(cap, proj_size, args.calibration, preview=not single) or calib
            if key in ("scan", "turn", "calib"):
                next(b for b in buttons if b.key == key).toggled = False
        show = {b.key: b.toggled for b in buttons}

        scene = Scene((fh, fw), st.landmarks, st.outline, st.posture, st.reading.confidence, st.zones, st.wound,
                      st.wound_zone, st.assessment, st.trend, st.geometry, st.still_min, st.warnings,
                      engine.worker.presence_text, engine.worker.scan.get("detail", ""),
                      show["outline"], show["zones"], flash=int(now * 2) % 2 == 0,
                      checks=st.checks, show_guide=show["guide"])
        view = draw_monitor(frame, scene, engine.monitor)
        if show["freeze"] and frozen is not None:
            canvas = frozen.copy()
        else:
            canvas = draw_projector(scene, engine.monitor, calib)
            frozen = canvas.copy()
        if show["zones"]:
            draw_mat_panel(canvas, engine, int(proj_size[0] * 0.03), int(proj_size[1] * 0.62),
                           int(proj_size[1] * 0.32))
        touch.draw(canvas)
        if single or args.tv:
            for tip, _ in tips:   # show where the camera sees the fingertip
                cv2.circle(canvas, (int(tip[0]), int(tip[1])), 14, (255, 255, 255), 3)
        if args.tv:
            # camera feed on the main screen: the TV's buttons and the fingertip, in camera pixels
            sx, sy = fw / proj_size[0], fh / proj_size[1]
            for b in buttons:
                x, y, w, h = b.rect
                c = (235, 170, 60) if b.toggled else (200, 200, 200)
                cv2.rectangle(view, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), c, 2)
                cv2.putText(view, b.label, (int(x * sx) + 6, int((y + h / 2) * sy) + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
            for tip, pinch in tips:
                cv2.circle(view, (int(tip[0] * sx), int(tip[1] * sy)), 12, (0, 255, 255), -1 if pinch else 3)

        if args.headless:
            if args.max_frames and n >= args.max_frames:
                break
            continue
        if not single:
            cv2.imshow(MONITOR, view)
        if use_projector:
            cv2.imshow(PROJECTOR, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            engine.request_scan()
        elif key == ord("t"):
            engine.log_turn()
        elif key in (ord("o"), ord("z"), ord("f"), ord("g")):
            names = {"o": "outline", "z": "zones", "f": "freeze", "g": "guide"}
            b = next(b for b in buttons if b.key == names[chr(key)])
            b.toggled = not b.toggled
        elif key == ord("x"):
            mirror = not mirror
        elif key == ord("c") and use_projector and not args.tv:
            calib = calibrate_auto(cap, proj_size, args.calibration, preview=not single) or calib
        elif key == ord("m") and use_projector and not single and not args.tv:
            calib = calibrate_manual(cap, proj_size, args.calibration) or calib

    engine.close()
    cap.release()
    if hands is not None:
        hands.close()
    if args.headless and view is not None:
        Path(args.out).mkdir(exist_ok=True)
        cv2.imwrite(str(Path(args.out) / "monitor.jpg"), view)
        cv2.imwrite(str(Path(args.out) / "projector.jpg"), canvas)
        print(f"Processed {n} frames in {time.time() - t_start:.1f}s; posture={posture}; log={engine.log.path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
