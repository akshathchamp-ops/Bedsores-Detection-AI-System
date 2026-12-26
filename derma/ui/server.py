"""derma-ui: live camera, AI and outlines in the browser. No projector needed.

    derma-ui                      camera 0, opens http://127.0.0.1:8765
    derma-ui --camera 1           another camera (or switch cameras on the page)
    derma-ui --hd                 ask the camera for 1920x1080 (sharper follow-zoom)
    derma-ui --no-wound           posture and outlines only (no YOLO / Gemma)
    derma-ui --demo               simulated patient, no camera (scenarios: normal, empty, error)
    derma-ui --edition wound      Open Wound Detection: camera only, no pressure mat

Screen guard: when the camera can see the screen that shows this page, the page's corner
markers are found and that area is blacked out in the video (no endless picture-in-picture),
people standing in front of it stay visible, and touching the screen works like a touchscreen.

Only the Python standard library is used for serving: the video is an MJPEG stream,
the state is a Server-Sent Events stream, actions are small JSON POSTs.
Binds to 127.0.0.1 by default; nothing leaves this computer.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from ..engine import Engine, WoundWorker, state_dict
from ..patient.animals import AnimalDetector, AnimalWorker
from ..patient.animal_pose import AnimalPose
from ..screen import QUIET, ScreenGuard, marker_bits, marker_png
from ..sensors.mat import MatReader, PadCall
from .alarm import Alarm
from .voice import VoiceCommands
from .cameras import camera_names, list_cameras
from .pointer import GuardSnapshot, HandPointer

STATIC = Path(__file__).resolve().parent / "static"
HAND_POINTS = (15, 16, 17, 18, 19, 20, 21, 22)       # pose landmarks: wrists, pinkies, index fingers, thumbs


def _corners(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


class Runner(threading.Thread):
    """Reads frames, runs the engine, keeps the latest JPEG and state for the HTTP handlers."""

    def __init__(self, open_source, engine_factory, source_name: str, jpeg_quality: int = 80,
                 camera_id: str | None = None, guard: ScreenGuard | None = None,
                 pointer: HandPointer | None = None, find_cameras=None, loop_files: bool = True,
                 voice: bool = False, edition: str = "bedside"):
        super().__init__(daemon=True)
        self.edition = edition                  # bedside, or wound: Open Wound Detection (camera only)
        self.open_source = open_source          # open_source(camera_id) -> cv2.VideoCapture-like
        self.engine_factory = engine_factory
        self.source_name = source_name
        self.camera_id = camera_id
        self.quality = jpeg_quality
        self.guard = guard
        self.pointer = pointer
        self.find_cameras = find_cameras        # find_cameras(current_id) -> [{"id", "label", "size"}]
        self.loop_files = loop_files
        self.cameras: list[dict] = [{"id": camera_id, "label": source_name, "size": None}] if camera_id else []
        self.camera_names: list[str] = []
        self.cameras_busy = False
        self.switch_to: str | None = None
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.state: dict = {"camera": {"state": "starting", "detail": "", "source": source_name}}
        self.seq = 0                            # state updates
        self.video_seq = 0                      # video frames
        self.frame_cond = threading.Condition()     # camera thread -> analyzer
        self.frame = None
        self.frame_seq = 0
        self.keep: np.ndarray | None = None     # what the screen blackout leaves visible (people, hands)
        self.file_fps = 30.0
        self.paused = False
        self.running = True
        self.engine: Engine | None = None
        self.actions: list[dict] = []
        self.fps = 0.0                          # camera frames per second
        self.ai_fps = 0.0                       # analysed frames per second
        self.alarm = Alarm()
        self.pad_call = PadCall()               # the pressure pad calls the nurse when it stays High
        # "help" calls the nurse, "stop" stops the alarm (handled with the other actions)
        self.voice = VoiceCommands(voice, lambda w: self.actions.append(
            {"action": "nurse", "value": w == "help", "source": f'said "{w}"'}))

    # --- publishing -----------------------------------------------------------
    def _publish(self, jpeg, state):
        with self.cond:
            if jpeg is not None:
                self.jpeg = jpeg
                self.video_seq += 1
            self.state = state
            self.seq += 1
            self.cond.notify_all()

    def _camera(self, st, detail=""):
        return {"state": st, "detail": detail, "source": self.source_name, "fps": round(self.fps, 1),
                "ai_fps": round(self.ai_fps, 1), "paused": self.paused, "id": self.camera_id}

    def _extras(self, state: dict, now: float, people: list) -> dict:
        g, p = self.guard, self.pointer
        state["screen"] = dict(g.state(now), available=True) if g is not None else \
            {"available": False, "enabled": False, "active": False, "quad": None}
        state["hands"] = {"state": p.state, "detail": p.detail, "enabled": p.enabled, "far": p.far} if p is not None \
            else {"state": "off", "detail": "", "enabled": False, "far": 0}
        state["pointer"] = p.latest() if p is not None and p.enabled else None
        state["people"] = people
        state["nurse"] = dict(self.alarm.state(), pad_call=self.pad_call.enabled)
        state["voice"] = self.voice.state_dict()
        state["palms"] = p.latest_palms() if p is not None and p.enabled else None
        state["hand_pts"] = p.latest_hands() if p is not None and p.enabled else None
        state["cameras"] = {"items": self.cameras, "names": self.camera_names, "busy": self.cameras_busy,
                            "current": self.camera_id}
        state["edition"] = self.edition
        return state

    def _error(self, detail: str):
        self._publish(None, self._extras({"camera": self._camera("error", detail)}, time.time(), []))

    # --- cameras --------------------------------------------------------------------
    def _open(self, cam_id):
        cap = self.open_source(cam_id)
        if cap is not None and not cap.isOpened():
            cap.release()
            cap = None
        return cap

    def refresh_cameras(self, delay: float = 0.0):
        if self.find_cameras is None or self.cameras_busy:
            return
        self.cameras_busy = True

        def work():
            try:
                time.sleep(delay)
                self.cameras = self.find_cameras(self.camera_id)
                if not self.camera_names:
                    self.camera_names = camera_names()
            except Exception:
                pass
            finally:
                self.cameras_busy = False
        threading.Thread(target=work, daemon=True, name="CameraList").start()

    def _label(self, cam_id: str) -> str:
        return f"Camera {cam_id}" if str(cam_id).isdigit() else Path(str(cam_id)).name

    def _switch(self, cap, new_id):
        """Open camera new_id; on failure go back to the current one."""
        if cap is not None:
            cap.release()
        nxt = self._open(new_id)
        if nxt is None:
            time.sleep(0.3)
            nxt = self._open(new_id)            # macOS sometimes needs a second try right after a release
        if nxt is None:
            self.engine.log.write("session", f"Could not open {self._label(new_id)}; staying on {self.source_name}")
            return self._open(self.camera_id)
        self.camera_id, self.source_name = str(new_id), self._label(new_id)
        self.engine.log.write("session", f"Switched to {self.source_name}")
        return nxt

    # --- main loop --------------------------------------------------------------------
    # Two threads: this one reads the camera and sends every frame to the browser as soon as
    # it arrives (camera speed, up to 60 fps); the analyzer runs the AI on the newest frame
    # and sends the state. A slow model never holds the video back.
    def run(self):
        try:
            self.engine = self.engine_factory()
        except Exception as e:  # model download or load failure
            self._error(f"Could not start the models: {e}")
            return
        threading.Thread(target=self._analyze_loop, daemon=True, name="Analyzer").start()
        cap = self._open(self.camera_id)
        self.refresh_cameras(delay=2.0)
        last = time.time()
        frame = None
        is_file = not str(self.camera_id).isdigit() and self.find_cameras is not None
        while self.running:
            if self.switch_to is not None:
                new, self.switch_to = self.switch_to, None
                if str(new) != str(self.camera_id) or cap is None:
                    cap, frame = self._switch(cap, new), None
                    is_file = not str(self.camera_id).isdigit() and self.find_cameras is not None
            if cap is None:
                self._error(f"Could not open {self.source_name}. On a Mac: System Settings > Privacy & Security "
                            f"> Camera, allow Terminal. Or pick another camera above.")
                time.sleep(0.5)
                continue
            if not self.paused or frame is None:
                ok, frame = cap.read()
                if not ok and is_file and self.loop_files:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)     # a test video: play it again
                    ok, frame = cap.read()
                if not ok:
                    frame = None
                    self._error("The camera stopped sending frames. Pick another camera above, "
                                "or unplug and replug it.")
                    time.sleep(1.0)
                    continue
                if is_file:
                    time.sleep(max(0.0, 1 / self.file_fps - (time.time() - last)))
            else:
                time.sleep(0.1)                     # paused: the same frame, a few times a second
            with self.frame_cond:
                self.frame, self.frame_seq = frame, self.frame_seq + 1
                self.frame_cond.notify_all()
            self._show(frame)
            now = time.time()
            dt = max(1e-3, now - last)
            self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt
            last = now
        if cap is not None:
            cap.release()
        with self.frame_cond:
            self.frame_cond.notify_all()
        self.engine.close()
        self.alarm.stop()
        self.voice.running = False
        if self.pointer is not None:
            self.pointer.running = False

    def _show(self, frame):
        """Black out the screen (with the newest keep-mask from the analyzer), encode, send."""
        g, shown = self.guard, frame
        if g is not None and g.active():
            shown = g.apply(frame, self.keep)
        if self.pointer is not None and self.pointer.enabled:
            self.pointer.push(shown, GuardSnapshot(g))
        ok, buf = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.video_seq += 1
                self.cond.notify_all()

    def _analyze_loop(self):
        seq, last = 0, time.time()
        while self.running:
            with self.frame_cond:
                self.frame_cond.wait_for(lambda: self.frame_seq != seq or not self.running, timeout=0.5)
                frame, new = self.frame, self.frame_seq
            self._apply_actions()
            if frame is None or new == seq or not self.running:
                continue
            seq = new
            try:
                self._process(frame)
            except Exception as e:                  # keep the video going whatever the AI does
                self.engine.log.write("session", f"Analysis error: {e}")
                time.sleep(0.2)
                continue
            now = time.time()
            dt = max(1e-3, now - last)
            self.ai_fps = 0.9 * self.ai_fps + 0.1 / dt if self.ai_fps else 1.0 / dt
            last = now

    def _process(self, frame):
        now = time.time()
        eng, g = self.engine, self.guard
        fh, fw = frame.shape[:2]
        if g is not None:
            g.detect(frame, now)
            eng.pose_filter = g.pose_filter
            eng.reflection = g.reflection_norm if g.active(now) else None
        st = eng.step(frame)
        if self.pointer is not None and self.pointer.enabled:
            self.pointer.set_pose(eng.last_landmarks, now)      # finds far-away hands, and the cursor box
            self.pointer.set_animals(st.animals, eng.animals.latest_people(), now)      # paws never control anything

        people, keep_polys = [], []
        for a in eng.animals.latest_people():
            pts = a.poly if a.poly is not None and len(a.poly) >= 3 else _corners(a.box)
            refl = bool(g is not None and g.reflection_norm(pts))
            if not refl:
                keep_polys.append(pts)
            people.append({"box": [round(float(v), 4) for v in a.box], "confidence": round(a.confidence, 2),
                           "poly": None if a.poly is None else [[round(float(x), 4), round(float(y), 4)] for x, y in a.poly],
                           "reflection": refl})
        if g is not None and eng.last_mask is None and keep_polys:
            g.track(max(keep_polys, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1])) * (fw, fh), now)

        if g is not None and g.active(now):
            lm = eng.last_landmarks
            hands = [] if lm is None else [lm[i, :2] for i in HAND_POINTS if lm[i, 3] >= 0.3]
            self.keep = g.keep_mask(frame.shape, eng.last_mask, keep_polys, hands)
        else:
            self.keep = None

        self._watch_pad(st.mat_regions, now)
        state = state_dict(st, eng)
        state["camera"] = self._camera("paused" if self.paused else "live")
        state["settings"] = {"turn_minutes": eng.monitor.interval, "px_per_cm": eng.px_per_cm}
        self._publish(None, self._extras(state, now, people))

    def _watch_pad(self, regions, now: float):
        """High for 5 seconds on the pressure pad: call the nurse. Only with the pad's own values, never with
        the demo values shown while no pad is connected (a chosen simulator counts, to try it out)."""
        mat = self.engine.mat
        real = mat.status == "live" or (mat.status == "simulated" and not getattr(mat, "fallback", False))
        area = self.pad_call.update(regions if real else [], now)
        if area and not self.alarm.active:
            est = " (estimated)" if getattr(mat, "mode", "grid") == "load" else ""
            self.alarm.start("pressure pad", f"{area.capitalize()}{est}: high for {self.pad_call.hold_s:.0f} seconds")
            self.engine.log.write("alert", f"Nurse called by pressure pad: {self.alarm.detail}")

    def _apply_actions(self):
        while self.actions:
            a = self.actions.pop(0)
            eng, kind = self.engine, a.get("action")
            if kind == "scan":
                eng.request_scan()
            elif kind == "turn":
                eng.log_turn()
            elif kind == "clear_wound":
                eng.clear_wound()
                eng.log.write("scan", "Wound outline cleared")
            elif kind == "add_site" and a.get("site"):
                eng.add_wound_site(str(a["site"])[:60])
            elif kind == "remove_site" and a.get("site"):
                eng.monitor.wound_zones.discard(a["site"])
                eng.log.write("wound_site", f"Removed {a['site']} from wound sites")
            elif kind == "pause":
                self.paused = bool(a.get("value", not self.paused))
            elif kind == "settings":
                if a.get("turn_minutes"):
                    eng.monitor.interval = max(5.0, min(480.0, float(a["turn_minutes"])))
                if "px_per_cm" in a:
                    v = a["px_per_cm"]
                    eng.px_per_cm = float(v) if v not in (None, "", 0) else None
                eng.log.write("settings", f"Turn interval {eng.monitor.interval:.0f} min, scale "
                                          f"{eng.px_per_cm or 'not set'} px/cm")
            elif kind == "camera" and a.get("id") is not None:
                self.switch_to = str(a["id"])[:300]
            elif kind == "refresh_cameras":
                self.refresh_cameras()
            elif kind == "screen_layout" and self.guard is not None:
                try:
                    self.guard.set_layout(float(a.get("w", 0)), float(a.get("h", 0)), a.get("markers") or [])
                except (TypeError, ValueError):
                    pass
            elif kind == "guard" and self.guard is not None:
                self.guard.enabled = bool(a.get("value", not self.guard.enabled))
                if not self.guard.enabled:
                    self.guard.quad = None
            elif kind == "nurse":
                on = bool(a.get("value", not self.alarm.active))
                if on and not self.alarm.active:
                    self.alarm.start(str(a.get("source") or "button")[:40])
                    eng.log.write("alert", f"Nurse called: bedsore pain alert ({a.get('source') or 'button'})")
                elif not on and self.alarm.active:
                    secs = time.time() - self.alarm.since
                    self.alarm.stop()
                    eng.log.write("alert", f"Nurse alert stopped after {secs:.0f} s ({a.get('source') or 'button'})")
            elif kind == "pad_call":
                self.pad_call.enabled = bool(a.get("value", not self.pad_call.enabled))
            elif kind == "mat_zero":
                eng.mat.zero_now()
                eng.log.write("mat", "Mat zeroed: it now reads 0 with this load")
            elif kind == "hands" and self.pointer is not None:
                self.pointer.enabled = bool(a.get("value", not self.pointer.enabled))


def make_handler(runner: Runner):
    marker_cache: dict[int, bytes] = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code, body: bytes, ctype: str, cache: str = "no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/stream.mjpg":
                return self._mjpeg()
            if path == "/events":
                return self._sse()
            if path == "/api/state":
                return self._send(200, json.dumps(runner.state, default=_json_default).encode(), "application/json")
            if path == "/api/markers":
                body = {"quiet": QUIET, "bits": {i: marker_bits(i) for i in range(4)}}
                return self._send(200, json.dumps(body).encode(), "application/json", "max-age=86400")
            m = re.fullmatch(r"/marker/([0-3])\.png", path)
            if m:
                i = int(m.group(1))
                if i not in marker_cache:
                    marker_cache[i] = marker_png(i)
                return self._send(200, marker_cache[i], "image/png", "max-age=86400")
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            f = (STATIC / rel).resolve()
            if STATIC not in f.parents or not f.is_file():
                return self._send(404, b"Not found", "text/plain")
            if rel == "index.html":
                return self._send(200, page(runner.edition), "text/html; charset=utf-8")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if f.suffix == ".woff2":
                ctype = "font/woff2"
            self._send(200, f.read_bytes(), ctype)

        def do_POST(self):
            if self.path != "/api/action":
                return self._send(404, b"Not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b'{"ok":false}', "application/json")
            if not isinstance(body, dict):
                return self._send(400, b'{"ok":false}', "application/json")
            runner.actions.append(body)
            self._send(200, b'{"ok":true}', "application/json")

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while runner.running:
                    with runner.cond:
                        runner.cond.wait_for(lambda: runner.video_seq != seq, timeout=2.0)
                        seq, jpeg = runner.video_seq, runner.jpeg
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq, last = -1, 0.0
            try:
                while runner.running:
                    with runner.cond:
                        runner.cond.wait_for(lambda: runner.seq != seq, timeout=2.0)
                        seq, state = runner.seq, runner.state
                    wait = 1 / 30 - (time.time() - last)
                    if wait > 0:
                        time.sleep(wait)
                    last = time.time()
                    self.wfile.write(b"data: " + json.dumps(state, default=_json_default).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def page(edition: str) -> bytes:
    """index.html for this edition (the page reads it before its first frame arrives)."""
    html = (STATIC / "index.html").read_text()
    if edition == "wound":
        html = html.replace('data-edition="bedside"', 'data-edition="wound"', 1)
        html = html.replace("<title>Derma - Bedside</title>", "<title>Open Wound Detection</title>", 1)
    return html.encode()


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="derma-ui", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="0", help="camera index or a video file")
    p.add_argument("--hd", action="store_true", help="ask the camera for 1920x1080 instead of 1280x720")
    p.add_argument("--fps", type=int, default=60, help="frames per second to ask the camera for")
    p.add_argument("--demo", nargs="?", const="normal", choices=["normal", "empty", "error"],
                   help="simulated patient instead of a camera")
    p.add_argument("--edition", choices=["bedside", "wound"], default="bedside",
                   help="bedside: camera and pressure mat; wound: Open Wound Detection, camera only")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.add_argument("--no-wound", action="store_true", help="skip YOLO / Gemma wound models")
    p.add_argument("--no-animals", action="store_true", help="skip the animal alerts")
    p.add_argument("--no-people", action="store_true", help="skip the YOLO person outline (backup to the pose model)")
    p.add_argument("--no-guard", action="store_true", help="do not look for the screen in the camera view")
    p.add_argument("--no-hands", action="store_true", help="no hand pointer (touch the screen / point at it)")
    p.add_argument("--no-voice", action="store_true", help="do not listen to the microphone for \"help\" and \"stop\"")
    p.add_argument("--mat", default="auto",
                   help="pressure mat serial port, 'auto' to find it, 'sim' for the simulator, "
                        "'sim-load' for a simulated one-sensor mat (strain gauge), 'off' to disable")
    p.add_argument("--mat-baud", type=int, default=115200)
    p.add_argument("--mat-protocol", choices=["auto", "binary", "ascii"], default="auto")
    p.add_argument("--mat-size", default="18x18", help="sensor columns x rows")
    p.add_argument("--mat-flip", action="store_true", help="the mat's head end is at the last row")
    p.add_argument("--mat-whole-body", action="store_true",
                   help="count pressure on the whole mat (default: only the lower body, hips to heels)")
    p.add_argument("--mat-fallback", action="store_true",
                   help="show demo pressure values until the mat sends real ones")
    p.add_argument("--pose-model", default="pose_full", choices=["pose_lite", "pose_full", "pose_heavy"])
    p.add_argument("--poses", type=int, default=1, help="people the pose model looks for (the biggest real one is used)")
    p.add_argument("--turn-minutes", type=float, default=120.0)
    p.add_argument("--px-per-cm", type=float, default=None)
    p.add_argument("--wound-site", action="append", default=[])
    p.add_argument("--log-dir", default="logs")
    return p.parse_args(argv)


def _size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def build_mat(args) -> MatReader:
    if args.mat == "off" or getattr(args, "edition", "bedside") == "wound":     # the wound edition needs no mat
        m = MatReader(None, size=_size(args.mat_size))
    else:
        sim = "load" if args.mat == "sim-load" else args.mat == "sim"
        m = MatReader(None if sim else args.mat, args.mat_baud, args.mat_protocol,
                      _size(args.mat_size), simulate=sim, flip=args.mat_flip,
                      fallback=getattr(args, "mat_fallback", False),
                      memory=None if sim else Path(args.log_dir) / "load_sensor.json")
    m.lower_only = not getattr(args, "mat_whole_body", False)
    return m


def build_runner(args) -> Runner:
    if args.demo:
        from .demo import DemoFeed, DemoPose, DemoWorker, seed_session
        feed = DemoFeed(args.demo)
        log_dir = tempfile.mkdtemp(prefix="derma-demo-")

        def factory():
            animals = AnimalWorker(False)
            animals.state = "unavailable" if args.demo == "error" else "ready"
            if args.demo == "error":
                animals.detail = "No module named 'ultralytics'. Install with: pip install -e \".[yolo]\""
            sim = (args.demo == "normal") and args.edition != "wound" and ("load" if args.mat == "sim-load" else True)
            mat = MatReader(None, simulate=sim, size=_size(args.mat_size))
            eng = Engine(DemoPose(feed), DemoWorker(feed), args.turn_minutes, args.px_per_cm or 21.5,
                         args.wound_site, log_dir, animals=animals, mat=mat)
            seed_session(eng, args.demo)
            return eng
        return Runner(lambda _id: feed, factory, f"Demo feed ({args.demo})", camera_id="demo", edition=args.edition)

    def factory():
        from functools import partial

        from ..vision import PoseSegmenter
        yolo = not (args.no_animals and args.no_people)
        detector = partial(AnimalDetector, animals=not args.no_animals, people=not args.no_people)
        eng = Engine(PoseSegmenter(args.pose_model, num_poses=max(1, args.poses)), WoundWorker(not args.no_wound),
                     args.turn_minutes, args.px_per_cm, args.wound_site, args.log_dir,
                     animals=AnimalWorker(yolo, detector, joints_factory=None if args.no_animals else AnimalPose),
                     mat=build_mat(args))
        eng.log.write("session", f"Open Wound Detection started. Camera {args.camera}" if args.edition == "wound" else
                      f"Session started. Camera {args.camera}, turn interval {args.turn_minutes:.0f} min")
        return eng

    def open_source(cam_id):
        cam_id = str(cam_id)
        cap = cv2.VideoCapture(int(cam_id) if cam_id.isdigit() else cam_id)
        if cam_id.isdigit():
            w, h = (1920, 1080) if args.hd else (1280, 720)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # newest frame, not one from a queue
        return cap

    guard = None if args.no_guard else ScreenGuard()
    pointer = None if args.no_hands else HandPointer(True, interval=0.04)
    name = f"Camera {args.camera}" if args.camera.isdigit() else Path(args.camera).name
    return Runner(open_source, factory, name, camera_id=args.camera, guard=guard, pointer=pointer,
                  find_cameras=list_cameras, voice=not args.no_voice, edition=args.edition)


def main(argv=None):
    args = parse_args(argv)
    runner = build_runner(args)
    runner.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    name = "Open Wound Detection" if args.edition == "wound" else "Derma"
    print(f"Starting {name}: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        runner.running = False
        with runner.cond:
            runner.cond.notify_all()
        server.server_close()


if __name__ == "__main__":
    main()
