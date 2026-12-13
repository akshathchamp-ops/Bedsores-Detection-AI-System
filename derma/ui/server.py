"""derma-ui: live camera, AI and outlines in the browser. No projector needed.

    derma-ui                      camera 0, opens http://127.0.0.1:8765
    derma-ui --camera 1           another camera
    derma-ui --no-wound           posture and outlines only (no YOLO / Gemma)
    derma-ui --demo               simulated patient, no camera (scenarios: normal, empty, error)

Only the Python standard library is used for serving: the video is an MJPEG stream,
the state is a Server-Sent Events stream, actions are small JSON POSTs.
Binds to 127.0.0.1 by default; nothing leaves this computer.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from ..engine import Engine, WoundWorker, state_dict
from ..patient.animals import AnimalWorker
from ..sensors.mat import MatReader

STATIC = Path(__file__).resolve().parent / "static"


class Runner(threading.Thread):
    """Reads frames, runs the engine, keeps the latest JPEG and state for the HTTP handlers."""

    def __init__(self, open_source, engine_factory, source_name: str, jpeg_quality: int = 80):
        super().__init__(daemon=True)
        self.open_source = open_source
        self.engine_factory = engine_factory
        self.source_name = source_name
        self.quality = jpeg_quality
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.state: dict = {"camera": {"state": "starting", "detail": "", "source": source_name}}
        self.seq = 0
        self.paused = False
        self.running = True
        self.engine: Engine | None = None
        self.actions: list[dict] = []
        self.fps = 0.0

    def _publish(self, jpeg, state):
        with self.cond:
            if jpeg is not None:
                self.jpeg = jpeg
            self.state = state
            self.seq += 1
            self.cond.notify_all()

    def _camera(self, st, detail=""):
        return {"state": st, "detail": detail, "source": self.source_name, "fps": round(self.fps, 1),
                "paused": self.paused}

    def run(self):
        try:
            self.engine = self.engine_factory()
        except Exception as e:  # model download or load failure
            self._publish(None, {"camera": self._camera("error", f"Could not start the models: {e}")})
            return
        cap = self.open_source()
        if cap is None or not cap.isOpened():
            self._publish(None, {"camera": self._camera(
                "error", f"Could not open {self.source_name}. On a Mac: System Settings > Privacy & Security "
                         f"> Camera, allow Terminal. Or try --camera 1.")})
            return
        last = time.time()
        frame = None
        while self.running:
            self._apply_actions()
            if not self.paused or frame is None:
                ok, frame = cap.read()
                if not ok:
                    self._publish(None, {"camera": self._camera("error", "The camera stopped sending frames.")})
                    time.sleep(1.0)
                    continue
            else:
                time.sleep(0.05)
            st = self.engine.step(frame)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(1e-3, now - last)) if self.fps else 1.0 / max(1e-3, now - last)
            last = now
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            state = state_dict(st, self.engine)
            state["camera"] = self._camera("paused" if self.paused else "live")
            state["settings"] = {"turn_minutes": self.engine.monitor.interval, "px_per_cm": self.engine.px_per_cm}
            self._publish(buf.tobytes() if ok else None, state)
        cap.release()
        self.engine.close()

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


def make_handler(runner: Runner):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/stream.mjpg":
                return self._mjpeg()
            if path == "/events":
                return self._sse()
            if path == "/api/state":
                return self._send(200, json.dumps(runner.state).encode(), "application/json")
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            f = (STATIC / rel).resolve()
            if STATIC not in f.parents or not f.is_file():
                return self._send(404, b"Not found", "text/plain")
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
                        runner.cond.wait_for(lambda: runner.seq != seq, timeout=2.0)
                        seq, jpeg = runner.seq, runner.jpeg
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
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
                    wait = 1 / 15 - (time.time() - last)
                    if wait > 0:
                        time.sleep(wait)
                    last = time.time()
                    self.wfile.write(b"data: " + json.dumps(state, default=_json_default).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="derma-ui", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="0", help="camera index or a video file")
    p.add_argument("--demo", nargs="?", const="normal", choices=["normal", "empty", "error"],
                   help="simulated patient instead of a camera")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.add_argument("--no-wound", action="store_true", help="skip YOLO / Gemma wound models")
    p.add_argument("--no-animals", action="store_true", help="skip the animal detector")
    p.add_argument("--mat", default="auto",
                   help="pressure mat serial port, 'auto' to find it, 'sim' for the simulator, 'off' to disable")
    p.add_argument("--mat-baud", type=int, default=115200)
    p.add_argument("--mat-protocol", choices=["binary", "ascii"], default="binary")
    p.add_argument("--mat-size", default="18x18", help="sensor columns x rows")
    p.add_argument("--mat-flip", action="store_true", help="the mat's head end is at the last row")
    p.add_argument("--pose-model", default="pose_full", choices=["pose_lite", "pose_full", "pose_heavy"])
    p.add_argument("--turn-minutes", type=float, default=120.0)
    p.add_argument("--px-per-cm", type=float, default=None)
    p.add_argument("--wound-site", action="append", default=[])
    p.add_argument("--log-dir", default="logs")
    return p.parse_args(argv)


def _size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def build_mat(args) -> MatReader:
    if args.mat == "off":
        return MatReader(None, size=_size(args.mat_size))
    return MatReader(None if args.mat == "sim" else args.mat, args.mat_baud, args.mat_protocol,
                     _size(args.mat_size), simulate=args.mat == "sim", flip=args.mat_flip)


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
            mat = MatReader(None, simulate=args.demo == "normal", size=_size(args.mat_size))
            eng = Engine(DemoPose(feed), DemoWorker(feed), args.turn_minutes, args.px_per_cm or 21.5,
                         args.wound_site, log_dir, animals=animals, mat=mat)
            seed_session(eng, args.demo)
            return eng
        return Runner(lambda: feed, factory, f"Demo feed ({args.demo})")

    def factory():
        from ..vision import PoseSegmenter
        eng = Engine(PoseSegmenter(args.pose_model), WoundWorker(not args.no_wound), args.turn_minutes,
                     args.px_per_cm, args.wound_site, args.log_dir,
                     animals=AnimalWorker(not args.no_animals), mat=build_mat(args))
        eng.log.write("session", f"Session started. Camera {args.camera}, turn interval {args.turn_minutes:.0f} min")
        return eng

    def open_source():
        cap = cv2.VideoCapture(int(args.camera) if args.camera.isdigit() else args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return Runner(open_source, factory, f"Camera {args.camera}" if args.camera.isdigit() else Path(args.camera).name)


def main(argv=None):
    args = parse_args(argv)
    runner = build_runner(args)
    runner.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    print(f"Derma is running at {url}  (Ctrl+C to stop)")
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
