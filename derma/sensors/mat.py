"""Pressure mat: serial reader, simulator, and a pressure-time load model.

Protocol (same as derma_v2.py, Lunderg 18x18 mat on USB serial, 115200 baud):
  binary: 0xAA 0x55, then W*H bytes (0..255, row 0 = head end), then 1 checksum byte = sum(payload) & 0xFF
  ascii : one line per frame, W*H comma-separated numbers 0..255
  auto  : works out any of the above, or a sketch that prints one row per line, at the usual baud rates
          (AutoParser). Values may be 0..255, 0..1023 or 0..4095.

Every cell keeps "minutes under pressure": it rises while the cell is above the pressure threshold
and falls (twice as fast) while it is off-loaded. Risk = minutes / turn interval, so 1.0 means the
skin over that cell has been loaded for a full turn interval without relief.
"""

from __future__ import annotations

import glob
import math
import re
import threading
import time

import numpy as np

try:
    import serial  # pyserial
except ImportError:  # pragma: no cover - checked at connect time
    serial = None

ADC_MAX = 255.0
STALE_AFTER_S = 1.0


def find_port() -> str | None:
    """First USB serial device that looks like a mat (macOS and Linux names)."""
    for pat in ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/tty.usbmodem*", "/dev/tty.usbserial*",
                "/dev/ttyACM*", "/dev/ttyUSB*"):
        ports = sorted(glob.glob(pat))
        if ports:
            return ports[0]
    return None


def parse_binary(buf: bytearray, w: int, h: int) -> tuple[np.ndarray | None, int]:
    """Find one frame in buf. Returns (grid or None, number of bytes consumed)."""
    n = w * h
    i = 0
    while True:
        j = buf.find(b"\xaa\x55", i)
        if j < 0:
            return None, max(0, len(buf) - 1)        # keep a possible trailing 0xAA
        if len(buf) < j + 2 + n + 1:
            return None, j                            # wait for the rest
        payload = bytes(buf[j + 2:j + 2 + n])
        if (sum(payload) & 0xFF) == buf[j + 2 + n]:
            grid = np.frombuffer(payload, np.uint8).astype(np.float32).reshape(h, w) / ADC_MAX
            return grid, j + 3 + n
        i = j + 1                                     # bad checksum: look for the next header


def parse_ascii(line: bytes | str, w: int, h: int) -> np.ndarray | None:
    if isinstance(line, bytes):
        line = line.decode("ascii", "ignore")
    try:
        vals = np.array([float(v) for v in line.replace(";", ",").split(",") if v.strip()], np.float32)
    except ValueError:
        return None
    if vals.size != w * h:
        return None
    return (vals / ADC_MAX).clip(0, 1).reshape(h, w)


NUM = re.compile(rb"(?<![A-Za-z0-9.])-?\d+(?:\.\d+)?")
BINARY_SIZES = [(18, 18), (16, 16), (32, 32), (28, 10), (10, 28), (24, 24), (8, 8)]
BAUDS = (115200, 9600, 57600, 230400, 250000, 500000, 1000000, 38400, 19200)


def _isqrt(n: int) -> int:
    return int(math.isqrt(n))


class AutoParser:
    """Works out what an unknown mat sketch sends, from its serial output.

    binary: 0xAA 0x55 frames (the derma_v2 protocol) of a common size
    text:   a whole frame per line, or one row per line with a blank / text line between frames;
            numbers separated by commas, spaces, tabs or semicolons
    """

    def __init__(self, w: int = 18, h: int = 18):
        self.w, self.h = w, h
        self.buf = bytearray()
        self.mode: str | None = None
        self.size: tuple[int, int] | None = None
        self.rows: list[list[float]] = []
        self.seen_sep = False
        self.vmax = 0.0
        self.sample = ""
        self.layout = ""

    def describe(self) -> str:
        if self.mode == "binary" and self.size:
            return f"binary frames {self.size[0]}×{self.size[1]}"
        return f"text, {self.layout}" if self.mode == "text" and self.layout else (self.mode or "")

    def feed(self, data: bytes) -> list[np.ndarray]:
        self.buf += data
        if self.mode != "text" and (self.mode == "binary" or b"\xaa\x55" in self.buf):
            out = self._binary()
            if out or self.mode == "binary":
                return out
        # binary frames can contain a newline byte: only read lines when the bytes look like text
        if self.mode == "text" or (b"\n" in self.buf and self._looks_text()):
            return self._text()
        if len(self.buf) > 1 << 16:
            del self.buf[:-4096]
        return []

    def _looks_text(self) -> bool:
        tail = bytes(self.buf[-512:])
        printable = sum(1 for b in tail if 32 <= b < 127 or b in (9, 10, 13))
        return printable >= 0.97 * len(tail)

    def _binary(self) -> list[np.ndarray]:
        out = []
        if self.size is None:
            for w, h in [(self.w, self.h)] + [s for s in BINARY_SIZES if s != (self.w, self.h)]:
                g1, used1 = parse_binary(self.buf, w, h)
                if g1 is None:
                    continue
                g2, _ = parse_binary(self.buf[used1:], w, h)
                if g2 is not None or (w, h) == (self.w, self.h):
                    self.size, self.mode = (w, h), "binary"
                    break
            if self.size is None:
                return out
        w, h = self.size
        while True:
            grid, used = parse_binary(self.buf, w, h)
            del self.buf[:used]
            if grid is None:
                break
            out.append(grid)
        if len(self.buf) > 8 * w * h + 64:
            del self.buf[:-2 * w * h]
        return out

    def _grid(self, nums, rows: int, cols: int) -> np.ndarray:
        a = np.asarray(nums, np.float32).reshape(rows, cols)
        self.vmax = max(self.vmax, float(a.max(initial=0)))
        full = (1.0 if self.vmax <= 1.0 else 255.0 if self.vmax <= 255 else 1023.0 if self.vmax <= 1023
                else 4095.0 if self.vmax <= 4095 else self.vmax)
        return (np.clip(a, 0, None) / full).clip(0, 1)

    def _flush(self) -> list[np.ndarray]:
        rows, self.rows = self.rows, []
        if not rows:
            return []
        self.layout = f"one row per line, {len(rows[0])}×{len(rows)}"
        return [self._grid([v for r in rows for v in r], len(rows), len(rows[0]))]

    def _text(self) -> list[np.ndarray]:
        out = []
        while True:
            j = self.buf.find(b"\n")
            if j < 0:
                if len(self.buf) > 1 << 16:
                    del self.buf[:-4096]
                break
            line = bytes(self.buf[:j]).strip(b"\r \t")
            del self.buf[:j + 1]
            text = line.decode("ascii", "ignore")
            if text and not self.sample:
                self.sample = text[:60]
            nums = [float(v) for v in NUM.findall(line)]
            n = len(nums)
            letters = any(c.isalpha() for c in text)
            if n == 0 or (letters and n <= 2):          # blank line, "Frame 12", "-----": between frames
                if self.rows:
                    self.seen_sep = True
                out += self._flush()
                continue
            self.mode = "text"
            k = _isqrt(n)
            if n == self.w * self.h or (n >= 16 and k * k == n):
                out += self._flush()
                rows, cols = (self.h, self.w) if n == self.w * self.h else (k, k)
                self.layout = f"one frame per line, {cols}×{rows}"
                out.append(self._grid(nums, rows, cols))
                continue
            if n < 4 and not self.seen_sep:             # a few single sensors, one reading per line
                out += self._flush()
                self.layout = f"{n} sensor{'s' if n > 1 else ''} per line"
                out.append(self._grid(nums, 1, n))
                continue
            if self.rows and len(self.rows[-1]) != n:
                out += self._flush()
            self.rows.append(nums)
            expect = self.h if n == self.w else (n if not self.seen_sep else 0)
            if (expect and len(self.rows) >= expect) or len(self.rows) >= 64:
                out += self._flush()
        return out


def simulated_frame(t: float, w: int = 18, h: int = 18) -> np.ndarray:
    """A patient on the back who tilts to one side every few minutes."""
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = xx / (w - 1.0), yy / (h - 1.0)
    turn = 0.5 + 0.5 * math.cos(2 * math.pi * t / 240.0)
    lat = 0.10 * (1.0 - turn)

    def blob(cx, cy, sx, sy, amp):
        return amp * np.exp(-(((u - cx) / sx) ** 2 + ((v - cy) / sy) ** 2))

    g = (blob(0.50 + lat, 0.45, 0.10, 0.07, 0.95 * turn + 0.15)      # sacrum
         + blob(0.42 + lat, 0.93, 0.06, 0.05, 0.80 * turn)           # heels
         + blob(0.58 + lat, 0.93, 0.06, 0.05, 0.80 * turn)
         + blob(0.38 + lat, 0.18, 0.08, 0.06, 0.45 * turn)           # shoulder blades
         + blob(0.62 + lat, 0.18, 0.08, 0.06, 0.45 * turn)
         + blob(0.50, 0.04, 0.06, 0.04, 0.40)                        # back of head
         + blob(0.50 + lat, 0.70, 0.14, 0.12, 0.25)                  # thighs
         + blob(0.78, 0.45, 0.05, 0.08, 0.9 * (1 - turn)))           # hip when tilted
    g += np.random.default_rng(int(t * 10)).normal(0, 0.01, g.shape)
    return g.clip(0, 1).astype(np.float32)


class MatReader:
    """Reads frames in a background thread and keeps the newest one.

    status: off | connecting | live | stale | disconnected | simulated
    """

    def __init__(self, port: str | None = "auto", baud: int = 115200, protocol: str = "binary",
                 size: tuple[int, int] = (18, 18), simulate: bool = False, flip: bool = False,
                 fallback: bool = False):
        self.w, self.h = size
        self.port_arg = port
        self.port = None
        self.baud, self.protocol, self.flip = baud, protocol, flip
        self.simulate = simulate
        self.fallback = fallback          # show demo values while no real frames arrive
        self.lock = threading.Lock()
        self.grid: np.ndarray | None = None
        self.ts = 0.0
        self.real_ts = 0.0
        self.seq = 0
        self._status = "off" if (port is None and not simulate) else "connecting"
        self.detail = ""
        self.fmt = ""
        self.running = True
        if self._status != "off":
            threading.Thread(target=self._loop, daemon=True, name="MatReader").start()
            if fallback and not simulate:
                threading.Thread(target=self._fallback_loop, daemon=True, name="MatDemo").start()

    @property
    def status(self) -> str:
        if self._status == "live" and time.time() - self.ts > STALE_AFTER_S:
            return "stale"
        return self._status

    def latest(self):
        with self.lock:
            return self.seq, None if self.grid is None else self.grid.copy()

    def publish(self, grid: np.ndarray, status: str = "live"):
        if self.flip:
            grid = grid[::-1, ::-1]
        with self.lock:
            self.grid, self.ts = grid, time.time()
            self.h, self.w = grid.shape[:2]
            self.seq += 1
            if status == "live":
                self.real_ts = self.ts
        self._status = status

    @property
    def demo(self) -> bool:
        """True while the values on screen are demo values, not the mat's."""
        return self._status == "simulated"

    def _set(self, status: str, detail: str | None = None):
        if detail is not None:
            self.detail = detail
        if not self.fallback or status == "live":   # with a fallback the demo keeps the status
            self._status = status

    def _loop(self):
        t0 = time.time()
        while self.running:
            if self.simulate:
                self.publish(simulated_frame(time.time() - t0, self.w, self.h), "simulated")
                time.sleep(0.1)
                continue
            try:
                self._run_serial()
            except Exception as e:
                msg = str(e)
                if "busy" in msg.lower() or "errno 16" in msg.lower():
                    msg = (f"{self.port} is busy: close the Arduino IDE Serial Monitor or Serial Plotter "
                           "(or any other app using the mat).")
                self._set("disconnected", msg)
            time.sleep(2.0)

    def _fallback_loop(self):
        t0 = time.time()
        while self.running:
            if time.time() - self.real_ts > 3.0:
                self.publish(simulated_frame(time.time() - t0, self.w, self.h), "simulated")
            time.sleep(0.1)

    def _run_serial(self):
        if serial is None:
            raise RuntimeError("pyserial is not installed (pip install pyserial)")
        port = find_port() if self.port_arg in (None, "auto") else self.port_arg
        if not port:
            raise RuntimeError("No USB serial device found. Plug in the mat.")
        self.port = port
        if self.protocol != "auto":
            self._set("connecting", port)
            self._read_port(port, self.baud, None)
            return
        bauds = [self.baud] + [b for b in BAUDS if b != self.baud]
        sample = ""
        for baud in bauds:
            self._set("connecting", f"{port}: listening at {baud} baud")
            got, sample = self._read_port(port, baud, 6.0, sample)
            if got or not self.running:
                return
        raise RuntimeError(f"{port} is connected, but sends nothing Derma can read (tried {len(bauds)} baud rates)."
                           + (f" It printed: {sample!r}" if sample else " It printed nothing."))

    def _read_port(self, port: str, baud: int, probe_s: float | None, sample: str = ""):
        """Read frames until the port closes. With probe_s, give up if no frame arrives in time."""
        parser = AutoParser(self.w, self.h) if self.protocol == "auto" else None
        frames = 0
        with serial.Serial(port, baud, timeout=0.25) as ser:
            ser.reset_input_buffer()
            t_open = time.time()
            buf = bytearray()
            while self.running and not self.simulate:
                if probe_s and not frames and time.time() - t_open > probe_s:
                    return False, (parser.sample if parser and parser.sample else sample)
                if self.protocol == "ascii":
                    grid = parse_ascii(ser.readline(), self.w, self.h)
                    if grid is not None:
                        frames += 1
                        self._live(grid, port, baud, "text, one frame per line")
                    continue
                data = ser.read(max(1, ser.in_waiting or 1))
                if parser is not None:
                    for grid in parser.feed(data):
                        frames += 1
                        self._live(grid, port, baud, parser.describe())
                    continue
                buf += data
                while True:
                    grid, used = parse_binary(buf, self.w, self.h)
                    del buf[:used]
                    if grid is None:
                        break
                    frames += 1
                    self._live(grid, port, baud, "binary frames")
                if len(buf) > 8 * self.w * self.h:
                    del buf[:-2 * self.w * self.h]
        return frames > 0, sample

    def _live(self, grid, port, baud, fmt):
        self.fmt = f"{fmt} at {baud} baud"
        self.detail = f"{port} · {self.fmt}"
        self.publish(grid, "live")


def region_table(w: int = 18, h: int = 18) -> list[tuple[str, np.ndarray]]:
    """Body regions on the mat, head at row 0 (scaled from the 18x18 layout)."""
    def sc(a, n):
        return int(round(a * n / 18))
    out = []
    for name, r0, r1, c0, c1 in [
            ("back of head", 0, 2, 0, 18), ("left shoulder blade", 2, 5, 0, 9),
            ("right shoulder blade", 2, 5, 9, 18), ("mid back", 5, 7, 0, 18), ("sacrum", 7, 10, 5, 13),
            ("left hip", 7, 10, 0, 5), ("right hip", 7, 10, 13, 18), ("left thigh", 10, 13, 0, 9),
            ("right thigh", 10, 13, 9, 18), ("calves", 13, 15, 0, 18), ("left heel", 15, 18, 0, 9),
            ("right heel", 15, 18, 9, 18)]:
        m = np.zeros((h, w), bool)
        m[sc(r0, h):sc(r1, h), sc(c0, w):sc(c1, w)] = True
        out.append((name, m))
    return out


ADVICE = {
    "sacrum": "Turn to a 30° side tilt with a wedge behind the back to take weight off the sacrum.",
    "heel": "Float the heels: pillow lengthwise under the calves so the heels hang free.",
    "hip": "Roll off this hip toward the other side and pad the hip bone.",
    "shoulder": "Ease off this shoulder blade: bring the arm forward, pillow under the upper back.",
    "head": "Turn the head the other way on a soft pillow.",
    "thigh": "Change the leg position and put a pillow between the knees.",
    "calves": "Support the full length of the calves, not one point.",
    "mid back": "Small side tilt and smooth out wrinkled bedding under the back.",
}


def advice_for(region: str) -> str:
    return next((v for k, v in ADVICE.items() if k in region), "Reposition to take weight off this area.")


class PressureModel:
    """Minutes under pressure per cell and per region."""

    def __init__(self, w: int = 18, h: int = 18, threshold: float = 0.35, recovery: float = 2.0,
                 max_gap_s: float = 5.0):
        self.w, self.h = w, h
        self.max_gap_s = max_gap_s      # a longer gap between frames (mat unplugged) is not counted
        self.threshold = threshold
        self.recovery = recovery
        self.load = np.zeros((h, w), np.float32)      # minutes
        self.regions = region_table(w, h)
        self.last_t: float | None = None
        self.grid = np.zeros((h, w), np.float32)

    def update(self, grid: np.ndarray, now: float) -> None:
        dt_min = 0.0 if self.last_t is None else min(self.max_gap_s, max(0.0, now - self.last_t)) / 60
        self.last_t = now
        self.grid = grid
        on = grid >= self.threshold
        self.load = np.where(on, self.load + dt_min, np.maximum(0, self.load - dt_min * self.recovery))

    def summary(self, limit_min: float) -> list[dict]:
        out = []
        for name, m in self.regions:
            if not m.any():
                continue
            p = self.grid[m]
            load = float(self.load[m].max())
            out.append({"name": name, "mean": float(p.mean()), "peak": float(p.max()),
                        "load_min": load, "risk": load / max(1e-6, limit_min)})
        return sorted(out, key=lambda r: (-r["risk"], -r["peak"]))

    def warnings(self, limit_min: float) -> list[str]:
        w = []
        for r in self.summary(limit_min):
            if r["risk"] >= 1.0:
                w.append(f"Mat: {r['name']} under pressure for {r['load_min']:.0f} min. {advice_for(r['name'])}")
            elif r["risk"] >= 0.75:
                w.append(f"Mat: {r['name']} under pressure for {r['load_min']:.0f} min, turn due soon.")
        return w[:3]
