"""Pressure mat: serial reader, simulator, and a pressure-time load model.

Protocol (same as derma_v2.py, Lunderg 18x18 mat on USB serial, 115200 baud):
  binary: 0xAA 0x55, then W*H bytes (0..255, row 0 = head end), then 1 checksum byte = sum(payload) & 0xFF
  ascii : one line per frame, W*H comma-separated numbers 0..255
  auto  : works out any of the above, or a sketch that prints one row per line, at the usual baud rates
          (AutoParser). Values may be 0..255, 0..1023 or 0..4095.

Calibration (MatCalibrator) takes no time: the first frame sets each cell's zero (a cell already
pressed hard keeps a zero of at most 25 % of full scale, so a patient lying on the mat at start-up
still counts), each unloaded cell's zero then follows its average reading, the mat's own noise is
measured and anything within 3x of it reads 0,
a weak mat is scaled up to use the full range (at most 4x), and the values are smoothed so the map
does not flicker while real changes still show within a fraction of a second.
"Zero now" sets every cell's zero to what it reads now (use it with nobody on the mat).

One load sensor (a strain gauge or load cell, usually through an HX711, printing one reading per
line: "512", "Reading: 12.3 kg", "one reading: -0.0 | average: 0.0") works too (LoadSensor): it
measures the weight on the bed, whether someone is in it, and when they last moved. Where that weight
presses is then estimated from the position the camera sees (estimate_grid), so the whole map shows
it; the page says that these spots are estimated.

Every cell keeps "minutes under pressure": it rises while the cell is above the pressure threshold
and falls (twice as fast) while it is off-loaded. Risk = minutes / turn interval, so 1.0 means the
skin over that cell has been loaded for a full turn interval without relief.
"""

from __future__ import annotations

import functools
import glob
import json
import math
import re
import threading
import time
from collections import deque
from pathlib import Path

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


NUM_TEXT = re.compile(r"(?<![A-Za-z0-9.])-?\d+(?:\.\d+)?")
UNIT_RE = re.compile(r"\s*(kilograms?|kgs?|grams?|g|lbs?|pounds?|oz|newtons?|n)\b", re.I)
UNIT_NAMES = {"kilogram": "kg", "kg": "kg", "gram": "g", "g": "g", "lb": "lb", "pound": "lb", "oz": "oz",
              "newton": "N", "n": "N"}


def _unit(word: str) -> str:
    w = word.lower()
    if len(w) > 2 and w.endswith("s"):
        w = w[:-1]
    return UNIT_NAMES.get(w, "")


def reading_from(text: str) -> tuple[float, str] | None:
    """The value on a one-reading line, and its unit: "512", "Reading: 12.3 kg", "Load_cell output val: 1234.56",
    "one reading:\t-0.0\t| average:\t0.00000" (the HX711 library examples). A number that names something
    ("Sensor 1:", "#3") is skipped; a number with a unit after it wins, otherwise the first one."""
    first = None
    for m in NUM_TEXT.finditer(text):
        after = text[m.end():]
        if after.startswith(":") or text[max(0, m.start() - 1):m.start()] == "#":
            continue
        u = UNIT_RE.match(after)
        if u and _unit(u.group(1)):
            return float(m.group()), _unit(u.group(1))
        if first is None:
            first = (float(m.group()), "")
    return first


class AutoParser:
    """Works out what an unknown mat sketch sends, from its serial output.

    binary: 0xAA 0x55 frames (the derma_v2 protocol) of a common size
    text:   a whole frame per line, or one row per line with a blank / text line between frames;
            numbers separated by commas, spaces, tabs or semicolons
    load:   one reading per line (a strain gauge / load cell), labelled or not. After three such lines
            in a row (one alone could be a "Frame 12" header) kind is "load" and feed() returns each
            reading as a 1x1 array of the raw value (not scaled: it can be negative or in the millions);
            unit is "kg", "g", "lb", "oz" or "N" when the sketch prints one.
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
        self.kind: str | None = None          # "load" once the lines turn out to be one reading each
        self.unit = ""
        self.pending: list[tuple[float, str]] = []
        self.grid_seen = False                # a line with several numbers: a grid mat, not a load sensor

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
            # one reading per line: a load sensor ("512", "Reading: 12.3 kg", "one reading: -0.0 | average: 0.0")
            if (n == 1 or (letters and n == 2)) and not self.rows and (self.kind == "load" or not self.grid_seen):
                r = reading_from(text)
                if r is not None:
                    out += self._reading(r, letters)
                    continue
            if n >= 3 or (n == 2 and not letters):      # several numbers on a line: a grid mat
                self.grid_seen, self.pending = True, []
                if self.kind == "load":
                    self.kind = None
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

    def _reading(self, r: tuple[float, str], labelled: bool) -> list[np.ndarray]:
        if not labelled:
            self.mode = "text"
        self.pending.append(r)
        if self.kind != "load":
            if len(self.pending) < 3:                  # a single "Frame 12" line looks the same: wait
                return []
            self.kind, self.mode = "load", "text"
        out = []
        for v, u in self.pending:
            if u:
                self.unit = u
            out.append(np.array([[v]], np.float64))     # raw: HX711 counts need more than float32
        self.pending = []
        self.layout = "one load sensor" + (f", {self.unit}" if self.unit else "")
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


def simulated_load(t: float) -> float:
    """Raw counts like an HX711 load cell amplifier sends: the bed is empty for the first second, then a
    patient lies down, shifts for a few seconds every 75 s and is out of bed for 25 s every 5 minutes."""
    cycle = (t + 222.0) % 300.0

    def ramp(x: float) -> float:
        return min(1.0, max(0.0, x / 2.0))
    out = ramp(cycle - 200.0) * ramp(225.0 - cycle)             # 1 while out of bed
    kg = 68.0 * (1.0 - out)
    if out < 0.5 and cycle % 75.0 < 4.0:                         # shifting position
        kg += 5.0 * math.sin(t * 6.0) + 3.0 * math.sin(t * 2.1)
    kg += float(np.random.default_rng(int(t * 1000) % 2 ** 32).normal(0, 0.04))
    return 84210.0 + kg * 21500.0


class MatCalibrator:
    """Zero, range and smoothing for raw mat frames (0..1). Instant: no calibration period."""

    def __init__(self, max_offset: float = 0.25, gate: float = 0.03, tau_s: float = 0.7,
                 drift_s: float = 30.0, max_gain: float = 4.0, range_halflife_s: float = 600.0):
        self.max_offset, self.gate, self.tau_s = max_offset, gate, tau_s
        self.drift_s, self.max_gain, self.halflife = drift_s, max_gain, range_halflife_s
        self.base: np.ndarray | None = None
        self.out: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.noise: float | None = None
        self.peak = 0.0
        self.last_t: float | None = None
        self.zeroed_at = 0.0
        self.zero_next = False

    def reset(self):
        self.base = self.out = self.prev = None
        self.noise: float | None = None
        self.peak, self.last_t = 0.0, None

    def zero_now(self):
        """Every cell's next reading becomes its zero."""
        self.zero_next = True

    @property
    def gain(self) -> float:
        if self.peak < 0.1:                  # nothing much on the mat: don't magnify noise
            return 1.0
        return float(min(self.max_gain, max(1.0, 0.85 / self.peak)))

    def __call__(self, raw: np.ndarray, now: float | None = None, zero: bool = True) -> np.ndarray:
        now = time.time() if now is None else now
        raw = np.asarray(raw, np.float32)
        if self.base is None or self.base.shape != raw.shape:
            self.reset()
            # most cells of a mat are unloaded: their typical reading is the offset. A cell reading more
            # than that is taken as pressed (a patient already lying down), not as a high zero.
            cap = min(self.max_offset, float(np.median(raw)) + 0.04)
            self.base = np.minimum(raw, cap) if zero else np.zeros_like(raw)
            self.zeroed_at = now
        if self.zero_next:
            self.base, self.zero_next, self.zeroed_at, self.peak = raw.copy(), False, now, 0.0
        dt = 0.0 if self.last_t is None else min(2.0, max(0.0, now - self.last_t))
        self.last_t = now
        # noise of this mat, from frame-to-frame changes (robust: the median ignores a moving patient)
        if self.prev is not None and self.prev.shape == raw.shape and dt:
            sigma = float(np.median(np.abs(raw - self.prev))) / 0.95    # |a-b| of two noisy readings ~ 0.95 sigma
            self.noise = sigma if self.noise is None else 0.95 * self.noise + 0.05 * sigma
        self.prev = raw
        gate = max(self.gate, 3.0 * (self.noise or 0.0))
        if zero:
            self.base = np.where(raw < self.base - gate, raw, self.base)   # clearly lower: new zero at once
            near = np.abs(raw - self.base) < gate                          # unloaded: follow its average
            settle = self.drift_s if now - self.zeroed_at > 10 else 2.0    # settle fast in the first seconds
            self.base[near] += (raw - self.base)[near] * min(1.0, dt / settle)
        v = raw - self.base
        span = np.maximum(1e-3, 1.0 - self.base)
        v = np.clip((v - gate) / np.maximum(1e-3, span - gate), 0, 1)
        # range: the strongest pressure seen lately, decaying slowly, so a weak mat still fills the scale
        top = float(np.percentile(v, 99)) if v.size >= 20 else float(v.max(initial=0))
        decay = 0.5 ** (dt / self.halflife) if dt else 1.0
        self.peak = max(top, self.peak * decay)
        v = np.clip(v * self.gain, 0, 1)
        if self.out is None or self.out.shape != v.shape:
            self.out = v
        else:                                                         # steady: small changes eased, big ones fast
            a = 1.0 - math.exp(-dt / self.tau_s) if dt else 1.0
            a = np.clip(a + 4.0 * np.maximum(0.0, np.abs(v - self.out) - 0.06), 0, 1)   # noise is < 0.06
            self.out = self.out + (v - self.out) * a
        out = self.out.copy()
        out[out < 0.01] = 0.0
        return out

    def state(self) -> dict:
        return {"zeroed_at": self.zeroed_at, "gain": round(self.gain, 2), "noise": round(self.noise or 0.0, 4)}


UNIT_SPAN = {"kg": 10.0, "g": 10000.0, "lb": 22.0, "oz": 350.0, "N": 100.0}   # the least that counts as "full"
SATURATED = (8388607.0, -8388608.0, 8388608.0, -8388607.0)                   # an HX711 that is not wired up
NEAR_ZERO = {"kg": 2.0, "g": 2000.0, "lb": 4.0, "oz": 70.0, "N": 20.0}      # a sketch's own zero, give or take


class LoadSensor:
    """One load sensor (a strain gauge or load cell, usually through an HX711) instead of a sensor grid.

    Zero: the first readings, remembered between runs (memory: a small JSON file), and set again with
    "Zero now" (nobody in the bed). A sketch that prints kg, g or lb has zeroed itself and makes weight a
    bigger number; for raw numbers the first clear change after the zero shows which way weight moves
    them. A reading below the zero for a while moves the zero there (it was set with weight on, or it
    drifted), and with nothing on it the zero follows slow drift.
    One-off wrong readings are dropped (median of 3), the sensor's own noise is measured and ignored,
    and the range follows the heaviest load seen lately, so level 1.0 = that load.
    It tells whether someone is in the bed, and when they last moved (a quick change in the load)."""

    def __init__(self, memory: str | Path | None = None, tau_s: float = 0.3, span_halflife_s: float = 1800.0):
        self.memory = Path(memory) if memory else None
        self.tau_s, self.halflife = tau_s, span_halflife_s
        self.unit = ""
        self.reset()

    def reset(self):
        self.recent: deque = deque(maxlen=3)        # for the median of 3
        self.diffs: deque = deque(maxlen=400)       # |change| between readings: the noise
        self.hist: deque = deque()                  # (time, load) over the last second: movement
        self.first: list[float] = []
        self.zero: float | None = None
        self.sign = 0                               # +1: weight makes the number bigger, -1: smaller, 0: not known
        self.noise = 0.0
        self.res = 0.0                              # smallest step between two readings
        self.span = 0.0
        self.value = 0.0                            # the load, zero removed, in the sensor's own units
        self.level = 0.0                            # 0..1 of span
        self.in_bed = False
        self.in_since: float | None = None
        self.left_at: float | None = None
        self.last_move: float | None = None
        self.moves = 0
        self.last_t: float | None = None
        self.low_since: float | None = None
        self.raw: float | None = None
        self.n = 0
        self.bad = 0
        self.zero_next = False
        self.zeroed_at = 0.0
        self.remembered = False
        self.saved = (0.0, 0.0)                     # (span, time) of the last save
        self.seq = 0

    def zero_now(self):
        """The next reading becomes the zero: press it with nobody in the bed."""
        self.zero_next = True

    def still_min(self, now: float | None = None) -> float:
        """Minutes since the last movement, while someone is in the bed."""
        if not self.in_bed or self.last_move is None:
            return 0.0
        return max(0.0, (time.time() if now is None else now) - self.last_move) / 60.0

    def update(self, raw: float, now: float | None = None, unit: str = "") -> bool:
        now = time.time() if now is None else now
        raw = float(raw)
        if not math.isfinite(raw) or raw in SATURATED:
            self.bad += 1
            return False
        self.bad = 0
        if unit and unit != self.unit:
            if self.n:
                self.reset()
            self.unit = unit
        self.n += 1
        if self.raw is not None:                    # the noise, from the readings as they come
            d = abs(raw - self.raw)
            self.diffs.append(d)
            if d > 0:
                self.res = min(self.res, d) if self.res else d
        self.raw = raw
        self.recent.append(raw)
        r = float(np.median(self.recent))           # one wrong reading among three is dropped
        dt = 0.0 if self.last_t is None else min(2.0, max(0.0, now - self.last_t))
        self.last_t = now
        if len(self.diffs) >= 5:                    # robust: up to 70 % of the changes can be movement
            self.noise = max(float(np.percentile(np.asarray(self.diffs), 30)) / 0.545, 0.5 * self.res)
        if self.zero is None:
            self.first.append(r)
            if len(self.first) < 5:
                self.seq += 1
                return True
            self._start(float(np.median(self.first)), now)
        if self.zero_next:
            self.zero, self.zero_next, self.zeroed_at, self.low_since = r, False, now, None
            self.value = self.span = 0.0
            if not self.unit:
                self.sign = 0
            self._save(now)
        gate = 4.0 * self.noise
        d = r - self.zero
        if not self.sign and len(self.diffs) >= 10 and self.res and abs(d) > 25.0 * self.noise:
            self.sign = 1 if d > 0 else -1          # the first clear change is weight going on
            self._save(now)
        load = self.sign * d
        if self.sign and load < -gate:              # below the zero for a while: the zero moves there
            self.low_since = self.low_since or now
            if now - self.low_since > 1.5:
                self.zero, self.low_since, load = r, None, 0.0
                self._save(now)
        else:
            self.low_since = None
            if abs(load) < gate:                    # nothing on it: the zero follows slow drift
                self.zero += (r - self.zero) * min(1.0, dt / 30.0)
        shown = load if load > gate else 0.0
        a = 1.0 - math.exp(-dt / self.tau_s) if dt else 1.0
        if abs(shown - self.value) > 8.0 * self.noise:
            a = max(a, 0.5)                         # a real change shows at once
        self.value += (shown - self.value) * a
        decay = 0.5 ** (dt / self.halflife) if dt else 1.0
        self.span = max(self.value, self.span * decay, 20.0 * self.noise, UNIT_SPAN.get(self.unit, 0.0), 1e-9)
        self.level = float(min(1.0, max(0.0, self.value / self.span)))
        if self.span > 1.2 * self.saved[0] and now - self.saved[1] > 10:
            self._save(now)
        if not self.in_bed and self.level >= 0.3 and self.value > 8.0 * self.noise:
            self.in_bed, self.in_since, self.last_move = True, now, now
        elif self.in_bed and (self.level < 0.15 or self.value <= 4.0 * self.noise):
            self.in_bed, self.left_at, self.in_since = False, now, None
        self.hist.append((now, load))
        while self.hist and now - self.hist[0][0] > 1.0:
            self.hist.popleft()
        if self.in_bed and len(self.hist) >= 3:
            vals = [v for _, v in self.hist]
            if max(vals) - min(vals) > max(10.0 * self.noise, 0.03 * self.span):
                if self.last_move is None or now - self.last_move > 2.0:
                    self.moves += 1
                self.last_move = now
        self.seq += 1
        return True

    def _start(self, z: float, now: float):
        self.zero, self.zeroed_at = z, now
        if self.unit:
            self.sign = 1
            if abs(z) > NEAR_ZERO.get(self.unit, 0.0):
                self.zero = 0.0                     # the sketch zeroed itself: this is weight, not an offset
        self._recall(z)

    def _recall(self, z: float):
        if self.memory is None:
            return
        try:
            m = json.loads(self.memory.read_text())
            zero, sign, span = float(m["zero"]), int(m["sign"]), float(m["span"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        if m.get("unit", "") != self.unit or not sign or span <= 0:
            return
        if -0.5 * span <= sign * (z - zero) <= 1.6 * span:     # the first readings fit what was learnt
            self.zero, self.sign, self.span, self.remembered = zero, sign, span, True

    def _save(self, now: float):
        self.saved = (self.span, now)
        if self.memory is None or self.zero is None or not self.sign:
            return
        try:
            self.memory.parent.mkdir(parents=True, exist_ok=True)
            self.memory.write_text(json.dumps({"unit": self.unit, "zero": self.zero, "sign": self.sign,
                                               "span": self.span}))
        except OSError:
            pass

    def state(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        v = self.value
        nd = 1 if abs(v) >= 100 else 2 if abs(v) >= 10 else 3
        return {"value": round(v, nd), "unit": self.unit, "level": round(self.level, 3),
                "in_bed": self.in_bed, "since": self.in_since, "left_at": self.left_at,
                "still_min": round(self.still_min(now), 2), "last_move": self.last_move, "moves": self.moves,
                "raw": self.raw, "noise": float(f"{self.noise:.4g}"), "learnt": bool(self.sign),
                "ready": self.zero is not None, "zeroed_at": self.zeroed_at, "remembered": self.remembered,
                "wiring": self.bad >= 10}


def load_warnings(sensor: LoadSensor, limit_min: float, now: float | None = None) -> list[str]:
    """The bed sensor's own alert: someone in the bed who has not moved for a turn interval."""
    still = sensor.still_min(now)
    if still >= limit_min:
        return [f"Bed sensor: no movement for {still:.0f} min. Turn the patient."]
    if still >= 0.75 * limit_min:
        return [f"Bed sensor: no movement for {still:.0f} min, turn due soon."]
    return []


# Where a lying body puts its weight in each position, for the map of a mat that is one load sensor.
# (x, y, spread x, spread y, strength); x: the patient's left 0 -> right 1, y: head 0 -> feet 1.
# They sit on the body drawn on the page's map (BODY in app.js).
# The first one to three are the whole body lightly; then the bony points, which carry the most.
BODY_LOAD = {
    "supine": [
        (0.50, 0.30, 0.20, 0.20, 0.12), (0.36, 0.76, 0.07, 0.22, 0.10), (0.64, 0.76, 0.07, 0.22, 0.10),
        (0.50, 0.05, 0.07, 0.04, 0.45),                                    # back of the head
        (0.36, 0.20, 0.09, 0.06, 0.55), (0.64, 0.20, 0.09, 0.06, 0.55),    # shoulder blades
        (0.50, 0.33, 0.14, 0.05, 0.20),                                    # mid back
        (0.50, 0.47, 0.09, 0.06, 0.95),                                    # sacrum
        (0.39, 0.51, 0.08, 0.06, 0.50), (0.61, 0.51, 0.08, 0.06, 0.50),    # buttocks
        (0.37, 0.65, 0.07, 0.08, 0.30), (0.63, 0.65, 0.07, 0.08, 0.30),    # thighs
        (0.36, 0.79, 0.06, 0.05, 0.32), (0.64, 0.79, 0.06, 0.05, 0.32),    # calves
        (0.36, 0.93, 0.05, 0.04, 0.85), (0.64, 0.93, 0.05, 0.04, 0.85),    # heels
    ],
    "left lateral": [
        (0.36, 0.32, 0.10, 0.20, 0.12), (0.36, 0.76, 0.07, 0.22, 0.10),    # lying on the left side
        (0.46, 0.05, 0.06, 0.04, 0.45),                                    # left ear
        (0.30, 0.19, 0.07, 0.06, 0.80),                                    # left shoulder
        (0.33, 0.33, 0.06, 0.06, 0.30),                                    # ribs
        (0.31, 0.48, 0.06, 0.06, 1.00),                                    # left hip bone
        (0.34, 0.63, 0.06, 0.08, 0.40),                                    # left thigh
        (0.35, 0.72, 0.05, 0.04, 0.70),                                    # left knee
        (0.35, 0.81, 0.05, 0.05, 0.35),                                    # left calf
        (0.35, 0.92, 0.05, 0.04, 0.80),                                    # left ankle
    ],
    "prone": [
        (0.50, 0.30, 0.20, 0.20, 0.12), (0.36, 0.76, 0.07, 0.22, 0.10), (0.64, 0.76, 0.07, 0.22, 0.10),
        (0.50, 0.05, 0.06, 0.04, 0.40),                                    # forehead
        (0.40, 0.24, 0.10, 0.07, 0.55), (0.60, 0.24, 0.10, 0.07, 0.55),    # chest
        (0.36, 0.47, 0.07, 0.05, 0.60), (0.64, 0.47, 0.07, 0.05, 0.60),    # hip bones
        (0.37, 0.63, 0.07, 0.08, 0.35), (0.63, 0.63, 0.07, 0.08, 0.35),    # thighs
        (0.36, 0.72, 0.05, 0.04, 0.85), (0.64, 0.72, 0.05, 0.04, 0.85),    # knees
        (0.36, 0.82, 0.05, 0.06, 0.30), (0.64, 0.82, 0.05, 0.06, 0.30),    # shins
        (0.34, 0.97, 0.05, 0.03, 0.60), (0.66, 0.97, 0.05, 0.03, 0.60),    # toes
    ],
    "sitting": [
        (0.50, 0.40, 0.18, 0.16, 0.12), (0.36, 0.76, 0.07, 0.22, 0.10), (0.64, 0.76, 0.07, 0.22, 0.10),
        (0.50, 0.25, 0.14, 0.07, 0.25),                                    # back against the raised bed
        (0.50, 0.50, 0.10, 0.07, 1.00),                                    # tailbone
        (0.40, 0.53, 0.07, 0.06, 0.85), (0.60, 0.53, 0.07, 0.06, 0.85),    # sitting bones
        (0.37, 0.65, 0.07, 0.09, 0.35), (0.63, 0.65, 0.07, 0.09, 0.35),    # thighs
        (0.36, 0.93, 0.05, 0.04, 0.70), (0.64, 0.93, 0.05, 0.04, 0.70),    # heels
    ],
}
BODY_LOAD["right lateral"] = [(1.0 - x, y, sx, sy, a) for x, y, sx, sy, a in BODY_LOAD["left lateral"]]


@functools.lru_cache(maxsize=32)
def _body_map(posture: str, w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = (xx + 0.5) / w, (yy + 0.5) / h
    g = np.zeros((h, w), np.float32)
    for cx, cy, sx, sy, amp in BODY_LOAD[posture]:
        g += amp * np.exp(-(((u - cx) / sx) ** 2 + ((v - cy) / sy) ** 2))
    return np.clip(g, 0, 1).astype(np.float32)


def estimate_grid(level: float, posture: str, w: int = 18, h: int = 18) -> np.ndarray:
    """An estimate of the pressure map that a body of this load (0..1) makes lying in this position,
    for a mat that is one load sensor. Unknown positions count as lying on the back."""
    return _body_map(posture if posture in BODY_LOAD else "supine", w, h) * float(min(1.0, max(0.0, level)))


class MatReader:
    """Reads frames in a background thread and keeps the newest one.

    status: off | connecting | live | stale | disconnected | simulated
    mode:   grid (a sensor grid: latest() gives its frames) | load (one load sensor: load_now has it)
    simulate: False, True (a grid mat) or "load" (one load sensor)
    memory: where a load sensor's zero is remembered between runs
    """

    def __init__(self, port: str | None = "auto", baud: int = 115200, protocol: str = "binary",
                 size: tuple[int, int] = (18, 18), simulate: bool | str = False, flip: bool = False,
                 fallback: bool = False, memory: str | Path | None = None):
        self.w, self.h = size
        self.port_arg = port
        self.port = None
        self.baud, self.protocol, self.flip = baud, protocol, flip
        self.simulate = simulate
        self.fallback = fallback          # show demo values while no real frames arrive
        self.mode = "grid"
        self.load = LoadSensor(memory)    # real readings of a one-sensor mat
        self.sim_load = LoadSensor()      # demo readings
        self.load_now = self.load         # the one on screen
        self.lock = threading.Lock()
        self.grid: np.ndarray | None = None
        self.ts = 0.0
        self.real_ts = 0.0
        self.seq = 0
        self._status = "off" if (port is None and not simulate) else "connecting"
        self.detail = ""
        self.fmt = ""
        self.lower_only = True                # count pressure from the hips down only
        self.calib = MatCalibrator()          # real frames
        self.sim_calib = MatCalibrator()      # demo frames (smoothing only)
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
        live = status == "live"
        grid = (self.calib if live else self.sim_calib)(grid, time.time(), zero=live)
        with self.lock:
            self.grid, self.ts, self.mode = grid, time.time(), "grid"
            self.h, self.w = grid.shape[:2]
            self.seq += 1
            if status == "live":
                self.real_ts = self.ts
        self._status = status

    def publish_load(self, value: float, unit: str = "", status: str = "live"):
        """One reading of a one-sensor mat (raw, as the sketch printed it)."""
        now = time.time()
        sensor = self.load if status == "live" else self.sim_load
        sensor.update(value, now, unit)
        with self.lock:
            self.load_now, self.mode, self.grid, self.ts = sensor, "load", None, now
            self.seq += 1
            if status == "live":
                self.real_ts = now
        self._status = status

    def zero_now(self):
        """Nobody on the mat: what it reads now becomes zero."""
        self.calib.zero_now()
        self.load.zero_now()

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
            if self.simulate == "load":
                self.publish_load(simulated_load(time.time() - t0), "", "simulated")
                time.sleep(0.05)
                continue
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
                if self.load.n:                   # it was a load sensor: show a demo load sensor
                    self.publish_load(simulated_load(time.time() - t0), "", "simulated")
                else:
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
                        if parser.kind == "load" and grid.size == 1:
                            self.fmt = f"{parser.describe()} at {baud} baud"
                            self.detail = f"{port} · {self.fmt}"
                            self.publish_load(float(grid[0, 0]), parser.unit, "live")
                        else:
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
            ("right shoulder blade", 2, 5, 9, 18), ("mid back", 5, 7, 0, 18), ("sacrum", 7, 10, 6, 12),
            ("left hip", 7, 10, 0, 6), ("right hip", 7, 10, 12, 18), ("left thigh", 10, 13, 0, 9),
            ("right thigh", 10, 13, 9, 18), ("left calf", 13, 15, 0, 9), ("right calf", 13, 15, 9, 18),
            ("left heel", 15, 18, 0, 9),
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
    "calf": "Support the full length of the calves, not one point.",
    "mid back": "Small side tilt and smooth out wrinkled bedding under the back.",
}


def advice_for(region: str) -> str:
    return next((v for k, v in ADVICE.items() if k in region), "Reposition to take weight off this area.")


LOWER_REGIONS = ("sacrum", "left hip", "right hip", "left thigh", "right thigh", "left calf", "right calf",
                 "left heel", "right heel")
LOWER_FROM = 7 / 18          # the waist on the mat: rows above it (head, shoulders, back) are not counted


def lower_start(h: int) -> int:
    return int(round(LOWER_FROM * h))


HIGH = 0.66                  # a spot this strong is shown as "High" (the page uses the same number)


class PadCall:
    """Calls the nurse when the pressure stays High for hold_s seconds without a break.

    One call each time it goes High: after someone stops the alarm it does not start again until the
    pressure has been below High for rearm_s."""

    def __init__(self, hold_s: float = 5.0, rearm_s: float = 3.0):
        self.hold_s, self.rearm_s = hold_s, rearm_s
        self.enabled = True
        self.since: float | None = None         # High since
        self.low_since: float | None = None
        self.called = False

    def update(self, regions: list[dict], now: float) -> str | None:
        """regions: PressureModel.summary(), or [] when there are no real values.
        Returns the body area to call the nurse for, once."""
        top = max(regions, key=lambda r: r["peak"], default=None)
        # a little lower once it has started, so noise at the limit does not restart the 5 seconds
        limit = HIGH if self.since is None else HIGH - 0.04
        if not self.enabled or top is None or top["peak"] < limit:
            self.since = None
            if self.low_since is None:
                self.low_since = now
            if now - self.low_since >= self.rearm_s:
                self.called = False
            return None
        self.low_since = None
        if self.since is None:
            self.since = now
        if self.called or now - self.since < self.hold_s:
            return None
        self.called = True
        return top["name"]


class PressureModel:
    """Minutes under pressure per cell and per region.

    lower_only: count only the lower body (sacrum and hips down to the heels), where most bedsores form.
    The rows above the waist are still shown on the map but never build up load or alerts."""

    def __init__(self, w: int = 18, h: int = 18, threshold: float = 0.35, recovery: float = 2.0,
                 max_gap_s: float = 5.0, lower_only: bool = True):
        self.w, self.h = w, h
        self.lower_only = lower_only
        self.start = lower_start(h) if lower_only else 0
        self.counted = np.zeros((h, w), bool)
        self.counted[self.start:] = True
        self.max_gap_s = max_gap_s      # a longer gap between frames (mat unplugged) is not counted
        self.threshold = threshold
        self.release = threshold * 0.8   # hysteresis: a cell stays "on" until it drops below this
        self.on = np.zeros((h, w), bool)
        self.recovery = recovery
        self.load = np.zeros((h, w), np.float32)      # minutes
        self.regions = [(n, m) for n, m in region_table(w, h) if not lower_only or n in LOWER_REGIONS]
        self.last_t: float | None = None
        self.grid = np.zeros((h, w), np.float32)

    def update(self, grid: np.ndarray, now: float) -> None:
        dt_min = 0.0 if self.last_t is None else min(self.max_gap_s, max(0.0, now - self.last_t)) / 60
        self.last_t = now
        self.grid = grid
        if self.on.shape != grid.shape:
            self.on = np.zeros(grid.shape, bool)
        on = self.on = np.where(self.on, grid >= self.release, grid >= self.threshold)
        if self.counted.shape == grid.shape:
            on = on & self.counted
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

    def warnings(self, limit_min: float, estimated: bool = False) -> list[str]:
        src = "Mat (estimated)" if estimated else "Mat"
        w = []
        for r in self.summary(limit_min):
            if r["risk"] >= 1.0:
                w.append(f"{src}: {r['name']} under pressure for {r['load_min']:.0f} min. {advice_for(r['name'])}")
            elif r["risk"] >= 0.75:
                w.append(f"{src}: {r['name']} under pressure for {r['load_min']:.0f} min, turn due soon.")
        return w[:3]
