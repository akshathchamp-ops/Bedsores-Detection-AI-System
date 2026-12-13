"""AutoParser: works out what a pressure mat sketch sends, and the engine follows the mat's size."""

import time

import numpy as np

from derma.engine import Engine, state_dict
from derma.sensors.mat import AutoParser, MatReader
from derma.vision import PoseResult


def binary_frame(grid_u8: np.ndarray) -> bytes:
    payload = grid_u8.astype(np.uint8).tobytes()
    return b"\xaa\x55" + payload + bytes([sum(payload) & 0xFF])


def feed_in_chunks(parser, data: bytes, size: int = 37):
    out = []
    for i in range(0, len(data), size):
        out += parser.feed(data[i:i + size])
    return out


def test_binary_frames_default_size():
    g = (np.arange(18 * 18) % 256).reshape(18, 18)
    p = AutoParser(18, 18)
    out = feed_in_chunks(p, b"junk" + binary_frame(g) * 3)
    assert len(out) == 3
    assert np.allclose(out[0] * 255, g)
    assert p.describe().startswith("binary frames 18")


def test_binary_frames_other_size_is_found():
    g = np.full((16, 16), 128)
    p = AutoParser(18, 18)
    out = feed_in_chunks(p, binary_frame(g) * 4)
    assert len(out) >= 3 and out[0].shape == (16, 16)
    assert p.size == (16, 16)


def test_text_frame_per_line_10bit():
    vals = np.linspace(0, 1023, 18 * 18).round().astype(int)
    line = ",".join(map(str, vals)).encode() + b"\r\n"
    p = AutoParser(18, 18)
    out = feed_in_chunks(p, line * 3)
    assert len(out) == 3 and out[0].shape == (18, 18)
    assert abs(out[-1].max() - 1.0) < 1e-6           # 0..1023 scaled to 0..1
    assert "one frame per line" in p.describe()


def test_text_rows_with_blank_line_between_frames():
    rows = "\n".join(" ".join(str((r * 8 + c) * 3) for c in range(8)) for r in range(8))
    data = ("Mat ready\n" + (rows + "\n\n") * 3).encode()
    p = AutoParser(18, 18)
    out = feed_in_chunks(p, data)
    assert len(out) >= 2 and out[0].shape == (8, 8)
    assert "one row per line" in p.describe()


def test_text_rows_with_frame_headers():
    rows = "\n".join("\t".join(str(c + r) for c in range(12)) for r in range(10))
    data = "".join(f"Frame {i}\n{rows}\n" for i in range(4)).encode()
    out = feed_in_chunks(AutoParser(18, 18), data)
    assert len(out) >= 3 and out[0].shape == (10, 12)


def test_single_sensor_per_line():
    out = feed_in_chunks(AutoParser(18, 18), b"512\n600\n10\n")
    assert len(out) == 3 and out[0].shape == (1, 1)


def test_sample_kept_for_the_error_message():
    p = AutoParser(18, 18)
    p.feed(b"Hello from the mat sketch\n")
    assert p.sample.startswith("Hello")


class _Pose:
    def __call__(self, frame, ts):
        return PoseResult(None, None)


def test_engine_follows_the_mat_size_and_reports_the_format(tmp_path):
    mat = MatReader(None)
    eng = Engine(_Pose(), log_dir=tmp_path, mat=mat)
    mat.fmt = "binary frames 16×16 at 115200 baud"
    mat.publish(np.full((16, 16), 0.6, np.float32), "live")
    frame = np.zeros((120, 160, 3), np.uint8)
    st = eng.step(frame)
    d = state_dict(st, eng)
    assert (eng.pressure.w, eng.pressure.h) == (16, 16)
    assert d["mat"]["status"] == "live" and d["mat"]["w"] == 16
    assert d["mat"]["format"].startswith("binary frames 16")
    assert len(d["mat"]["grid"]) == 16


def test_fallback_shows_demo_values_until_real_frames_arrive():
    mat = MatReader("/dev/does-not-exist", fallback=True)
    try:
        t0 = time.time()
        while mat.status != "simulated" and time.time() - t0 < 3:
            time.sleep(0.05)
        assert mat.status == "simulated" and mat.demo
        mat.publish(np.zeros((18, 18), np.float32), "live")
        assert mat.status == "live"
    finally:
        mat.running = False

