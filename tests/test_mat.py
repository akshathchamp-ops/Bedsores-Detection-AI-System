import numpy as np

from derma.engine import Engine, state_dict
from derma.sensors.mat import (MatReader, PressureModel, parse_ascii, parse_binary, region_table,
                               simulated_frame)
from derma.vision import PoseResult


def frame_bytes(values: np.ndarray) -> bytes:
    payload = bytes(values.astype(np.uint8).ravel())
    return b"\xaa\x55" + payload + bytes([sum(payload) & 0xFF])


def test_binary_frame_with_noise_and_split_reads():
    vals = np.arange(324).reshape(18, 18) % 256
    data = bytearray(b"\x01\x02\xaa" + frame_bytes(vals))
    grid, used = parse_binary(data[:100], 18, 18)          # partial: wait for more
    assert grid is None
    grid, used = parse_binary(data, 18, 18)
    assert used == len(data)
    assert grid.shape == (18, 18) and abs(grid[0, 5] - 5 / 255) < 1e-6


def test_binary_frame_bad_checksum_skipped():
    vals = np.full((18, 18), 7)
    bad = bytearray(frame_bytes(vals))
    bad[-1] ^= 0xFF
    grid, _ = parse_binary(bad + frame_bytes(vals * 2), 18, 18)
    assert grid is not None and abs(grid.max() - 14 / 255) < 1e-6


def test_ascii_frame():
    line = ",".join(str(v) for v in [255] * 324) + "\r\n"
    assert parse_ascii(line.encode(), 18, 18).min() == 1.0
    assert parse_ascii("1,2,3", 18, 18) is None


def test_regions_cover_named_areas():
    names = [n for n, _ in region_table()]
    assert {"sacrum", "left heel", "right heel", "back of head"} <= set(names)
    sacrum = dict(region_table())["sacrum"]
    assert sacrum[8, 9] and not sacrum[0, 0]


def test_load_builds_under_pressure_and_recovers():
    pm = PressureModel(max_gap_s=600)
    g = np.zeros((18, 18), np.float32)
    g[8, 9] = 0.9                                            # sacrum loaded
    for i in range(0, 61):
        pm.update(g, i * 60.0)                               # 60 minutes, one frame a minute
    top = pm.summary(120)[0]
    assert top["name"] == "sacrum" and abs(top["load_min"] - 60) < 1e-3 and abs(top["risk"] - 0.5) < 1e-3
    assert pm.warnings(120) == []
    for i in range(61, 122):
        pm.update(g, i * 60.0)
    assert "sacrum under pressure for 121 min" in pm.warnings(120)[0]
    pm.update(np.zeros_like(g), 122 * 60.0)                  # off-loaded: recovers twice as fast
    assert abs(pm.summary(120)[0]["load_min"] - 119) < 1e-3


def test_simulator_shape():
    g = simulated_frame(0.0)
    assert g.shape == (18, 18) and 0 <= g.min() and g.max() <= 1


class _NoPose:
    def __call__(self, frame, ts_ms=None):
        return PoseResult(None, None)


def test_engine_reports_mat(tmp_path):
    t = [0.0]
    mat = MatReader(None)                                    # no thread; frames pushed by hand
    eng = Engine(_NoPose(), log_dir=tmp_path, clock=lambda: t[0], mat=mat)
    eng.pressure.max_gap_s = 600
    g = np.zeros((18, 18), np.float32)
    g[16, 3] = 1.0                                           # left heel
    frame = np.zeros((90, 160, 3), np.uint8)
    for i in range(130):
        t[0] = i * 60.0
        mat.publish(g.copy(), "simulated")
        s = eng.step(frame)
    d = state_dict(s, eng)["mat"]
    assert d["status"] == "simulated" and len(d["grid"]) == 18
    assert d["regions"][0]["name"] == "left heel" and d["regions"][0]["risk"] > 1
    assert any("left heel" in w for w in s.warnings)
    assert any(e["kind"] == "mat" for e in eng.log.recent)
