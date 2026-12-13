"""Mat calibration: instant zero, steady values, quick real changes, weak-mat range, nurse alarm."""

import numpy as np

from derma.sensors.mat import MatCalibrator, MatReader, PressureModel
from derma.ui.alarm import Alarm


def _frame(offset=0.12, body=0.0, shape=(18, 18)):
    g = np.full(shape, offset, np.float32)
    g[7:10, 6:12] += body                       # sacrum
    return g


def test_zero_offset_is_removed_on_the_first_frame():
    c = MatCalibrator()
    out = c(_frame(0.12, 0.6), now=0.0)
    assert out[0, 0] == 0.0                     # empty cells read 0 at once: no calibration period
    assert out[8, 8] > 0.5                      # a patient already lying there still shows


def test_zero_now_sets_every_cell_to_zero():
    c = MatCalibrator()
    c(_frame(0.12, 0.3), now=0.0)
    c.zero_now()
    out = c(_frame(0.12, 0.3), now=0.1)
    assert out.max() == 0.0
    out = None
    for i in range(10):
        out = c(_frame(0.12, 0.6), now=0.2 + i * 0.1)
    assert out[8, 8] > 0.4                      # added load shows after zeroing


def test_noise_does_not_flicker():
    rng = np.random.default_rng(1)
    c = MatCalibrator()
    outs = []
    for i in range(100):
        raw = _frame(0.1, 0.5) + rng.normal(0, 0.02, (18, 18)).astype(np.float32)
        outs.append(c(np.clip(raw, 0, 1), now=i * 0.1)[8, 8])
    steady = np.array(outs[30:])
    # raw noise 0.02, x1.7 range scaling = 0.034: the shown value moves about a third of that,
    # far below one step of the colour scale
    assert steady.std() < 0.015
    empty = c(np.clip(_frame(0.1, 0.0) + rng.normal(0, 0.01, (18, 18)).astype(np.float32), 0, 1), now=10.1)
    assert empty[0:3, 0:3].max() == 0.0          # empty cells stay at 0


def test_real_changes_show_quickly():
    c = MatCalibrator()
    c(_frame(0.1, 0.0), now=0.0)
    out = None
    for i in range(1, 4):                        # 0.3 s at 10 frames a second
        out = c(_frame(0.1, 0.7), now=i * 0.1)
    assert out[8, 8] > 0.6


def test_weak_mat_is_scaled_up_but_not_noise():
    c = MatCalibrator()
    for i in range(20):
        out = c(_frame(0.05, 0.22), now=i * 0.1)
    assert c.gain > 2.5 and out[8, 8] > 0.6      # 22 % raw pressure fills the scale
    c2 = MatCalibrator()
    for i in range(20):
        c2(_frame(0.05, 0.0), now=i * 0.1)
    assert c2.gain == 1.0                        # an empty mat is not magnified


def test_simulator_frames_are_smoothed_not_zeroed():
    m = MatReader(None)
    m.publish(_frame(0.2, 0.0), "simulated")
    assert m.grid[0, 0] > 0.15                   # demo values keep their level
    m.publish(_frame(0.2, 0.0), "live")
    assert m.grid[0, 0] == 0.0                   # real mat: its own zero, from its first frame


def test_load_does_not_flicker_on_and_off_at_the_threshold():
    pm = PressureModel(4, 4)
    vals = [0.36, 0.33, 0.36, 0.32, 0.37, 0.31]
    for i, v in enumerate(vals):
        pm.update(np.full((4, 4), v, np.float32), now=i * 1.0)
    assert abs(pm.load[3, 0] - 5 / 60) < 1e-4    # counted the whole time once it went over


def test_alarm_starts_and_stops():
    played = []
    a = Alarm(player=played.append)
    a.start()
    assert a.state()["active"] and a.state()["server_sound"]
    import time
    time.sleep(0.2)
    a.stop()
    assert not a.state()["active"] and a.count == 1
    assert "tone" in played and "speak" in played


def test_only_the_lower_body_counts():
    pm = PressureModel(max_gap_s=600)
    g = np.zeros((18, 18), np.float32)
    g[3, 3] = 0.9                                # left shoulder blade: shown, not counted
    g[16, 3] = 0.9                               # left heel: counted
    for i in range(61):
        pm.update(g, i * 60.0)
    names = [r["name"] for r in pm.summary(120)]
    assert "left shoulder blade" not in names and "back of head" not in names
    assert pm.load[3, 3] == 0 and pm.load[16, 3] > 59
    assert pm.summary(120)[0]["name"] == "left heel"
    whole = PressureModel(lower_only=False)
    assert "back of head" in [n for n, _ in whole.regions]


def test_alarm_stop_cuts_the_sound_off():
    import time
    a = Alarm(player=lambda kind: time.sleep(0.05))
    a.start()
    time.sleep(0.1)
    a.stop()
    time.sleep(0.15)
    assert not a._thread.is_alive()
