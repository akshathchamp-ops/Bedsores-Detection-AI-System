"""A mat that is one load sensor (one big strain gauge): reading it, and what Derma makes of it."""

import json

import numpy as np

from derma.engine import Engine, state_dict
from derma.sensors.mat import (AutoParser, LoadSensor, MatReader, estimate_grid, load_warnings, reading_from,
                               region_table, simulated_load)
from derma.vision import PoseResult


def test_reading_from_common_sketch_lines():
    assert reading_from("512") == (512.0, "")
    assert reading_from("Reading: 12.3 kg") == (12.3, "kg")
    assert reading_from("Weight: 3.5lbs") == (3.5, "lb")
    assert reading_from("Load_cell output val: 1234.56") == (1234.56, "")
    assert reading_from("Sensor 1: 512") == (512.0, "")                 # "1:" names the sensor
    assert reading_from("HX711 reading: -84211") == (-84211.0, "")      # the 711 is part of a word
    assert reading_from("Raw: 834521  Weight: 12.3 kg") == (12.3, "kg")  # the one with a unit wins


def _feed(parser, text):
    return parser.feed(text.encode())


def test_raw_hx711_counts_are_kept_as_they_are():
    p = AutoParser(18, 18)
    out = _feed(p, "-84211\n-84190\n-84230\n-84205\n")
    assert p.kind == "load" and len(out) == 4
    assert out[0].shape == (1, 1) and out[0].dtype == np.float64
    assert [float(o[0, 0]) for o in out] == [-84211, -84190, -84230, -84205]
    assert p.describe() == "text, one load sensor"


def test_hx711_library_example_output():
    text = "HX711 Demo\nInitializing the scale\nReadings:\n" + "one reading:\t0.1\t| average:\t0.04000\n" * 4
    p = AutoParser(18, 18)
    out = _feed(p, text)
    assert p.kind == "load" and [float(o[0, 0]) for o in out] == [0.1] * 4


def test_weight_in_kg_keeps_its_unit():
    p = AutoParser(18, 18)
    out = _feed(p, "Reading: 12.3 kg\nReading: 12.4 kg\nReading: 12.2 kg\n")
    assert [float(o[0, 0]) for o in out] == [12.3, 12.4, 12.2]
    assert p.unit == "kg" and p.describe() == "text, one load sensor, kg"


def test_grid_mat_with_frame_headers_is_not_taken_for_a_load_sensor():
    rows = "\n".join(" ".join(str(c + r) for c in range(8)) for r in range(8))
    p = AutoParser(18, 18)
    out = _feed(p, "".join(f"Frame {i}\n{rows}\n" for i in range(4)))
    assert p.kind is None and out and all(o.shape == (8, 8) for o in out)


def run(sensor, t0, t1, hz=20.0, signal=simulated_load):
    t = t0
    while t < t1:
        sensor.update(signal(t), t)
        t += 1.0 / hz
    return sensor


def test_learns_its_zero_and_direction_and_sees_someone_lie_down():
    s = run(LoadSensor(), 0.0, 4.0)
    st = s.state(4.0)
    assert st["ready"] and st["learnt"] and s.sign == 1
    assert st["in_bed"] and st["level"] > 0.9
    assert 1.0 <= st["since"] <= 3.0


def test_works_whichever_way_the_gauge_is_wired():
    s = run(LoadSensor(), 0.0, 4.0, signal=lambda t: 2e6 - simulated_load(t))
    assert s.sign == -1 and s.in_bed and s.level > 0.9


def test_movement_still_time_and_leaving_the_bed():
    s = run(LoadSensor(), 0.0, 70.0)
    assert 0.9 < s.still_min(70.0) < 1.2                  # still since the shift that ended at about 7 s
    moves = s.moves
    run(s, 70.0, 90.0)                                    # shifts at about 78 s
    assert s.moves == moves + 1 and s.still_min(90.0) < 0.3
    run(s, 90.0, 290.0)                                   # gets up at about 278 s
    assert not s.in_bed and 277 < s.left_at < 285 and s.still_min(290.0) == 0.0


def test_one_wrong_reading_is_ignored():
    s = run(LoadSensor(), 0.0, 20.0)
    before = s.value
    s.update(9e6, 20.0)                                   # a glitch on the wire
    s.update(simulated_load(20.05), 20.05)
    assert abs(s.value - before) < 0.02 * before


def test_saturated_readings_mean_the_wiring_is_off():
    s = LoadSensor()
    for i in range(12):
        s.update(8388607, i * 0.05)
    assert s.state()["wiring"] and not s.state()["ready"]


def test_zero_now_with_the_bed_empty_relearns():
    s = run(LoadSensor(), 0.0, 290.0)                     # out of bed from about 278 s
    s.zero_now()
    run(s, 290.0, 300.0)
    assert s.value == 0.0 and not s.in_bed
    run(s, 300.0, 310.0)                                  # back in bed at about 303 s
    assert s.sign == 1 and s.in_bed


def test_a_zero_below_moves_down_to_it():
    s = LoadSensor()
    for i in range(40):                                   # a kg sketch, empty bed, reads 0.0
        s.update(0.01 * (i % 3), i * 0.05, "kg")
    for i in range(40, 100):                              # then it settles at -0.8 kg (drift)
        s.update(-0.8 + 0.01 * (i % 3), i * 0.05, "kg")
    assert abs(s.zero - (-0.8)) < 0.05 and s.value == 0.0


def test_remembers_its_zero_when_started_with_someone_in_bed(tmp_path):
    mem = tmp_path / "load_sensor.json"
    run(LoadSensor(mem), 0.0, 30.0)
    saved = json.loads(mem.read_text())
    assert saved["sign"] == 1 and saved["span"] > 1e6
    s = run(LoadSensor(mem), 30.0, 31.0)                  # restarted with the patient lying there
    assert s.remembered and s.in_bed and s.level > 0.9


def test_bed_sensor_warns_when_nobody_moves():
    s = run(LoadSensor(), 0.0, 70.0)
    assert load_warnings(s, 60.0, 70.0) == []
    s.last_move = 70.0 - 50 * 60
    assert "turn due soon" in load_warnings(s, 60.0, 70.0)[0]
    s.last_move = 70.0 - 61 * 60
    assert "Turn the patient" in load_warnings(s, 60.0, 70.0)[0]


def _regions(grid):
    """The highest estimated pressure in each body region."""
    return {name: float(grid[m].max()) for name, m in region_table(grid.shape[1], grid.shape[0])}


def test_estimated_map_follows_the_position():
    back = _regions(estimate_grid(1.0, "supine"))
    assert back["sacrum"] == max(back.values())
    assert back["left heel"] > back["left thigh"]
    side = _regions(estimate_grid(1.0, "left lateral"))
    assert side["left hip"] > 5 * side["right hip"]
    other = _regions(estimate_grid(1.0, "right lateral"))
    assert other["right hip"] > 5 * other["left hip"]
    assert np.allclose(estimate_grid(0.5, "supine"), 0.5 * estimate_grid(1.0, "supine"))
    assert np.allclose(estimate_grid(1.0, "unknown"), estimate_grid(1.0, "supine"))


class _NoPose:
    def __call__(self, frame, ts):
        return PoseResult(None, None)


def test_engine_shows_a_one_sensor_mat_as_estimated(tmp_path):
    mat = MatReader(None)
    eng = Engine(_NoPose(), log_dir=tmp_path, mat=mat)
    for i in range(80):                                   # 4 s of readings (the sensor uses the clock)
        mat.load.update(simulated_load(i * 0.05), 1000.0 + i * 0.05)
    mat.publish_load(simulated_load(4.0), "", "live")
    d = state_dict(eng.step(np.zeros((120, 160, 3), np.uint8)), eng)["mat"]
    assert d["mode"] == "load" and d["estimated"] and d["estimated_from"] == "supine"
    assert d["sensor"]["in_bed"] and d["sensor"]["learnt"]
    assert d["grid"] is not None and max(max(r) for r in d["grid"]) > 0.5


def test_map_glides_to_the_new_position(tmp_path):
    mat = MatReader(None)
    eng = Engine(_NoPose(), log_dir=tmp_path, mat=mat)
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(80):
        mat.load.update(simulated_load(i * 0.05), 1000.0 + i * 0.05)

    def hips(posture):
        eng._load_posture = posture
        mat.publish_load(simulated_load(4.0), "", "live")
        eng.step(frame)
        return _regions(eng.pressure.grid)["left hip"]
    start = hips("supine")
    first = hips("left lateral")
    end = float(_regions(estimate_grid(1.0, "left lateral"))["left hip"])
    assert start <= first < 0.5 * end                     # no jump
    eng._load_shape_at -= 5.0                             # a few seconds later: all the way there
    assert hips("left lateral") > 0.9 * end * mat.load.level


def test_side_lying_presses_on_the_hip_not_the_arm():
    # on the page's map the hips reach from about 0.27 to 0.73 of the mat's width; the arms are outside that
    for posture, inside in (("left lateral", (0.27, 0.40)), ("right lateral", (0.60, 0.73))):
        g = estimate_grid(1.0, posture, 90, 90)
        rows = g[int(0.42 * 90):int(0.55 * 90)]
        x = (np.unravel_index(rows.argmax(), rows.shape)[1] + 0.5) / 90
        assert inside[0] < x < inside[1]
