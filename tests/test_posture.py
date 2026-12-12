import numpy as np
from conftest import body

from derma.patient.posture import (LEFT, PRONE, RIGHT, SITTING, SUPINE, UNKNOWN, PostureSmoother,
                           RepositionMonitor, classify_posture, nearest_zone, pressure_zones)


def test_supine_front_view_face_visible():
    assert classify_posture(body("front")).label == SUPINE


def test_prone_back_view_face_hidden():
    assert classify_posture(body("back", face_vis=0.05)).label == PRONE


def test_chirality_alone_decides_when_face_ambiguous():
    assert classify_posture(body("front", face_vis=0.45)).label == SUPINE
    assert classify_posture(body("back", face_vis=0.45)).label == PRONE


def test_lateral_side_from_depth():
    # Left shoulder/hip nearer the camera -> left side up -> lying on the RIGHT side
    assert classify_posture(body(sh_half=0.03, z_left=-0.2, z_right=0.1)).label == RIGHT
    assert classify_posture(body(sh_half=0.03, z_left=0.1, z_right=-0.2)).label == LEFT


def test_sitting_from_hip_angle():
    r = classify_posture(body(sit=True))
    assert r.label == SITTING and r.features["hip_angle"] < 100


def test_unknown_without_torso():
    lm = body()
    lm[[11, 12, 23, 24], 3] = 0.1
    assert classify_posture(lm).label == UNKNOWN
    assert classify_posture(None).label == UNKNOWN


def test_aspect_ratio_is_respected():
    # A wide (16:9) frame stretches normalized x; with the aspect applied, a person who
    # is narrow in normalized units is still classified as lying flat.
    lm = body(sh_half=0.05)
    assert classify_posture(lm, aspect=16 / 9).label == SUPINE
    assert classify_posture(lm, aspect=1.0).label in (LEFT, RIGHT)


def test_smoother_ignores_flicker():
    sm = PostureSmoother(window=10, min_share=0.6)
    for _ in range(10):
        sm.update(SUPINE)
    for _ in range(3):
        assert sm.update(PRONE) == SUPINE
    for _ in range(10):
        sm.update(PRONE)
    assert sm.current == PRONE


def test_pressure_zones_per_posture():
    names = [n for n, _ in pressure_zones(body(), SUPINE)]
    assert "sacrum" in names and "heel L" in names and "occiput" in names
    sacrum = dict(pressure_zones(body(), SUPINE))["sacrum"]
    assert abs(sacrum[0] - 0.5) < 1e-6 and abs(sacrum[1] - 0.55) < 1e-6
    lat = [n for n, _ in pressure_zones(body(sh_half=0.03), RIGHT)]
    assert "greater trochanter R" in lat
    assert pressure_zones(body(), UNKNOWN) == []


def test_nearest_zone_names_wound_location():
    assert nearest_zone((0.5, 0.56), body()) == "sacrum"
    assert nearest_zone((0.0, 0.0), body()) is None


def test_reposition_monitor_alert_and_turns(clock):
    mon = RepositionMonitor(turn_interval_min=120, confirm_s=60, clock=clock)
    mon.update(SUPINE)
    clock.t += 61
    mon.update(SUPINE)
    assert mon.posture == SUPINE
    clock.t += 119 * 60
    mon.update(SUPINE)
    assert mon.turn_due
    assert mon.risk("sacrum") > 0.95
    assert mon.suggest_next() in (LEFT, RIGHT)

    # A brief change is not a turn; a held one is
    mon.update(LEFT)
    clock.t += 30
    mon.update(SUPINE)
    assert mon.posture == SUPINE
    mon.update(LEFT)
    clock.t += 61
    mon.update(LEFT)
    assert mon.posture == LEFT and not mon.turn_due
    assert mon.events[-1]["to"] == LEFT

    # Sacrum recovers while off-loaded
    before = mon.loads["sacrum"]
    clock.t += 30 * 60
    mon.update(LEFT)
    assert mon.loads["sacrum"] < before


def test_manual_turn_resets_timer(clock):
    mon = RepositionMonitor(turn_interval_min=10, clock=clock)
    mon.posture = SUPINE
    clock.t += 11 * 60
    assert mon.turn_due
    mon.log_manual_turn(LEFT)
    assert not mon.turn_due and mon.events[-1]["source"] == "manual"
    assert np.isclose(mon.minutes_in_posture, 0)
