import numpy as np
from conftest import body

from derma.patient.guidance import STEPS, check_position, guide_for, trunk_twist
from derma.patient.posture import LEFT, POSTURES, RIGHT, SITTING, SUPINE, UNKNOWN, RepositionMonitor
from derma.projection.calibration import Calibration
from derma.projection.overlay import Scene, draw_projector


def texts(checks):
    return [(c.ok, c.text) for c in checks]


def test_every_posture_has_steps():
    for p in POSTURES:
        assert len(guide_for(p)) >= 3
    assert guide_for(UNKNOWN) == []
    assert any("30 deg" in s for s in STEPS[LEFT]) and any("heels" in s.lower() for s in STEPS[SUPINE])


def test_tilt_grading():
    good = check_position(RIGHT, {"tilt_deg": 30})
    assert good[0].ok and "good" in good[0].text
    assert not check_position(RIGHT, {"tilt_deg": 75})[0].ok
    assert "too far" in check_position(LEFT, {"tilt_deg": 75})[0].text
    assert "a bit far" in check_position(LEFT, {"tilt_deg": 50})[0].text
    assert "wedge" in check_position(LEFT, {"tilt_deg": 12})[0].text
    assert check_position(SUPINE, {"tilt_deg": 75}) == []  # tilt only graded when side-lying


def test_head_of_bed_and_twist():
    c = check_position(SITTING, {"head_of_bed_deg": 45}, twist=5)
    assert (False, "Head of bed ~45 deg: lower to 30 or less") in texts(c)
    assert any(ok and "twist" in t for ok, t in texts(c))
    assert check_position(SUPINE, {"head_of_bed_deg": 20})[0].ok
    assert not check_position(SUPINE, {}, twist=35)[0].ok


def test_trunk_twist_measure():
    lm = body()
    assert trunk_twist(lm) < 1
    twisted = lm.copy()
    twisted[11, 1] -= 0.08   # left shoulder up, right shoulder down
    twisted[12, 1] += 0.08
    assert trunk_twist(twisted) > 20
    hidden = lm.copy()
    hidden[23, 3] = 0
    assert trunk_twist(hidden) is None


def test_projected_guide_shows_target_posture(clock):
    mon = RepositionMonitor(turn_interval_min=10, clock=clock)
    mon.posture = SUPINE
    calib = Calibration.identity_scaled((640, 480), (1280, 720))
    s = Scene((480, 640), posture=SUPINE, show_zones=False, show_outline=False)
    lit = draw_projector(s, mon, calib)
    assert lit[100:400, 10:380].any()                 # guide panel drawn on the left
    s.show_guide = False
    assert not draw_projector(s, mon, calib)[100:400, 10:380].any()
    clock.t += 11 * 60                                  # turn due -> guide shows the next posture
    s.show_guide = True
    assert mon.turn_due and draw_projector(s, mon, calib)[100:400, 10:380].any()


def test_engine_logs_each_alert_once(tmp_path, clock):
    from derma.engine import Engine
    from derma.vision import PoseResult

    class Pose:
        def __call__(self, frame, ts=None):
            return PoseResult(body(sh_half=0.02), None)

    eng = Engine(Pose(), log_dir=tmp_path, clock=clock)
    eng.movement.last_move = clock.t - 40 * 60          # "No movement" alert active
    frame = np.zeros((90, 160, 3), np.uint8)
    for _ in range(30):
        clock.t += 1
        eng.step(frame)
    alerts = [e for e in eng.log.recent if e["kind"] == "alert"]
    assert len(alerts) == 2, alerts          # tilt + no movement, each once despite tilt wobble
    clock.t += 601
    eng.step(frame)
    assert len([e for e in eng.log.recent if e["kind"] == "alert"]) == 4   # 10-minute reminders
