import numpy as np

from conftest import body
from derma.evaluation import metrics
from derma.projection.overlay import Scene, draw_monitor, draw_projector
from derma.patient.posture import SUPINE, RepositionMonitor, pressure_zones
from derma.projection.calibration import Calibration
from derma.wounds.assess import assess
from derma.wounds.detect import WoundFinding, is_negative_label, wound_metrics
from derma.evaluation.evaluate import parse_posture, parse_stage, parse_wound_type


def test_binary_report_counts():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    s = [0.9, 0.8, 0.3, 0.1, 0.6, 0.2, 0.05, 0.7]
    r = metrics.binary_report(y, s, 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (3, 1, 1, 3)
    assert r["sensitivity"] == 0.75 and r["specificity"] == 0.75


def test_auc_known_values():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert metrics.roc_auc([0, 1], [0.5, 0.5]) == 0.5
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    assert abs(metrics.roc_auc(y, rng.random(2000)) - 0.5) < 0.05


def test_threshold_for_sensitivity():
    y = np.array([1] * 100 + [0] * 100)
    s = np.concatenate([np.linspace(0.3, 1, 100), np.linspace(0, 0.5, 100)])
    t = metrics.threshold_for_sensitivity(y, s, 0.95)
    assert metrics.binary_report(y, s, t)["sensitivity"] >= 0.95


def test_multiclass_and_kappa():
    r = metrics.multiclass_report(["a", "b", "c", "c"], ["a", "b", "c", "b"], ["a", "b", "c"])
    assert r["accuracy"] == 0.75 and r["per_class"]["c"]["recall"] == 0.5
    perfect = metrics.weighted_kappa(np.diag([5, 5, 5]))
    assert np.isclose(perfect, 1.0)


def test_iou_dice_bootstrap():
    a = np.zeros((10, 10)); a[:5] = 1
    b = np.zeros((10, 10)); b[:, :5] = 1
    assert np.isclose(metrics.iou(a, b), 25 / 75) and np.isclose(metrics.dice(a, b), 0.5)
    lo, hi = metrics.bootstrap_ci(np.mean, np.ones(50), n_boot=50)
    assert lo == hi == 1.0


def test_label_parsing():
    assert parse_stage("stage_3") == "Stage III" and parse_stage("Stage IV") == "Stage IV"
    assert parse_stage("unstageable") == "Unstageable" and parse_stage("DTI") == "DTI"
    assert parse_stage("2") == "Stage II" and parse_stage("misc") is None
    assert is_negative_label("not_pressure_sore") and is_negative_label("Normal skin")
    assert not is_negative_label("stage_1")
    assert parse_posture("left_side") == "left lateral" and parse_posture("supine") == SUPINE


def test_wound_metrics_scale():
    sq = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], np.float32)
    m = wound_metrics(sq, px_per_cm=10)
    assert np.isclose(m["area_cm2"], 50) and np.isclose(m["length_cm"], 10) and np.isclose(m["width_cm"], 5)


def test_render_scene_end_to_end(clock):
    lm = body()
    mon = RepositionMonitor(clock=clock)
    mon.posture = SUPINE
    clock.t += 130 * 60
    outline = np.array([[300, 50], [340, 50], [380, 460], [260, 460]], np.int32)
    frame = np.full((480, 640, 3), 90, np.uint8)
    wound = WoundFinding(np.array([[310, 250], [330, 250], [330, 270], [310, 270]], np.float32),
                         "pressure injury", "Stage II", True, "light", 0.8)
    mon.wound_zones.add("sacrum")
    a = assess(frame, wound.poly, 20, wound.exudate)
    trend = {"status": "improving", "area_change_pct_per_week": -12.0}
    s = Scene((480, 640), lm, outline, SUPINE, 0.9, pressure_zones(lm, SUPINE), wound, "sacrum",
              a, trend, {"tilt_deg": 5.0}, 12.0, ["Lying on existing wound at sacrum - off-load now"],
              "Bedsore classifier: pressure sore 0.91", "", flash=True)
    view = draw_monitor(frame, s, mon)
    assert view.shape == frame.shape and not np.array_equal(view, frame)
    calib = Calibration.identity_scaled((640, 480), (1280, 720))
    canvas = draw_projector(s, mon, calib)
    assert canvas.shape == (720, 1280, 3)
    assert canvas[:40].mean() > 20  # reposition banner is lit
    # outline lands where the homography sends it
    x, y = calib.cam_to_proj([[300, 50]])[0]
    assert canvas[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].any()
