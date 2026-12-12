"""Tests for open-wound typing, wound assessment, healing history and bedsore-prevention logic."""

import cv2
import numpy as np
from conftest import body

from derma.wounds.assess import (erythema_index, push_area_score, push_score, push_tissue_score,
                          tissue_composition)
from derma.wounds.history import WEEK_S, WoundHistory
from derma.patient.posture import (LEFT, PRONE, RIGHT, SITTING, SUPINE, BodyGeometry, MovementTracker,
                           RepositionMonitor, nearest_zone, posture_warnings)
from derma.wounds.detect import WoundFinding, parse_finding
from derma.evaluation.evaluate import parse_wound_type

SKIN = (150, 170, 215)       # BGR light skin
RED = (40, 40, 200)          # granulation
YELLOW = (80, 210, 230)      # slough
BLACK = (20, 20, 25)         # eschar


def wound_image():
    img = np.full((400, 400, 3), SKIN, np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), RED, -1)        # 200x200 = 40000 px
    cv2.rectangle(img, (100, 100), (200, 150), YELLOW, -1)     # 5000 px -> 12.5 %
    cv2.rectangle(img, (250, 250), (300, 300), BLACK, -1)      # 2500 px -> ~6 %
    poly = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32)
    return img, poly


def test_tissue_composition():
    img, poly = wound_image()
    c = tissue_composition(img, poly)
    assert abs(c["slough"] - 0.125) < 0.02
    assert abs(c["necrotic"] - 0.0625) < 0.02
    assert c["granulation"] > 0.75
    assert abs(sum(c.values()) - 1) < 1e-6


def test_intact_skin_is_not_slough():
    for skin in [(150, 170, 215), (120, 150, 200), (60, 90, 140), (40, 60, 90)]:
        img = np.full((100, 100, 3), skin, np.uint8)
        c = tissue_composition(img, np.array([[10, 10], [90, 10], [90, 90], [10, 90]], np.float32))
        assert c["slough"] < 0.01 and c["granulation"] < 0.01, skin


def test_erythema_index_detects_red_rim():
    img, poly = wound_image()
    calm = erythema_index(img, poly)
    cv2.rectangle(img, (80, 80), (320, 320), (110, 110, 230), 20)  # inflamed rim
    assert erythema_index(img, poly) > calm + 8


def test_push_score_tables():
    assert push_area_score(0, 0) == 0
    assert push_area_score(0.5, 0.5) == 1      # 0.25 cm2
    assert push_area_score(0.6, 0.5) == 2      # 0.30 cm2
    assert push_area_score(2, 1.5) == 5        # 3.0 cm2
    assert push_area_score(6, 5) == 10         # 30 cm2
    assert push_tissue_score({"necrotic": 0.1}) == 4
    assert push_tissue_score({"slough": 0.2, "necrotic": 0.01}) == 3
    assert push_tissue_score({"granulation": 0.9}) == 2
    assert push_tissue_score({"epithelial": 1.0}) == 1
    p = push_score(3, 2, "moderate", {"granulation": 0.9})
    assert p == {"area": 7, "exudate": 2, "tissue": 2, "total": 11}  # 6 cm2 -> 7


def test_parse_finding_open_wounds_and_bedsores():
    shape = (100, 200)
    sq = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    f = parse_finding({"present": True, "wound_type": "diabetic foot ulcer", "stage": "n/a", "open": True,
                       "exudate": "heavy", "confidence": 0.7, "polygon": sq}, shape, min_area=10)
    assert f.label == "diabetic foot ulcer" and not f.is_pressure_injury and f.exudate == "heavy"
    assert f.poly[2].tolist() == [180, 90]
    b = parse_finding({"present": True, "stage": "Stage I", "polygon": sq}, shape, min_area=10)
    assert b.is_pressure_injury and b.label == "Stage I" and not b.is_open
    assert parse_finding({"present": False, "polygon": []}, shape) is None
    assert parse_finding({"present": True, "polygon": [["a", 1], [2, 3], [4, 5]]}, shape) is None


def test_parse_wound_type_folders():
    assert parse_wound_type("pressure_injury") == "pressure injury"
    assert parse_wound_type("stage_3") == "pressure injury"
    assert parse_wound_type("Surgical") == "surgical wound"
    assert parse_wound_type("DFU") == "diabetic foot ulcer"
    assert parse_wound_type("normal_skin") == "none"
    assert parse_wound_type("misc_ulcer") == "other open wound"
    assert parse_wound_type("random") is None


def test_wound_history_trend(tmp_path, clock):
    h = WoundHistory(tmp_path / "h.json", clock=clock)
    h.add("sacrum", "Stage II", {"area_cm2": 10.0, "push": {"total": 9}})
    assert h.trend("sacrum")["status"] == "insufficient data"
    clock.t += WEEK_S
    h.add("sacrum", "Stage II", {"area_cm2": 8.0, "push": {"total": 8}})
    clock.t += WEEK_S
    h.add("sacrum", "Stage II", {"area_cm2": 6.0, "push": {"total": 6}})
    t = h.trend("sacrum")
    assert t["status"] == "improving" and np.isclose(t["area_change_pct_per_week"], -20.0)
    assert t["push_change"] == -3
    again = WoundHistory(tmp_path / "h.json")       # persisted
    assert len(again.records["sacrum"]) == 3
    h.add("heel L", "venous", {"area_cm2": 2.0}, at=0)
    h.add("heel L", "venous", {"area_cm2": 3.0}, at=WEEK_S)
    assert h.trend("heel L")["status"] == "deteriorating"


def test_never_suggest_turning_onto_a_wound(clock):
    mon = RepositionMonitor(clock=clock)
    mon.posture = SUPINE
    mon.wound_zones = {"greater trochanter L"}
    for _ in range(5):
        assert mon.suggest_next() == RIGHT
    mon.wound_zones = {"greater trochanter L", "greater trochanter R"}
    assert mon.suggest_next() == PRONE          # only safe option left
    mon.posture = LEFT
    assert mon.loaded_wounds == ["greater trochanter L"]
    mon.loads["greater trochanter L"] = 30
    assert np.isclose(mon.risk("greater trochanter L"), 2 * 30 / 120)


def test_wound_zone_names_are_side_specific():
    lm = body(sh_half=0.03)
    # right hip landmark is at image left for a front view
    assert nearest_zone((lm[24, 0], lm[24, 1]), lm) in ("greater trochanter R", "ischial tuberosity R",
                                                        "iliac crest R")


def test_body_geometry_tilt_and_head_of_bed():
    g = BodyGeometry()
    for _ in range(50):
        flat = g.update(body(sh_half=0.12))
    assert flat["tilt_deg"] < 10 and flat["head_of_bed_deg"] < 15
    tilted = g.update(body(sh_half=0.12 * np.cos(np.radians(60))))
    assert 50 < tilted["tilt_deg"] < 70
    raised = body(sh_half=0.12)
    raised[[0, 2, 5, 7, 8, 11, 12, 13, 14], 1] += 0.15   # trunk foreshortened from above
    assert g.update(raised)["head_of_bed_deg"] > 30


def test_tilt_reference_learns_only_from_flat_frames():
    g = BodyGeometry()
    side = body(sh_half=0.12 * np.cos(np.radians(70)))
    for _ in range(200):
        out = g.update(side, posture=RIGHT)   # long time on the side must not become "flat"
    assert out["tilt_deg"] > 55


def test_sacral_wound_named_sacrum_when_side_lying():
    lm = body(sh_half=0.03)
    mid_hip = ((lm[23, 0] + lm[24, 0]) / 2, (lm[23, 1] + lm[24, 1]) / 2)
    assert nearest_zone(mid_hip, lm, posture=RIGHT) == "sacrum"
    assert nearest_zone((lm[24, 0], lm[24, 1]), lm, posture=RIGHT) == "greater trochanter R"


def test_movement_tracker(clock):
    mt = MovementTracker(clock=clock)
    lm = body()
    mt.update(lm)
    clock.t += 40 * 60
    assert mt.update(lm) >= 40
    moved = lm.copy()
    moved[:, 0] += 0.05
    assert mt.update(moved) == 0


def test_posture_warnings(clock):
    mon = RepositionMonitor(turn_interval_min=10, clock=clock)
    mon.posture = SUPINE
    mon.wound_zones = {"sacrum"}
    clock.t += 11 * 60
    w = posture_warnings(SUPINE, {"head_of_bed_deg": 45}, mon, still_min=35)
    text = " ".join(w)
    assert "sacrum" in text and "Head of bed" in text and "overdue" in text and "No movement" in text
    assert any("30 deg tilt" in x for x in posture_warnings(RIGHT, {"tilt_deg": 85}))
    assert posture_warnings(SITTING, {})
    assert posture_warnings(SUPINE, {"tilt_deg": 5}) == []


def test_wound_finding_tracking_keeps_metadata():
    f = WoundFinding(np.zeros((4, 2), np.float32), "burn", "n/a", True, "light", 0.6)
    g = f.moved(np.ones((4, 2), np.float32))
    assert g.wound_type == "burn" and g.poly.sum() == 8
