import cv2
import numpy as np
import pytest

from derma.patient.body import OutlineExtractor, mask_to_outline
from derma.projection.calibration import Calibration, make_chessboard, solve_homography
from derma.projection.touch import Button, TouchController, fingertip_and_pinch, side_panel

PROJ = (1280, 720)
CAM = (960, 720)


def fake_camera_view(board, H_cam_to_proj, rotate_180=False):
    """Render what the camera would see of the projected board."""
    img = board.image
    cam = cv2.warpPerspective(img, np.linalg.inv(H_cam_to_proj), CAM, borderValue=(30, 30, 30))
    cam = cv2.GaussianBlur(cam, (3, 3), 0)
    return cam


@pytest.mark.parametrize("angle", [0, 12, 180])
def test_calibration_recovers_homography(angle):
    board = make_chessboard(*PROJ)
    # camera sees the projection smaller, rotated and with perspective
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    proj_to_cam = np.array([[0.6 * c, -0.6 * s, 0], [0.6 * s, 0.6 * c, 0], [0.00005, 0.00002, 1.0]])
    centre = np.array([[1, 0, CAM[0] / 2], [0, 1, CAM[1] / 2], [0, 0, 1]]) @ proj_to_cam @ \
        np.array([[1, 0, -PROJ[0] / 2], [0, 1, -PROJ[1] / 2], [0, 0, 1]])
    H_true = np.linalg.inv(centre)
    cam = fake_camera_view(board, H_true)

    found = solve_homography(cam, board)
    assert found is not None
    H, err = found
    assert err < 1.5
    calib = Calibration(H, PROJ, err)
    test_pts = np.array([[480, 360], [300, 250], [650, 500]], np.float32)
    expect = cv2.perspectiveTransform(test_pts.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    assert np.abs(calib.cam_to_proj(test_pts) - expect).max() < 3.0


def test_calibration_save_load(tmp_path):
    c = Calibration(np.eye(3) * 2, PROJ, 0.5)
    c.save(tmp_path / "c.json")
    d = Calibration.load(tmp_path / "c.json")
    assert np.allclose(d.H, c.H) and d.proj_size == PROJ
    assert Calibration.load(tmp_path / "missing.json") is None


def test_four_point_calibration():
    cam = [(100, 80), (860, 90), (850, 640), (110, 650)]
    c = Calibration.from_four_points(cam, PROJ)
    out = c.cam_to_proj(cam)
    assert np.allclose(out, [[0, 0], [PROJ[0] - 1, 0], [PROJ[0] - 1, PROJ[1] - 1], [0, PROJ[1] - 1]], atol=1e-3)


def hand(tip, pinch=False):
    h = np.zeros((21, 2), np.float32)
    h[0] = (tip[0], tip[1] + 100)    # wrist
    h[9] = (tip[0], tip[1] + 50)     # middle MCP -> hand size 50
    h[8] = tip
    h[4] = (tip[0] + (5 if pinch else 40), tip[1])
    return h


def test_fingertip_and_pinch():
    tip, pinch = fingertip_and_pinch(hand((10, 20), pinch=True))
    assert pinch and tuple(tip) == (10, 20)
    assert not fingertip_and_pinch(hand((10, 20)))[1]


def test_dwell_click_fires_once_per_visit():
    b = Button("scan", "Scan", (100, 100, 200, 80))
    tc = TouchController([b], dwell_s=0.8, smoothing=0.0)
    assert tc.update([((150, 120), False)], 0.0) == []
    assert tc.update([((150, 120), False)], 0.5) == []
    assert 0.5 < tc.hover["scan"] < 0.8
    assert tc.update([((150, 120), False)], 0.9) == ["scan"]
    assert tc.update([((150, 120), False)], 3.0) == []          # no repeat while resting
    tc.update([((10, 10), False)], 3.1)                          # leave
    tc.update([((150, 120), False)], 3.2)
    assert tc.update([((150, 120), False)], 4.1) == ["scan"]     # re-enter -> fires again


def test_pinch_click_is_immediate():
    b = Button("turn", "Turn", (0, 0, 100, 100))
    tc = TouchController([b], smoothing=0.0)
    assert tc.update([((50, 50), False)], 0.0) == []
    assert tc.update([((50, 50), True)], 0.1) == ["turn"]
    assert b.toggled


def test_side_panel_fits_and_draws():
    bs = side_panel(*PROJ, [("a", "A"), ("b", "B"), ("c", "C")])
    assert all(b.rect[0] + b.rect[2] <= PROJ[0] and b.rect[1] + b.rect[3] <= PROJ[1] for b in bs)
    canvas = np.zeros((PROJ[1], PROJ[0], 3), np.uint8)
    tc = TouchController(bs)
    tc.update([((bs[0].rect[0] + 5, bs[0].rect[1] + 5), False)], 0.0)
    tc.draw(canvas)
    assert canvas.any()


def test_mask_to_outline_matches_shape():
    mask = np.zeros((480, 640), np.float32)
    cv2.ellipse(mask, (320, 240), (100, 180), 0, 0, 360, 1.0, -1)
    mask[10:14, 10:14] = 1.0  # speck of noise
    poly = mask_to_outline(mask)
    area = cv2.contourArea(poly.astype(np.float32))
    assert abs(area - np.pi * 100 * 180) / (np.pi * 100 * 180) < 0.05
    assert mask_to_outline(np.zeros((100, 100), np.float32)) is None


def test_outline_extractor_smooths_flicker():
    ox = OutlineExtractor(alpha=0.3)
    good = np.zeros((200, 200), np.float32)
    good[50:150, 60:140] = 1
    for _ in range(5):
        ox.update(good)
    blank_poly = ox.update(np.zeros_like(good))  # one dropped frame
    assert blank_poly is not None
