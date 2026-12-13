"""Screen guard: find the page's corner markers in a camera view, black out the screen,
keep people in front of it, map fingertips onto the page, and tell real people from the copy."""

import time

import cv2
import numpy as np

from derma.screen import QUIET, ScreenGuard, marker_bits, marker_png
from derma.ui.pointer import GuardSnapshot, is_pointing, pick_pointer

PAGE_W, PAGE_H = 1280, 720
CAM_W, CAM_H = 1280, 720
# where the page's corners land in the camera image (a TV seen at an angle)
SCREEN = np.float32([[420, 140], [1010, 175], [990, 520], [400, 490]])


def page_image(mk: int = 96):
    """A light page with the four markers in its corners, like the web UI in guarded mode."""
    img = np.full((PAGE_H, PAGE_W, 3), 245, np.uint8)
    n = 6 + 2 * QUIET
    m = mk // n
    size = n * m
    pos = {0: (0, 0), 1: (PAGE_W - size, 0), 2: (PAGE_W - size, PAGE_H - size), 3: (0, PAGE_H - size)}
    layout = []
    for i, (x, y) in pos.items():
        tile = np.full((size, size), 255, np.uint8)
        for r, row in enumerate(marker_bits(i)):
            for c, b in enumerate(row):
                if b:
                    tile[(r + QUIET) * m:(r + QUIET + 1) * m, (c + QUIET) * m:(c + QUIET + 1) * m] = 0
        img[y:y + size, x:x + size] = tile[..., None]
        layout.append([i, x, y, size])
    cv2.putText(img, "DERMA", (500, 380), cv2.FONT_HERSHEY_SIMPLEX, 3, (40, 40, 40), 6)
    return img, layout


def camera_view(page, screen=SCREEN):
    """The page as the camera sees it: warped onto the TV in a darker room."""
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]]), screen)
    frame = np.full((CAM_H, CAM_W, 3), 60, np.uint8)
    warped = cv2.warpPerspective(page, H, (CAM_W, CAM_H))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), H, (CAM_W, CAM_H))
    frame[mask > 0] = warped[mask > 0]
    return frame


def found_guard(mk: int = 96, screen=SCREEN):
    page, layout = page_image(mk)
    g = ScreenGuard()
    g.set_layout(PAGE_W, PAGE_H, layout)
    assert g.detect(camera_view(page, screen), now=time.time())
    return g


def test_markers_are_valid_aruco():
    bits = marker_bits(2)
    assert len(bits) == 6 and all(len(r) == 6 for r in bits)
    assert all(bits[0]) and all(bits[5])                    # black border
    png = cv2.imdecode(np.frombuffer(marker_png(0), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert png.shape[0] == png.shape[1] and png[0, 0] == 255   # white quiet zone


def test_finds_the_screen_and_maps_page_points():
    g = found_guard()
    assert g.active()
    assert sorted(g.ids_seen) == [0, 1, 2, 3]
    for (px, py), cam in zip([(0, 0), (1, 0), (1, 1), (0, 1)], SCREEN):
        x, y = g.to_page(cam)
        assert abs(x - px) < 0.01 and abs(y - py) < 0.01
    assert g.module_px > 3
    st = g.state()
    assert st["active"] and len(st["quad"]) == 4
    assert not g.active(now=g.seen_at + g.hold_s + 1)       # forgets the screen when the markers are gone


def test_small_markers_far_away():
    small = np.float32([[560, 260], [800, 270], [795, 410], [555, 400]])   # TV across the room
    g = found_guard(mk=120, screen=small)
    assert g.active()


def test_two_markers_are_enough():
    page, layout = page_image()
    frame = camera_view(page)
    frame[:, :700] = 60                                     # someone blocks the left half of the screen
    g = ScreenGuard()
    g.set_layout(PAGE_W, PAGE_H, layout)
    assert g.detect(frame, now=5.0)
    x, y = g.to_page(SCREEN[3])
    assert abs(x) < 0.03 and abs(y - 1) < 0.03


def test_no_layout_no_detection():
    page, _ = page_image()
    g = ScreenGuard()
    assert not g.detect(camera_view(page))
    g.set_layout(PAGE_W, PAGE_H, [["x", 1, 2, 3], [9, 0, 0, 10]])   # junk and unknown ids are ignored
    assert g.layout == {}


def test_blacks_out_the_screen_but_keeps_people():
    g = found_guard()
    frame = np.full((CAM_H, CAM_W, 3), 200, np.uint8)
    person = np.zeros((CAM_H, CAM_W), np.float32)
    person[250:700, 650:760] = 1.0                          # someone standing in front of the TV
    out = g.apply(frame, g.keep_mask(frame.shape, person))
    assert out[330, 500].max() == 0                         # screen: black
    assert out[400, 700].min() == 200                       # person in front of it: kept
    assert out[50, 50].min() == 200                         # rest of the room: untouched


def test_keep_mask_from_polygons():
    g = found_guard()
    keep = g.keep_mask((CAM_H, CAM_W), None, [np.float32([[0.5, 0.3], [0.6, 0.3], [0.6, 0.9], [0.5, 0.9]])])
    assert keep[400, 700] == 255 and keep[330, 450] == 0


def test_keep_mask_keeps_hands_from_the_pose():
    g = found_guard()
    keep = g.keep_mask((CAM_H, CAM_W), None, (), [(0.55, 0.4)])
    assert keep[288, 704] == 255 and keep[288, 900] == 0


def _pose(box, n=12):
    x1, y1, x2, y2 = box
    xs, ys = np.linspace(x1, x2, n), np.linspace(y1, y2, n)
    lm = np.zeros((33, 4), np.float32)
    lm[:, 0] = np.resize(xs, 33)
    lm[:, 1] = np.resize(ys, 33)
    lm[:, 3] = 0.9
    return lm


def test_pose_filter_skips_the_copy_on_the_tv():
    g = found_guard()
    copy = _pose((0.40, 0.30, 0.70, 0.62))                  # inside the screen, and bigger
    real = _pose((0.05, 0.20, 0.20, 0.95))                  # beside the TV
    assert g.pose_filter([(copy, None), (real, None)], (CAM_H, CAM_W)) == 1
    assert g.pose_filter([(copy, None)], (CAM_H, CAM_W)) is None


def test_person_who_walks_in_front_of_the_screen_stays_real():
    g = found_guard()
    beside = np.array((0.25, 0.25, 0.42, 0.66))             # half on, half off the screen
    inside = np.array((0.36, 0.27, 0.52, 0.66))             # fully inside its outline
    for t in np.linspace(0, 1, 8):                          # walks across, frame by frame
        assert g.pose_filter([(_pose(beside + t * (inside - beside)), None)], (CAM_H, CAM_W)) == 0
    assert g.is_reflection(_pose(inside)[:, :2] * (CAM_W, CAM_H)) is False
    g.track_box = None                                      # no history: a lone figure on the TV is the copy
    assert g.pose_filter([(_pose(inside), None)], (CAM_H, CAM_W)) is None


def test_reflection_needs_an_active_guard():
    g = ScreenGuard()
    assert not g.reflection_norm([[0.5, 0.5], [0.55, 0.6]])


def _hand(tip, pointing=True, pinch=False):
    """21 landmarks in pixels: wrist at the bottom, index straight up, others curled (or straight)."""
    x, y = tip
    h = np.zeros((21, 2), np.float32)
    h[0] = (x + 30, y + 160)                                # wrist
    for f, dx in zip(range(4), (0, 20, 40, 60)):            # index, middle, ring, pinky
        mcp, pip, tipi = 5 + 4 * f, 6 + 4 * f, 8 + 4 * f
        h[mcp] = (x + dx, y + 90)
        h[pip] = (x + dx, y + 55)
        straight = f == 0 or not pointing
        h[tipi] = (x + dx, y) if straight else (x + dx, y + 100)
        h[7 + 4 * f] = (h[pip] + h[tipi]) / 2
    h[4] = h[8] + (5, 5) if pinch else (x - 70, y + 100)    # thumb tip
    h[1:4] = h[0] + (-40, -40)
    return h


def test_pointing_gesture():
    assert is_pointing(_hand((300, 300)))
    assert not is_pointing(_hand((300, 300), pointing=False))


def test_touching_the_screen_maps_to_the_page():
    g = found_guard()
    cam_pt = cv2.perspectiveTransform(np.float32([[[0.75 * PAGE_W, 0.2 * PAGE_H]]]),
                                      cv2.getPerspectiveTransform(
                                          np.float32([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]]), SCREEN))[0, 0]
    snap = GuardSnapshot(g)
    p = pick_pointer([_hand(cam_pt)], (CAM_H, CAM_W), snap)
    assert p["mode"] == "touch" and p["pointing"]
    assert abs(p["x"] - 0.75) < 0.01 and abs(p["y"] - 0.2) < 0.01
    # a hand that is not over the screen is ignored while the screen is in view
    assert pick_pointer([_hand((100, 300))], (CAM_H, CAM_W), snap) is None


def test_air_pointer_without_the_screen():
    p = pick_pointer([_hand((640, 200), pointing=False)], (CAM_H, CAM_W), GuardSnapshot(None))
    assert p["mode"] == "air" and not p["pointing"]
    assert abs(p["x"] - 0.5) < 1e-3
