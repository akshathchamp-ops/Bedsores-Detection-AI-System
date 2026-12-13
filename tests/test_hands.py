"""Hand control: far-away hands (close-ups around the wrists), the cursor box in front of the body."""

import time

import numpy as np

from derma.ui.pointer import (CROP_PX, FarHands, HandPointer, _palm, _square, body_box, hand_crops,
                              is_pointing, pick_pointer)

FW, FH = 1280, 720


def _hand(tip, s=1.0, pointing=True):
    """21 landmarks in pixels: wrist at the bottom, index straight up, others curled. s scales it."""
    x, y = tip
    h = np.zeros((21, 2), np.float32)
    h[0] = (x + 30 * s, y + 160 * s)
    for f, dx in zip(range(4), (0, 20, 40, 60)):
        pip, tipi = 6 + 4 * f, 8 + 4 * f
        h[5 + 4 * f] = (x + dx * s, y + 90 * s)
        h[pip] = (x + dx * s, y + 55 * s)
        straight = f == 0 or not pointing
        h[tipi] = (x + dx * s, y) if straight else (x + dx * s, y + 100 * s)
        h[7 + 4 * f] = (h[pip] + h[tipi]) / 2
    h[4] = (x - 70 * s, y + 100 * s)
    h[1:4] = h[0] + (-40 * s, -40 * s)
    return h


def _pose(facing=True, right_vis=0.0):
    """33 x 4 body pose (0..1), shoulders at y 0.4, the left hand raised beside the left shoulder
    and the right arm hanging down (not seen unless right_vis).
    facing: they face the camera, so their left shoulder is on the picture's right."""
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 0.9
    out = 1 if facing else -1                            # their left side, in picture x
    l_x, r_x = 0.5 + 0.05 * out, 0.5 - 0.05 * out
    lm[11, :2], lm[12, :2] = (l_x, 0.4), (r_x, 0.4)
    lm[13, :2] = (l_x + 0.05 * out, 0.5)
    wx, wy = l_x + 0.07 * out, 0.35
    lm[15, :2] = (wx, wy)
    lm[17, :2], lm[19, :2] = (wx + 0.005, wy - 0.02), (wx - 0.005, wy - 0.02)
    lm[14, :2], lm[16, :2] = (r_x - 0.05 * out, 0.55), (r_x - 0.05 * out, 0.7)
    lm[18, :2] = lm[20, :2] = (r_x - 0.05 * out, 0.72)
    lm[[14, 16, 18, 20], 3] = right_vis
    return lm


def test_close_up_around_a_wrist_the_hand_model_missed():
    pose = _pose()
    crops = hand_crops(pose, (FH, FW))
    assert len(crops) == 1                               # the right wrist is not visible
    arm, c, side = crops[0]
    assert arm == 0
    wrist = pose[15, :2] * (FW, FH)
    assert np.linalg.norm(c - wrist) < 20 and 64 <= side < 300
    # the whole picture already found that hand: no close-up
    found = [_hand(wrist - (30 * 0.3, 160 * 0.3 + 10), s=0.3)]
    assert hand_crops(pose, (FH, FW), found) == []


def test_close_up_is_padded_at_the_edge_of_the_picture():
    frame = np.zeros((FH, FW, 3), np.uint8)
    frame[0:10, 0:10] = 255                              # a white corner
    img, x0, y0 = _square(frame, np.array([0.0, 0.0]), 100.0)
    assert img.shape == (CROP_PX, CROP_PX, 3) and (x0, y0) == (-50, -50)
    assert img[CROP_PX // 2 + 5, CROP_PX // 2 + 5].min() > 200     # the corner sits in the middle
    assert img[10, 10].max() == 0                                   # outside the picture: black


class FakeTracker:
    """Finds one hand in the middle of every close-up (or none)."""

    def __init__(self, find=True):
        self.find, self.calls = find, 0

    def __call__(self, img, ms=0):
        self.calls += 1
        assert img.shape[:2] == (CROP_PX, CROP_PX)
        return [_hand((CROP_PX / 2, CROP_PX / 2 - 60), s=0.6)] if self.find else []


def test_far_hand_found_in_a_close_up_is_put_back_in_the_picture():
    trackers = []
    far = FarHands(lambda: trackers.append(FakeTracker()) or trackers[-1])
    frame = np.zeros((FH, FW, 3), np.uint8)
    pose = _pose()
    hands = far(frame, pose, [], now=100.0)
    assert len(hands) == 1 and trackers[0].calls == 1 and trackers[1].calls == 0
    (_, c, side), = hand_crops(pose, frame.shape)
    # the hand sat in the middle of the close-up: in the picture it is around the close-up's centre
    assert np.linalg.norm(_palm(hands[0]) - c) < 0.25 * side
    assert is_pointing(hands[0])


def test_an_empty_close_up_waits_before_looking_again():
    trackers = []
    far = FarHands(lambda: trackers.append(FakeTracker(find=False)) or trackers[-1], retry_s=0.3)
    frame = np.zeros((FH, FW, 3), np.uint8)
    pose = _pose()
    assert far(frame, pose, [], now=100.0) == []
    assert far(frame, pose, [], now=100.1) == [] and trackers[0].calls == 1     # waiting
    far(frame, pose, [], now=100.4)
    assert trackers[0].calls == 2


def test_cursor_box_follows_the_body_and_mirrors_when_facing_the_camera():
    shape = (FH, FW)
    for facing in (True, False):
        pose = _pose(facing=facing)
        wrist = pose[15, :2] * (FW, FH)
        b = body_box(pose, wrist, shape)
        assert b is not None and b[4] == facing
        x0, y0, x1, y1, _ = b
        sw = 0.1 * FW
        assert abs((x1 - x0) - 1.4 * sw) < 1 and abs((y1 - y0) - 1.2 * sw) < 1
        # two hand positions inside the box: one on the picture's left, one on its right
        cy = (y0 + y1) / 2
        lft = pick_pointer([_hand((x0 + 0.25 * (x1 - x0), cy))], shape, None, pose=pose)
        rgt = pick_pointer([_hand((x0 + 0.75 * (x1 - x0), cy))], shape, None, pose=pose)
        assert lft["body"] and rgt["body"]
        if facing:      # facing the camera, the picture is mirrored: their right is the picture's left
            assert lft["sx"] > rgt["sx"]
        else:
            assert lft["sx"] < rgt["sx"]
        # higher hand, higher cursor
        up = pick_pointer([_hand((x0 + 0.5 * (x1 - x0), y0 + 0.2 * (y1 - y0)))], shape, None, pose=pose)
        down = pick_pointer([_hand((x0 + 0.5 * (x1 - x0), y0 + 0.6 * (y1 - y0)))], shape, None, pose=pose)
        assert up["sy"] < down["sy"]


def test_no_body_no_box():
    assert body_box(None, np.zeros(2), (FH, FW)) is None
    p = pick_pointer([_hand((640, 300))], (FH, FW), None)
    assert p["mode"] == "air" and not p["body"] and 0 <= p["sx"] <= 1


def test_the_persons_own_hand_wins_over_someone_elses():
    pose = _pose()
    wrist = pose[15, :2] * (FW, FH)
    own = _hand(wrist - (9, 58), s=0.3, pointing=False)        # their hand, resting, lower down
    other = _hand((200, 100), s=0.3)                             # a visitor pointing, higher up
    p = pick_pointer([other, own], (FH, FW), None, pose=pose)
    assert p["hand"] == 1
    assert pick_pointer([other, own], (FH, FW), None)["hand"] == 0     # without a body: the pointing hand


def test_hand_pointer_uses_far_hands_and_keeps_their_points():
    blank = lambda: (lambda img, ms=0: [])                       # noqa: E731  (the whole picture: no hands)
    hp = HandPointer(True, tracker_factory=blank, crop_factory=FakeTracker)
    try:
        hp.set_pose(_pose())
        deadline = time.time() + 3
        p = None
        while time.time() < deadline and p is None:
            hp.push(np.zeros((FH, FW, 3), np.uint8), None)
            time.sleep(0.02)
            p = hp.latest()
        assert p is not None and p["mode"] == "air" and p["body"] and p["pointing"]
        assert hp.far == 1
        pts = hp.latest_hands()
        assert pts and len(pts[0]) == 21 and all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts[0])
        assert "_box" not in p
    finally:
        hp.running = False
