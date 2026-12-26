import time

import numpy as np

from derma.patient.animal_pose import JOINTS, crop, decode, is_paw, match, smooth
from derma.patient.animals import Animal, AnimalWorker
from derma.ui.pointer import HandPointer

DOG = Animal("dog", 0.9, (0.1, 0.4, 0.5, 0.9))
PERSON = Animal("person", 0.9, (0.45, 0.1, 0.8, 0.95))


def _joints(**at):
    j = np.zeros((17, 3), np.float32)
    for name, (x, y) in at.items():
        j[JOINTS.index(name.replace("_", " "))] = x, y, 0.9
    return j


def _open_hand(cx, cy, w=1280, h=720, s=60):
    hand = np.zeros((21, 2), np.float32)
    for f, base in enumerate((1, 5, 9, 13, 17)):
        for k in range(4):
            hand[base + k] = (f - 2) * 0.25 * s, -(0.6 + 0.35 * k) * s
    return hand - hand[[0, 5, 9, 13, 17]].mean(axis=0) + (cx * w, cy * h)


def test_crop_and_decode_put_a_joint_back_where_it_was():
    img = np.zeros((720, 1280, 3), np.uint8)
    x, sq = crop(img, (0.25, 0.25, 0.5, 0.75))
    assert x.shape == (1, 3, 256, 256)
    want = np.array([0.4, 0.6])
    px = (want * (1280, 720) - sq[:2]) / sq[2] * 512
    sx, sy = np.zeros((17, 512)), np.zeros((17, 512))
    sx[:, round(px[0])], sy[:, round(px[1])] = 0.8, 0.7
    out = decode(sx, sy, sq, img.shape)
    assert np.allclose(out[:, :2], want, atol=0.002) and np.allclose(out[:, 2], 0.7)


def test_smooth_steadies_jitter_and_follows_movement():
    old = np.zeros((17, 3), np.float32) + 0.5
    near, far = old.copy(), old.copy()
    near[:, 0] += 0.001
    far[:, 0] += 0.2
    assert np.all(smooth(near, old, 0.4)[:, 0] < near[:, 0])
    assert np.allclose(smooth(far, old, 0.4), far)


def test_match_finds_the_same_animal():
    assert match(DOG.box, [PERSON.box, (0.12, 0.42, 0.5, 0.9)]) == 1
    assert match(DOG.box, [(0.8, 0, 1, 0.2)]) is None and match(DOG.box, []) is None


def test_a_paw_is_not_a_hand():
    assert is_paw((0.3, 0.6), [DOG], [])
    assert is_paw((0.505, 0.6), [DOG], [])                 # just beside the outline
    assert not is_paw((0.9, 0.2), [DOG], [])
    assert not is_paw((0.3, 0.6), [], [])


def test_someone_stroking_the_animal_keeps_their_hand():
    assert not is_paw((0.48, 0.6), [DOG], [PERSON])
    paw = Animal("dog", 0.9, DOG.box, joints=_joints(left_front_paw=(0.48, 0.6)))
    assert is_paw((0.48, 0.6), [paw], [PERSON])            # but right on a paw it is the paw


def test_a_person_mistaken_for_an_animal_keeps_their_hands():
    assert not is_paw((0.6, 0.5), [Animal("bear", 0.4, PERSON.box)], [PERSON])


def _run(hand, animals, people=()):
    hp = HandPointer(True, tracker_factory=lambda: (lambda img, ms=0: [hand]))
    try:
        hp.set_animals(animals, people)
        deadline = time.time() + 3
        while time.time() < deadline and not hp.palms_at:
            hp.push(np.zeros((720, 1280, 3), np.uint8), None)
            time.sleep(0.02)
        assert hp.palms_at
        return hp.latest(), hp.latest_palms(), hp.latest_hands(), hp.paws
    finally:
        hp.running = False


def test_a_paw_moves_nothing_and_waves_nothing():
    assert _run(_open_hand(0.3, 0.6), [DOG]) == (None, None, None, 1)
    pointer, palms, pts, paws = _run(_open_hand(0.7, 0.4), [DOG], [PERSON])
    assert pointer is not None and palms["hands"][0]["open"] and pts and paws == 0


def test_an_animal_lost_for_a_moment_is_remembered():
    hp = HandPointer(False)
    hand = _open_hand(0.3, 0.6)
    hp.set_animals([DOG], [], now=100.0)
    hp.set_animals([], [], now=100.8)
    assert hp._human([hand], (720, 1280)) == []
    hp.set_animals([], [], now=101.5)
    assert len(hp._human([hand], (720, 1280))) == 1


def _worker(joints_factory, species="dog"):
    w = AnimalWorker(True, lambda: (lambda f: [Animal(species, 0.9, DOG.box)]), 0.01, joints_factory)
    deadline = time.time() + 3
    while time.time() < deadline and not (w.joints_state in ("ready", "unavailable") and w.seq > 3):
        w.push(np.zeros((72, 128, 3), np.uint8))
        time.sleep(0.01)
    w.push(np.zeros((72, 128, 3), np.uint8))
    time.sleep(0.1)
    w.running = False
    return w


def test_worker_adds_joints_to_mammals_only():
    pose = lambda: (lambda f, box: _joints(nose=(0.2, 0.5)))        # noqa: E731
    w = _worker(pose)
    assert w.joints_state == "ready" and w.latest()[1][0].joints.shape == (17, 3)
    assert _worker(pose, "bird").latest()[1][0].joints is None


def test_animals_still_work_without_the_joints_model():
    def broken():
        raise RuntimeError("no network")
    w = _worker(broken)
    assert w.state == "ready" and w.joints_state == "unavailable" and w.latest()[1][0].joints is None
