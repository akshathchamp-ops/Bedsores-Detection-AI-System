import numpy as np

from derma.engine import Engine, state_dict
from derma.patient.animals import (COCO_ANIMALS, PRESSURE_POINTS, Animal, AnimalTracker, AnimalWorker,
                                   animal_warnings, parse_people, parse_results, simplify)
from derma.vision import PoseResult


class _T:
    """Stand-in for a torch tensor."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = _T(cls), _T(conf), _T(xyxy)

    def __len__(self):
        return len(self.cls.a)


class _Masks:
    def __init__(self, xyn):
        self.xyn = xyn


class _Result:
    def __init__(self, cls, conf, xyxy, xyn=None):
        self.boxes = _Boxes(cls, conf, xyxy)
        self.masks = _Masks(xyn) if xyn is not None else None


def _circle(cx, cy, r, n=200):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).astype(np.float32)


def test_every_species_has_pressure_points():
    assert set(PRESSURE_POINTS) == set(COCO_ANIMALS.values())


def test_parse_keeps_animals_only_largest_first():
    res = _Result(cls=[0, 16, 15], conf=[0.9, 0.8, 0.7],
                  xyxy=[[0, 0, 100, 100], [10, 10, 60, 60], [0, 0, 200, 100]],
                  xyn=[_circle(.1, .1, .05), _circle(.3, .3, .1), _circle(.5, .5, .2)])
    out = parse_results(res, (200, 400, 3))
    assert [a.species for a in out] == ["cat", "dog"]      # person (class 0) dropped, cat is bigger
    assert out[0].box == (0.0, 0.0, 0.5, 0.5)
    assert out[0].label == "Cat"
    assert 3 <= len(out[0].poly) <= 80


def test_simplify_caps_points():
    p = simplify(_circle(.5, .5, .4, 2000), max_points=30)
    assert 3 <= len(p) <= 30
    assert np.allclose(p.mean(0), [.5, .5], atol=.02)


def test_tracker_steady_species_and_still_time():
    t = [0.0]
    tr = AnimalTracker(clock=lambda: t[0])
    dog = Animal("dog", .9, (.2, .2, .6, .6))
    for i in range(5):
        t[0] = i * 60
        tr.update([dog])
    assert tr.species == "dog"
    assert abs(tr.still_minutes() - 4) < 1e-6
    tr.update([Animal("cat", .5, (.2, .2, .6, .6))])        # one odd frame does not flip the label
    assert tr.species == "dog"
    t[0] = 300
    tr.update([Animal("dog", .9, (.5, .2, .9, .6))])         # moved: still time restarts
    assert tr.still_minutes() == 0


def test_turn_warning_after_species_limit():
    assert animal_warnings("dog", 100) == []
    w = animal_warnings("dog", 250)
    assert w and "Dog has not moved for 250 min" in w[0] and "elbow" in w[0]
    assert animal_warnings(None, 999) == []


class _NoPose:
    def __call__(self, frame, ts_ms=None):
        return PoseResult(None, None)


def test_engine_reports_and_logs_animals(tmp_path):
    t = [1000.0]
    worker = AnimalWorker(False)
    worker.state = "ready"
    eng = Engine(_NoPose(), log_dir=tmp_path, clock=lambda: t[0], animals=worker)
    frame = np.zeros((90, 160, 3), np.uint8)
    for i in range(6):
        with worker.lock:
            worker.animals = [Animal("horse", .88, (.1, .2, .7, .9), _circle(.4, .5, .2, 20))]
            worker.seq += 1
        t[0] += 1
        s = eng.step(frame)
    d = state_dict(s, eng)
    assert d["animals"]["species"] == "horse"
    assert d["animals"]["items"][0]["label"] == "Horse"
    assert "hock" in d["animals"]["points"]
    assert [e["text"] for e in eng.log.recent if e["kind"] == "animal"] == ["Horse detected, confidence 0.88"]
    for i in range(6):
        with worker.lock:
            worker.animals = []
            worker.seq += 1
        s = eng.step(frame)
    assert eng.log.recent[-1]["text"] == "Horse out of view"
    assert state_dict(s, eng)["animals"]["items"] == []


def test_parse_people_keeps_confident_people_only():
    res = _Result(cls=[0, 16, 0], conf=[0.9, 0.8, 0.3],
                  xyxy=[[0, 0, 100, 100], [10, 10, 60, 60], [0, 0, 200, 100]],
                  xyn=[_circle(.1, .1, .05), _circle(.3, .3, .1), _circle(.5, .5, .2)])
    out = parse_people(res, (200, 400, 3))
    assert [a.species for a in out] == ["person"]          # the dog and the unsure person are dropped
    assert out[0].box == (0.0, 0.0, 0.25, 0.5)
    assert 3 <= len(out[0].poly) <= 120


def test_worker_keeps_people_from_the_same_pass():
    import time

    class _Det:
        last_people = []

        def __call__(self, frame):
            self.last_people = [Animal("person", 0.9, (0.1, 0.1, 0.5, 0.9))]
            return [Animal("dog", 0.8, (0.6, 0.6, 0.9, 0.9))]

    w = AnimalWorker(True, _Det, interval=0.01)
    try:
        w.push(np.zeros((10, 10, 3), np.uint8))
        t0 = time.time()
        while not w.latest_people() and time.time() - t0 < 2:
            time.sleep(0.01)
        assert [a.species for a in w.latest_people()] == ["person"]
        assert [a.species for a in w.latest()[1]] == ["dog"]
        assert w.latest_people(max_age=-1) == []              # too old: not used
    finally:
        w.running = False
