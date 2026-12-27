"""The pressure pad calls the nurse when the pressure stays High for 2 seconds."""

from types import SimpleNamespace

from derma.sensors.mat import PadCall
from derma.ui.alarm import Alarm
from derma.ui.server import Runner


def spot(peak, name="sacrum"):
    return [{"name": name, "peak": peak}, {"name": "left heel", "peak": 0.1}]


def feed(pad, peak, t0, t1):
    calls, n = [], round((t1 - t0) * 10)
    for i in range(n + 1):
        area = pad.update(spot(peak) if peak is not None else [], t0 + i / 10)
        if area:
            calls.append((area, round(t0 + i / 10, 1)))
    return calls


def test_calls_once_after_two_seconds_of_high():
    pad = PadCall()
    assert feed(pad, 0.9, 0, 1.8) == []
    assert feed(pad, 0.9, 1.9, 60) == [("sacrum", 2.0)]          # and not again while it stays high


def test_a_short_press_or_medium_does_not_call():
    pad = PadCall()
    assert feed(pad, 0.9, 0, 1.5) + feed(pad, 0.2, 1.6, 2.5) + feed(pad, 0.9, 2.6, 4.2) == []
    assert feed(PadCall(), 0.6, 0, 30) == []


def test_calls_again_after_the_pressure_was_relieved():
    pad = PadCall()
    assert len(feed(pad, 0.9, 0, 10)) == 1
    assert feed(pad, 0.9, 10.1, 10.1) + feed(pad, 0.3, 10.2, 11) + feed(pad, 0.9, 11.1, 20) == []   # a blip
    feed(pad, 0.3, 20.1, 24)
    assert len(feed(pad, 0.9, 24.1, 30)) == 1


def test_switched_off():
    pad = PadCall()
    pad.enabled = False
    assert feed(pad, 0.9, 0, 30) == []


def _run(status, fallback=False, mode="grid"):
    r = Runner(None, None, "test")
    r.alarm = Alarm(player=lambda kind: None)
    log = []
    r.engine = SimpleNamespace(mat=SimpleNamespace(status=status, fallback=fallback, mode=mode),
                               log=SimpleNamespace(write=lambda *a: log.append(a)))
    try:
        for i in range(70):
            r._watch_pad(spot(0.9), 100 + i / 10)
        return r.alarm.state(), log
    finally:
        r.alarm.stop()


def test_the_alarm_says_the_pressure_pad_called():
    st, log = _run("live")
    assert st["active"] and st["source"] == "pressure pad" and st["detail"] == "Sacrum: high for 2 seconds"
    assert len(log) == 1 and "pressure pad" in log[0][1]
    assert "(estimated)" in _run("live", mode="load")[0]["detail"]


def test_demo_values_or_a_lost_pad_never_call():
    assert not _run("simulated", fallback=True)[0]["active"]
    assert not _run("stale")[0]["active"]
    assert _run("simulated")[0]["active"]                         # a simulator started on purpose does
