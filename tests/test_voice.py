"""Voice commands: "help" calls the nurse, "stop" stops the alarm; nothing else does anything."""

import json
import time

import numpy as np

from derma.ui.pointer import palm_list
from derma.ui.voice import VoiceCommands, words_in


def test_words_need_confidence():
    assert words_in({"result": [{"word": "help", "conf": 0.9}], "text": "help"}) == ["help"]
    assert words_in({"result": [{"word": "help", "conf": 0.5}], "text": "help"}) == []      # unsure: ignored
    assert words_in({"result": [{"word": "stop", "conf": 0.8}]}) == ["stop"]
    assert words_in({"text": "[unk] help"}) == ["help"]
    assert words_in({"text": "hello there"}) == []


class _Rec:
    """Plays back a list of Vosk results, one per audio block."""

    def __init__(self, results):
        self.results = list(results)

    def AcceptWaveform(self, data):
        return bool(self.results)

    def Result(self):
        return json.dumps(self.results.pop(0))


def test_listener_calls_and_stops_once_per_word():
    said = []
    feed = {}

    def mic(cb):
        feed["cb"] = cb
        return type("S", (), {"stop": lambda s: None, "close": lambda s: None})(), "Test mic"

    results = [{"result": [{"word": "help", "conf": 0.95}]}, {"result": [{"word": "help", "conf": 0.95}]},
               {"text": "[unk]"}, {"result": [{"word": "stop", "conf": 0.9}]}]
    v = VoiceCommands(True, said.append, recognizer_factory=lambda: _Rec(results), mic_factory=mic)
    for _ in range(50):
        if "cb" in feed:
            break
        time.sleep(0.01)
    for _ in range(4):
        feed["cb"](np.full(3200, 500, np.int16).tobytes())
    for _ in range(100):
        if len(said) >= 2:
            break
        time.sleep(0.01)
    v.running = False
    assert said == ["help", "stop"]               # the second "help" within 2 s is not repeated
    st = v.state_dict()
    assert st["state"] == "listening" and st["device"] == "Test mic" and st["heard"] == "stop"


def test_missing_voice_packages_are_reported():
    def broken():
        raise ImportError("no vosk")
    v = VoiceCommands(True, print, recognizer_factory=broken)
    for _ in range(100):
        if v.state != "loading":
            break
        time.sleep(0.01)
    assert v.state == "unavailable" and "pip install" in v.detail


def _hand(cx, cy, open_=True, s=40.0):
    """21 hand landmarks: wrist at the bottom, fingers up (straight if open)."""
    h = np.zeros((21, 2), np.float32)
    h[0] = (cx, cy + s)
    for f, x in zip(range(5), (-1.2, -0.6, 0, 0.6, 1.2)):
        base = 1 + 4 * f
        for j in range(4):
            reach = (j + 1) * 0.5 if (open_ or f == 0) else (0.5 if j < 2 else 0.3)
            h[base + j] = (cx + x * s * 0.5, cy + s - reach * s)
    return h


def test_palms_report_every_hand_left_to_right():
    pl = palm_list([_hand(500, 300), _hand(100, 300, open_=False)], (480, 640))
    assert [round(p["px"], 2) for p in pl] == [round(p["px"], 2) for p in sorted(pl, key=lambda p: p["px"])]
    assert pl[0]["px"] < pl[1]["px"] and pl[1]["open"] and not pl[0]["open"]
