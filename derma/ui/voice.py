"""Voice commands from the computer's microphone: "help" calls the nurse, "stop" stops the alarm.

Runs offline with Vosk, limited to just those two words (anything else is ignored), so nothing
said in the room leaves the computer. The small English model (about 40 MB) downloads on the
first run into the models folder. The first time, macOS asks to allow Terminal to use the
microphone (System Settings > Privacy & Security > Microphone).

state: off | loading | listening | unavailable
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request
import zipfile

MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
MODEL_NAME = "vosk-model-small-en-us-0.15"
WORDS = ("help", "stop")
RATE = 16000
MIN_CONF = {"help": 0.75, "stop": 0.65}     # "help" starts an alarm: be a little stricter
REPEAT_S = 2.0                               # one command per word per 2 s


def model_dir():
    from ..vision import models_dir
    folder = models_dir() / MODEL_NAME
    if not folder.exists():
        print("Downloading the voice model (about 40 MB) ...")
        zpath = models_dir() / (MODEL_NAME + ".zip")
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(models_dir())
        zpath.unlink(missing_ok=True)
    return folder


def _vosk_recognizer():
    import vosk
    vosk.SetLogLevel(-1)
    rec = vosk.KaldiRecognizer(vosk.Model(str(model_dir())), RATE, json.dumps(list(WORDS) + ["[unk]"]))
    rec.SetWords(True)
    return rec


def _mic(callback):
    import sounddevice as sd
    stream = sd.RawInputStream(samplerate=RATE, blocksize=RATE // 5, dtype="int16", channels=1,
                               callback=lambda data, frames, t, status: callback(bytes(data)))
    stream.start()
    name = sd.query_devices(kind="input").get("name", "microphone")
    return stream, name


def words_in(result: dict) -> list[str]:
    """The command words in a Vosk result, confident enough to act on."""
    out = []
    for w in result.get("result") or []:
        word = str(w.get("word", "")).lower()
        if word in WORDS and float(w.get("conf", 0)) >= MIN_CONF[word]:
            out.append(word)
    if not result.get("result"):                # no per-word detail: use the text
        out += [t for t in str(result.get("text", "")).lower().split() if t in WORDS]
    return out


class VoiceCommands:
    def __init__(self, enabled: bool, on_word, recognizer_factory=None, mic_factory=None):
        self.on_word = on_word
        self.enabled = enabled
        self.state = "loading" if enabled else "off"
        self.detail = ""
        self.device = ""
        self.heard = ""                         # last command word
        self.heard_at = 0.0
        self.level = 0.0                        # microphone loudness 0..1, for the page
        self.loud_at = 0.0
        self.started = 0.0
        self.running = True
        self.q: queue.Queue[bytes] = queue.Queue(maxsize=100)
        self._last: dict[str, float] = {}
        if enabled:
            threading.Thread(target=self._loop, args=(recognizer_factory or _vosk_recognizer, mic_factory or _mic),
                             daemon=True, name="Voice").start()

    def state_dict(self) -> dict:
        now = time.time()
        detail = self.detail
        if self.state == "listening" and now - self.started > 8 and now - self.loud_at > 8:
            detail = ("No sound from the microphone. On a Mac: System Settings > Privacy & Security > "
                      "Microphone, allow Terminal, then restart Derma.")
        return {"state": self.state, "detail": detail, "device": self.device, "heard": self.heard,
                "heard_ago": round(now - self.heard_at, 1) if self.heard_at else None,
                "level": round(self.level, 3), "enabled": self.enabled}

    def feed(self, data: bytes):
        """Microphone callback: keep the newest audio, never block the audio thread."""
        if not self.enabled:
            return
        n = len(data) // 2
        if n:
            import numpy as np
            a = np.frombuffer(data, np.int16).astype(np.float32)
            self.level = 0.8 * self.level + 0.2 * min(1.0, float(np.sqrt((a * a).mean())) / 6000)
            if np.abs(a).max() > 60:
                self.loud_at = time.time()
        try:
            self.q.put_nowait(data)
        except queue.Full:
            pass

    def hear(self, word: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if now - self._last.get(word, 0.0) < REPEAT_S:
            return False
        self._last[word] = now
        self.heard, self.heard_at = word, now
        self.on_word(word)
        return True

    def _loop(self, recognizer_factory, mic_factory):
        try:
            rec = recognizer_factory()
        except ImportError:
            self.state, self.detail = "unavailable", "Voice needs vosk and sounddevice: pip install vosk sounddevice"
            return
        except Exception as e:  # model download failed, ...
            self.state, self.detail = "unavailable", f"Voice model: {e}"
            return
        try:
            stream, self.device = mic_factory(self.feed)
        except Exception as e:
            self.state, self.detail = "unavailable", f"Microphone: {e}"
            return
        self.state, self.started, self.detail = "listening", time.time(), ""
        try:
            while self.running:
                try:
                    data = self.q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if rec.AcceptWaveform(data):        # a phrase ended (a short pause): check its words
                    for w in words_in(json.loads(rec.Result())):
                        self.hear(w)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
