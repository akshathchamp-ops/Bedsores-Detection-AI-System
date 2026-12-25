"""Nurse alarm: loud sound and a spoken "Bedsore pain alert" until someone stops it.

On a Mac the computer itself plays it (afplay + say) at whatever volume the computer is set to:
the volume is never changed. It is heard even when the browser blocks sound.
Elsewhere spd-say / espeak / paplay are used if installed; the page also plays a siren.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time

MESSAGE = "Bedsore pain alert. Nurse needed."      # no "help" or "stop": the microphone listens for those
MAC_SOUNDS = ("/System/Library/Sounds/Sosumi.aiff", "/System/Library/Sounds/Funk.aiff")


def _run(cmd, timeout=8.0, owner=None):
    """Play one sound; owner._proc lets stop() cut it off at once."""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return
    if owner is not None:
        owner._proc = proc
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()


class Alarm:
    def __init__(self, player=None):
        self.active = False
        self.since = 0.0
        self.source = ""                        # who called: button, wave, pressure pad, ...
        self.detail = ""
        self.count = 0                          # times the alarm was started this session
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = None
        self.mac = platform.system() == "Darwin"
        self.player = player                    # tests pass a fake: player(kind) per sound
        self.voice = player is not None or (self.mac and shutil.which("say") is not None) \
            or any(shutil.which(c) for c in ("spd-say", "espeak", "espeak-ng"))

    def state(self) -> dict:
        return {"active": self.active, "since": self.since if self.active else None,
                "source": self.source if self.active else "", "detail": self.detail if self.active else "",
                "seconds": round(time.time() - self.since, 1) if self.active else 0,
                "server_sound": bool(self.voice), "count": self.count}

    def start(self, source: str = "", detail: str = ""):
        if self.active:
            return
        self.source, self.detail = source, detail
        self.active, self.since = True, time.time()
        self.count += 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="NurseAlarm")
        self._thread.start()

    def stop(self):
        if not self.active:
            return
        self.active = False
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()                    # silence now, not after the sentence

    # --- sound ----------------------------------------------------------------------
    def _play(self, kind: str):
        if self.player is not None:
            self.player(kind)
            return
        if self.mac:
            if kind == "tone":
                _run(["afplay", MAC_SOUNDS[0]], owner=self)          # the computer's own volume, unchanged
            else:
                _run(["say", "-r", "170", MESSAGE], owner=self)
            return
        if kind == "speak":
            for c in ("spd-say", "espeak-ng", "espeak"):
                if shutil.which(c):
                    _run([c, "-w", MESSAGE] if c == "spd-say" else [c, MESSAGE], owner=self)
                    return
        elif shutil.which("paplay"):
            _run(["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"], owner=self)

    def _loop(self):
        while not self._stop.is_set():
            for _ in range(2):
                if self._stop.is_set():
                    break
                self._play("tone")
            if not self._stop.is_set():
                self._play("speak")
            self._stop.wait(0.3)
