"""Nurse alarm: loud sound and a spoken "Bedsore pain alert" until someone stops it.

On a Mac the computer itself plays it (afplay + say), with the volume turned up to full while the
alarm runs and put back afterwards, so it is heard even when the browser blocks sound.
Elsewhere spd-say / espeak / paplay are used if installed; the page also plays a siren.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time

MESSAGE = "Bedsore pain alert. Nurse needed."
MAC_SOUNDS = ("/System/Library/Sounds/Sosumi.aiff", "/System/Library/Sounds/Funk.aiff")


def _run(cmd, timeout=8.0):
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pass


class Alarm:
    def __init__(self, player=None):
        self.active = False
        self.since = 0.0
        self.count = 0                          # times the alarm was started this session
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._volume: str | None = None
        self.mac = platform.system() == "Darwin"
        self.player = player                    # tests pass a fake: player(kind) per sound
        self.voice = player is not None or (self.mac and shutil.which("say") is not None) \
            or any(shutil.which(c) for c in ("spd-say", "espeak", "espeak-ng"))

    def state(self) -> dict:
        return {"active": self.active, "since": self.since if self.active else None,
                "seconds": round(time.time() - self.since, 1) if self.active else 0,
                "server_sound": bool(self.voice), "count": self.count}

    def start(self):
        if self.active:
            return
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

    # --- sound ----------------------------------------------------------------------
    def _play(self, kind: str):
        if self.player is not None:
            self.player(kind)
            return
        if self.mac:
            if kind == "tone":
                _run(["afplay", "-v", "2", MAC_SOUNDS[0]])
            else:
                _run(["say", "-r", "170", MESSAGE])
            return
        if kind == "speak":
            for c in ("spd-say", "espeak-ng", "espeak"):
                if shutil.which(c):
                    _run([c, "-w", MESSAGE] if c == "spd-say" else [c, MESSAGE])
                    return
        elif shutil.which("paplay"):
            _run(["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"])

    def _loud(self):
        if not self.mac or self.player is not None:
            return
        try:
            out = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                                 capture_output=True, text=True, timeout=3)
            self._volume = out.stdout.strip() or None
            _run(["osascript", "-e", "set volume output volume 100 without output muted"], 3)
        except (OSError, subprocess.TimeoutExpired):
            self._volume = None

    def _restore(self):
        if self._volume and self._volume.isdigit():
            _run(["osascript", "-e", f"set volume output volume {self._volume}"], 3)
        self._volume = None

    def _loop(self):
        self._loud()
        try:
            while not self._stop.is_set():
                for _ in range(2):
                    if self._stop.is_set():
                        break
                    self._play("tone")
                if not self._stop.is_set():
                    self._play("speak")
                self._stop.wait(0.3)
        finally:
            self._restore()
