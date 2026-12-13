"""Find the cameras on this computer so the page can switch between them."""

from __future__ import annotations

import json
import platform
import subprocess

import cv2


def camera_names() -> list[str]:
    """Camera names macOS reports (order is not guaranteed to match OpenCV's numbers)."""
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"], capture_output=True,
                             text=True, timeout=8).stdout
        return [c.get("_name", "") for c in json.loads(out).get("SPCameraDataType", []) if c.get("_name")]
    except Exception:
        return []


def probe(index: int) -> tuple[int, int] | None:
    """Open camera `index` briefly. Returns its frame size, or None if there is no camera there."""
    # on a Mac, ask AVFoundation only (no FFmpeg fallback and its extra warning)
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION) if platform.system() == "Darwin" else cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return frame.shape[1], frame.shape[0]
    finally:
        cap.release()


def list_cameras(current: str, max_index: int = 5) -> list[dict]:
    """Cameras 0..max_index that open, plus the current source. The current one is not reopened."""
    found = []
    misses = 0
    for i in range(max_index + 1):
        if str(i) == str(current):
            found.append({"id": str(i), "label": f"Camera {i}", "size": None})
            misses = 0
            continue
        size = probe(i)
        if size is None:
            misses += 1
            if i >= 1:          # cameras are numbered without gaps: stop at the first one missing
                break
            continue
        misses = 0
        found.append({"id": str(i), "label": f"Camera {i}", "size": f"{size[0]}×{size[1]}"})
    if not str(current).isdigit():
        found.insert(0, {"id": str(current), "label": str(current).split("/")[-1], "size": None})
    return found
