"""Earlier live demo: YOLO presence + Gemma outline with GrabCut and tracking. Press q to quit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing
import threading
import time

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from derma.wounds.detect import draw_outline, refine, track
from derma.wounds.llm import ask_ollama as ask_local

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_AREA = 2000  # ignore outlines smaller than this many pixels
binary = YOLO(hf_hub_download(REPO, "yolo/Binary_YOLOv11s.pt"))

lock = threading.Lock()
shared = {
    "frame": None,
    "presence": "YOLO: checking...",
    "status": "Starting...",
    "gemma_result": None,  # None = nothing new, False = no wound, (pts, stage, conf) = wound
}
running = True


def presence_worker():
    while running:
        with lock:
            frame = None if shared["frame"] is None else shared["frame"].copy()
        if frame is None:
            time.sleep(0.05)
            continue
        r = binary(frame, verbose=False)[0]
        label = r.names[int(r.probs.top1)]
        conf = float(r.probs.top1conf)
        with lock:
            shared["presence"] = f"YOLO: {label} {conf:.2f}"


def gemma_worker():
    while running:
        with lock:
            frame = None if shared["frame"] is None else shared["frame"].copy()
            shared["status"] = "Gemma analyzing..."
        if frame is None:
            time.sleep(0.1)
            continue
        cv2.imwrite("snap_gemma.jpg", frame)
        try:
            res = ask_local("snap_gemma.jpg")
        except (Exception, SystemExit) as e:
            with lock:
                shared["status"] = f"Gemma error: {str(e)[:60]}"
            time.sleep(2)
            continue

        h, w = frame.shape[:2]
        poly = res.get("polygon") or []
        result = False
        if res.get("present") and len(poly) >= 3:
            pts = np.array([[float(x) * w, float(y) * h] for x, y in poly], np.float32)
            if cv2.contourArea(pts) >= MIN_AREA:
                result = (pts, res.get("stage", "unknown"), float(res.get("confidence", 0)))

        with lock:
            shared["gemma_result"] = result
            shared["status"] = f"Gemma: {result[1]}" if result else "Gemma: no wound found"


def main():
    global running
    threading.Thread(target=presence_worker, daemon=True).start()
    threading.Thread(target=gemma_worker, daemon=True).start()

    cap = cv2.VideoCapture(0)  # try 1 if the wrong camera opens
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Check System Settings > Privacy & Security > Camera.")

    poly, stage, conf = None, None, 0.0
    prev_gray = None
    n = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        with lock:
            shared["frame"] = frame
            pending = shared["gemma_result"]
            shared["gemma_result"] = None
            presence, status = shared["presence"], shared["status"]

        try:
            if pending is False:
                poly, stage = None, None
            elif pending is not None:
                new_poly, stage, conf = pending
                poly = refine(frame, new_poly)
            elif poly is not None and prev_gray is not None:
                poly = track(prev_gray, gray, poly)
                if poly is not None and n % 15 == 0:
                    poly = refine(frame, poly)
        except Exception as e:
            poly, stage = None, None
            with lock:
                shared["status"] = f"Recovered from error: {str(e)[:50]}"
        prev_gray = gray

        view = frame.copy()
        if poly is not None and len(poly) >= 3:
            draw_outline(view, poly, stage, conf)
        else:
            status = status if poly is None and "Gemma" in status else "Waiting for Gemma..."
        cv2.putText(view, presence, (10, 30), FONT, 0.8, (0, 255, 0), 2)
        cv2.putText(view, status, (10, 60), FONT, 0.6, (255, 255, 255), 2)
        cv2.imshow("Derma live outline", view)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
