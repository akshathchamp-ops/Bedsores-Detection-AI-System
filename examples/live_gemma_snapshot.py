"""Earlier live demo: YOLO presence; press S to outline a snapshot with Gemma, q to quit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing
import threading

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from derma.wounds.detect import draw_result as draw
from derma.wounds.llm import ask_ollama as ask_local

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
binary = YOLO(hf_hub_download(REPO, "yolo/Binary_YOLOv11s.pt"))

cap = cv2.VideoCapture(0)  # try 1 if the wrong camera opens
if not cap.isOpened():
    raise SystemExit("Could not open camera. Check System Settings > Privacy & Security > Camera.")

state = {"busy": False, "result": None, "status": "Press S to outline with Gemma"}

def analyze(frame):
    cv2.imwrite("snap.jpg", frame)
    try:
        state["result"] = ask_local("snap.jpg")
        state["status"] = "Outline ready. Press S to re-run."
    except (SystemExit, Exception) as e:
        state["status"] = f"Error: {e}"
    state["busy"] = False

frame_count = 0
presence = "Checking..."

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Fast presence check every 5th frame
    if frame_count % 5 == 0:
        r = binary(frame, verbose=False)[0]
        label = r.names[int(r.probs.top1)]
        presence = f"{label} {float(r.probs.top1conf):.2f}"

    view = frame.copy()
    if state["result"]:
        view = draw(view, state["result"])

    cv2.putText(view, presence, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(view, state["status"], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Derma live", view)
    frame_count += 1

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s") and not state["busy"]:
        state["busy"] = True
        state["result"] = None
        state["status"] = "Analyzing with Gemma..."
        threading.Thread(target=analyze, args=(frame.copy(),), daemon=True).start()

cap.release()
cv2.destroyAllWindows()
