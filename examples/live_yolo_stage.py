"""Earlier live demo: YOLO bedsore presence and stage on the camera view. Press q to quit."""
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
binary = YOLO(hf_hub_download(REPO, "yolo/Binary_YOLOv11s.pt"))
stage = YOLO(hf_hub_download(REPO, "yolo/Multiclass_YOLOv8n.pt"))

CAMERA = 0  # try 1 if the wrong camera opens
cap = cv2.VideoCapture(CAMERA)
if not cap.isOpened():
    raise SystemExit("Could not open camera. Check System Settings > Privacy & Security > Camera.")

frame_count = 0
label_text = "Starting..."
stage_text = ""

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Presence check every 3rd frame
    if frame_count % 3 == 0:
        r = binary(frame, verbose=False)[0]
        label = r.names[int(r.probs.top1)]
        conf = float(r.probs.top1conf)
        label_text = f"{label} {conf:.2f}"
        if "not" in label.lower():
            stage_text = ""
        elif frame_count % 15 == 0:
            # Staging only when a sore is detected, and less often
            s = stage(frame, verbose=False)[0]
            stage_text = f" | Stage {s.names[int(s.probs.top1)]}"

    cv2.putText(frame, label_text + stage_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Derma live", frame)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
