from huggingface_hub import hf_hub_download
from ultralytics import YOLO
import numpy as np
from PIL import Image

REPO = "MrCzaro/Pressure_sore_classifier_YOLO"
BINARY = ["yolo/Binary_YOLOv8x.pt", "yolo/Binary_YOLOv11s.pt", "yolo/Binary_YOLOv26x.pt"]
STAGE = ["yolo/Multiclass_YOLOv8n.pt", "yolo/Multiclass_YOLOv8x.pt", "yolo/Multiclass_YOLOv26m.pt"]

def ensemble(files, img):
    probs, names = [], None
    for f in files:
        path = hf_hub_download(REPO, f)
        model = YOLO(path)
        r = model(img, verbose=False)[0]
        probs.append(r.probs.data.cpu().numpy())
        names = names or r.names
    avg = np.mean(probs, axis=0)
    i = int(np.argmax(avg))
    return names[i], float(avg[i])

img = Image.open("test.jpeg").convert("RGB")

label, conf = ensemble(BINARY, img)
if "not" in label.lower():
    print(f"No pressure sore detected ({conf:.2f})")
else:
    stage, sconf = ensemble(STAGE, img)
    print(f"Pressure sore detected ({conf:.2f})")
    print(f"Stage: {stage} ({sconf:.2f})")

