import base64
import json
import re
import sys

import cv2
import numpy as np
import requests

MODEL = "gemma4:e4b"
API_URL = "http://localhost:11434/api/chat"

COLORS = {
    "Stage I": (200, 200, 255),
    "Stage II": (160, 230, 120),
    "Stage III": (120, 60, 90),
    "Stage IV": (200, 90, 230),
    "DTI": (255, 80, 80),
    "Unstageable": (230, 230, 40),
}

PROMPT = """You are helping with a research prototype that outlines pressure injuries (wounds) in photos.
Look at this image. If a pressure injury is visible, outline its edge.

Return ONLY a JSON object, with no other text:
{
  "present": true or false,
  "stage": "Stage I" | "Stage II" | "Stage III" | "Stage IV" | "DTI" | "Unstageable" | "unknown",
  "confidence": a number from 0 to 1,
  "polygon": a list of 12 to 30 [x, y] points tracing the wound edge, with x and y as fractions of image width and height (0 to 1), clockwise. Use [] if not present.
}
"""

def ask_local(path):
    """path: an image file path, or a BGR numpy frame."""
    if isinstance(path, np.ndarray):
        ok, buf = cv2.imencode(".jpg", path, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Could not encode frame")
        data = base64.standard_b64encode(buf.tobytes()).decode()
    else:
        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode()

    payload = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [{"role": "user", "content": PROMPT, "images": [data]}],
    }
    try:
        resp = requests.post(API_URL, json=payload, timeout=600)
    except requests.ConnectionError:
        sys.exit("Ollama is not running. Open the Ollama app, or run: ollama serve")
    if resp.status_code != 200:
        sys.exit(f"Ollama error {resp.status_code}: {resp.text[:500]}")

    text = resp.json()["message"]["content"]
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)

def draw(img, result):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if not result.get("present") or not result.get("polygon"):
        cv2.putText(img, "No pressure injury detected", (10, 35), font, 0.9, (0, 255, 0), 2)
        return img

    pts = np.array([[int(x * w), int(y * h)] for x, y in result["polygon"]], np.int32)
    stage = result.get("stage", "unknown")
    color = COLORS.get(stage, (0, 255, 0))
    conf = float(result.get("confidence", 0))

    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    cv2.polylines(img, [pts], True, color, 3)

    label = f"{stage}  {conf:.2f}"
    x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
    (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
    cv2.rectangle(img, (x, max(0, y - th - 14)), (x + tw + 12, y), color, -1)
    cv2.putText(img, label, (x + 6, max(th, y - 7)), font, 0.7, (255, 255, 255), 2)
    return img

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 segment_local.py yourimage.jpeg")

    path = sys.argv[1]
    result = ask_local(path)
    print(json.dumps({k: v for k, v in result.items() if k != "polygon"}, indent=2))

    img = cv2.imread(path)
    out = draw(img, result)
    out_path = "overlay_local_" + path.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".jpg"
    cv2.imwrite(out_path, out)
    print(f"Saved: {out_path}")
    print("Research prototype only. Not for clinical use.")
