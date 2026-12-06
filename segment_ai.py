import base64
import json
import os
import re
import sys

import cv2
import numpy as np
import requests

MODEL = "gemini-3.8-flash"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
API_KEY = os.environ.get("GEMINI_API_KEY")

# Colors in BGR, roughly matching the reference figure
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

Return ONLY a JSON object, with no other text and no code fences:
{
  "present": true or false,
  "stage": "Stage I" | "Stage II" | "Stage III" | "Stage IV" | "DTI" | "Unstageable" | "unknown",
  "confidence": a number from 0 to 1,
  "polygon": a list of 12 to 30 [x, y] points tracing the wound edge, with x and y as fractions of image width and height (0 to 1), clockwise. Use [] if not present.
}
"""

def ask_gemini(path):
    if not API_KEY:
        sys.exit("Set your key first: export GEMINI_API_KEY='your-key'")

    suffix = os.path.splitext(path)[1].lower()
    mime = {".png": "image/png", ".webp": "image/webp"}.get(suffix, "image/jpeg")
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode()

    payload = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": mime, "data": data}},
                {"text": PROMPT},
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0,
        },
    }
    headers = {"x-goog-api-key": API_KEY, "Content-Type": "application/json"}
    resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    if resp.status_code != 200:
        sys.exit(f"Gemini error {resp.status_code}: {resp.text[:500]}")

    parts = resp.json()["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts)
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

    # Semi-transparent fill plus a solid outline
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    cv2.polylines(img, [pts], True, color, 3)

    # Label tag above the wound
    label = f"{stage}  {conf:.2f}"
    x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
    (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
    cv2.rectangle(img, (x, max(0, y - th - 14)), (x + tw + 12, y), color, -1)
    cv2.putText(img, label, (x + 6, max(th, y - 7)), font, 0.7, (255, 255, 255), 2)
    return img

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 segment_ai.py yourimage.jpeg")

    path = sys.argv[1]
    result = ask_gemini(path)
    print(json.dumps({k: v for k, v in result.items() if k != "polygon"}, indent=2))

    img = cv2.imread(path)
    out = draw(img, result)
    out_path = "overlay_" + os.path.splitext(os.path.basename(path))[0] + ".jpg"
    cv2.imwrite(out_path, out)
    print(f"Saved: {out_path}")
    print("Research prototype only. Not for clinical use.")
