"""Outline a wound in one image with the Gemini API (sends the image to Google) and save an overlay.

Usage: python examples/segment_gemini.py photo.jpg
Research prototype only. Not for clinical use.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing

import json

import cv2

from derma.wounds.detect import draw_result
from derma.wounds.llm import ModelError, ask_gemini

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python examples/segment_gemini.py photo.jpg")
    path = sys.argv[1]
    try:
        result = ask_gemini(path)
    except ModelError as e:
        sys.exit(str(e))
    print(json.dumps({k: v for k, v in result.items() if k != "polygon"}, indent=2))
    out = draw_result(cv2.imread(path), result)
    out_path = "overlay_gemini_" + Path(path).stem + ".jpg"
    cv2.imwrite(out_path, out)
    print(f"Saved: {out_path}")
    print("Research prototype only. Not for clinical use.")
