"""Bedsore presence and stage for one image with the full YOLO ensemble (3 + 3 models, flip TTA).

Usage: python examples/yolo_ensemble_image.py photo.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing

import cv2

from derma.wounds.detect import ALL_BINARY, ALL_STAGE, YoloEnsemble, is_negative_label

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python examples/yolo_ensemble_image.py photo.jpg")
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Could not read {sys.argv[1]}")
    label, conf, _ = YoloEnsemble(ALL_BINARY).top(img)
    if is_negative_label(label):
        print(f"No pressure sore detected ({conf:.2f})")
    else:
        stage, sconf, _ = YoloEnsemble(ALL_STAGE).top(img)
        print(f"Pressure sore detected ({conf:.2f})")
        print(f"Stage: {stage} ({sconf:.2f})")
