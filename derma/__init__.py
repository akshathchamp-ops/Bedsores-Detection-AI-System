"""Derma: bedsore (pressure injury) and open-wound assistant for a camera + projector bedside rig.

Layout
------
app.py                bedside app (python -m derma, or the `derma` command)
vision.py             MediaPipe pose + person segmentation + hand tracking
patient/posture.py    posture, pressure zones, repositioning, wound off-loading, tilt, movement
patient/body.py       person outline from the segmentation mask
projection/calibration.py  camera -> projector homography (chessboard or 4 clicks)
projection/touch.py   fingertip dwell / pinch -> projected touch buttons
projection/overlay.py drawing for the monitor and the projector
wounds/detect.py      YOLO bedsore ensemble, wound findings, GrabCut refine, tracking
wounds/llm.py         Gemma (Ollama) and Gemini clients
wounds/prompts.py     wound prompt, wound types, stages
wounds/assess.py      size, tissue mix, periwound redness, PUSH score
wounds/history.py     per-site healing trend
evaluation/           metrics and the `derma-eval` command

Research prototype. Not clinically validated. Not for diagnosis.
"""

__version__ = "2.1.0"
