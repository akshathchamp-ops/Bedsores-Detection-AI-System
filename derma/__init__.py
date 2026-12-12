"""Derma: pressure-injury (bedsore) assistant for a camera + projector bedside rig.

Modules
-------
posture    patient posture from pose landmarks, pressure zones, repositioning timer
body       person outline from a segmentation mask
projector  camera -> projector calibration (homography) and projector rendering helpers
touch      turns a tracked fingertip into touch-screen style clicks on projected buttons
vision     MediaPipe pose / segmentation / hand tracking wrappers
wound      YOLO ensemble classification, Gemma outline, GrabCut refinement, tracking
metrics    evaluation metrics (sensitivity, specificity, AUC, kappa, IoU, bootstrap CIs)

Research prototype. Not clinically validated. Not for diagnosis.
"""

__version__ = "2.0.0"
