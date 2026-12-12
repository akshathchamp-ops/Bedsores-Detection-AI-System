"""Person outline from a soft segmentation mask."""

from __future__ import annotations

import cv2
import numpy as np


class OutlineExtractor:
    """Turns per-frame person masks into a stable, smooth outline polygon.

    The mask is averaged over time (exponential moving average) before
    thresholding, which removes most flicker from projector light and noise.
    """

    def __init__(self, alpha: float = 0.4, threshold: float = 0.5,
                 min_area_frac: float = 0.01, epsilon_frac: float = 0.002):
        self.alpha = alpha
        self.threshold = threshold
        self.min_area_frac = min_area_frac
        self.epsilon_frac = epsilon_frac
        self._avg: np.ndarray | None = None

    def reset(self) -> None:
        self._avg = None

    def update(self, mask: np.ndarray | None) -> np.ndarray | None:
        """mask: HxW float in 0..1 (or uint8 0..255). Returns Nx2 int32 points or None."""
        if mask is None:
            self._avg = None
            return None
        m = mask.astype(np.float32)
        if m.max() > 1.5:
            m /= 255.0
        if self._avg is None or self._avg.shape != m.shape:
            self._avg = m
        else:
            self._avg = self.alpha * m + (1 - self.alpha) * self._avg
        return mask_to_outline(self._avg, self.threshold, self.min_area_frac, self.epsilon_frac)


def mask_to_outline(mask: np.ndarray, threshold: float = 0.5, min_area_frac: float = 0.01,
                    epsilon_frac: float = 0.002) -> np.ndarray | None:
    """Largest blob of the mask as a simplified polygon (Nx2 int32), or None."""
    binary = (mask >= threshold).astype(np.uint8) * 255
    k = max(3, int(min(mask.shape) * 0.01) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_frac * mask.shape[0] * mask.shape[1]:
        return None
    approx = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True)
    return approx.reshape(-1, 2).astype(np.int32)
