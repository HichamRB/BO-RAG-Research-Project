from __future__ import annotations

import cv2
import numpy as np


def preprocess_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    """
    Safe preprocessing for old noisy scans:
    - grayscale
    - denoise
    - adaptive threshold
    - slight morphological open to remove speckles
    Returns BGR image (so later code stays consistent).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Denoise (fast, decent for scans)
    den = cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)

    # Adaptive threshold
    thr = cv2.adaptiveThreshold(
        den, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35, 11
    )

    # Remove small noise
    kernel = np.ones((2, 2), np.uint8)
    opened = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)

    # Convert back to BGR
    out = cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR)
    return out