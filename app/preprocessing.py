from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessedImage:
    original_bgr: np.ndarray
    original_rgb: np.ndarray
    grayscale: np.ndarray
    enhanced: np.ndarray


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR array."""
    buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode the uploaded image.")
    return image


def preprocess_image(image_bgr: np.ndarray) -> PreprocessedImage:
    """Enhance contrast and suppress uneven background for classical segmentation."""
    grayscale = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    grayscale = cv2.normalize(grayscale, None, 0, 255, cv2.NORM_MINMAX)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(grayscale)

    blur = cv2.GaussianBlur(contrast, (5, 5), 0)

    min_dim = min(blur.shape[:2])
    background_radius = max(15, (min_dim // 18) | 1)
    background_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (background_radius, background_radius)
    )
    background = cv2.morphologyEx(blur, cv2.MORPH_OPEN, background_kernel)
    enhanced = cv2.subtract(blur, background)
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

    return PreprocessedImage(
        original_bgr=image_bgr,
        original_rgb=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        grayscale=grayscale,
        enhanced=enhanced,
    )
