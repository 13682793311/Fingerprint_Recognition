"""Adaptive foreground masks for scanner-captured fingerprint images."""

import cv2
import numpy as np
from skimage import morphology


def _grayscale_uint8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim == 3:
        values = cv2.cvtColor(values.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if values.ndim != 2:
        raise ValueError("Fingerprint image must be a grayscale or BGR image")
    if values.dtype == np.uint8:
        return values
    return np.clip(values, 0, 255).astype(np.uint8)


def estimate_fingerprint_roi(
    image: np.ndarray,
    block_size: int = 16,
    min_local_std: float = 8.0,
    min_gradient_energy: float = 12.0,
    min_area_ratio: float = 0.02,
) -> np.ndarray:
    """Return the largest connected region containing ridge-like texture."""
    gray = _grayscale_uint8(image)
    window = max(5, int(block_size) | 1)
    values = gray.astype(np.float32)
    mean = cv2.boxFilter(values, cv2.CV_32F, (window, window))
    square_mean = cv2.boxFilter(values * values, cv2.CV_32F, (window, window))
    local_std = np.sqrt(np.maximum(square_mean - mean * mean, 0.0))
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.boxFilter(
        cv2.magnitude(gx, gy), cv2.CV_32F, (window, window)
    )
    texture = (local_std >= min_local_std) & (
        gradient >= min_gradient_energy
    )
    kernel_size = max(3, (window // 2) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    joined = cv2.morphologyEx(
        texture.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2
    )
    joined = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(
        joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.zeros(gray.shape, dtype=bool)
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < gray.size * min_area_ratio:
        return np.zeros(gray.shape, dtype=bool)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)
    halo_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (window, window)
    )
    mask = cv2.erode(
        mask,
        halo_kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return mask.astype(bool)


def clean_ridge_map(
    binary: np.ndarray, roi: np.ndarray, min_size: int = 12
) -> np.ndarray:
    """Remove ridge pixels outside the ROI and discard small components."""
    ridge = np.asarray(binary, dtype=bool)
    mask = np.asarray(roi, dtype=bool)
    if ridge.shape != mask.shape:
        raise ValueError("Binary ridge map and ROI must have the same shape")
    return morphology.remove_small_objects(ridge & mask, min_size=min_size)


def safe_feature_mask(roi: np.ndarray, margin: int = 8) -> np.ndarray:
    """Erode an ROI so boundary artifacts cannot become minutiae."""
    mask = np.asarray(roi, dtype=np.uint8)
    if margin <= 0:
        return mask.astype(bool)
    size = 2 * int(margin) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.erode(
        mask,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
