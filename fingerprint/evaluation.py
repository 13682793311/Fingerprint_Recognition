"""Score calibration helpers for fingerprint verification."""

import math
from typing import Iterable


def error_rates(
    genuine_scores: Iterable[float], impostor_scores: Iterable[float], threshold: float
) -> tuple[float, float]:
    genuine = tuple(genuine_scores)
    impostor = tuple(impostor_scores)
    far = sum(score >= threshold for score in impostor) / max(1, len(impostor))
    frr = sum(score < threshold for score in genuine) / max(1, len(genuine))
    return far, frr


def select_threshold(
    genuine_scores: Iterable[float],
    impostor_scores: Iterable[float],
    max_far: float = 0.001,
) -> float:
    genuine = tuple(genuine_scores)
    impostor = tuple(impostor_scores)
    if not genuine or not impostor:
        raise ValueError("Genuine and impostor scores are required")
    candidates = sorted({math.nextafter(score, math.inf) for score in impostor})
    valid = []
    for threshold in candidates:
        far, frr = error_rates(genuine, impostor, threshold)
        if far <= max_far:
            valid.append((frr, threshold))
    if not valid:
        return math.nextafter(max(impostor), math.inf)
    return min(valid)[1]


def equal_error_threshold(
    genuine_scores: Iterable[float], impostor_scores: Iterable[float]
) -> tuple[float, float, float]:
    genuine = tuple(genuine_scores)
    impostor = tuple(impostor_scores)
    candidates = sorted(set(genuine + impostor))
    threshold = min(
        candidates,
        key=lambda value: abs(error_rates(genuine, impostor, value)[0] - error_rates(genuine, impostor, value)[1]),
    )
    far, frr = error_rates(genuine, impostor, threshold)
    return threshold, far, frr
