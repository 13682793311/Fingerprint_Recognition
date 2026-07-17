"""Small deterministic minutiae matcher with rigid alignment."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .extractor import FingerprintTemplate, Minutia, decode_descriptors

# Calibrated on CrossMatch scans 3-5; scans 6-8 were held out for testing.
DESCRIPTOR_RATIO = 0.75
DEFAULT_THRESHOLD = 0.008



@dataclass(frozen=True)
class MatchResult:
    score: float
    matched_count: int
    rotation: float
    dx: float
    dy: float
    accepted: bool


def _angle_difference(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)

def _ratio_matches(source: np.ndarray, target: np.ndarray) -> set[tuple[int, int]]:
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        np.asarray(source, np.float32), np.asarray(target, np.float32), k=2
    )
    return {
        (pair[0].queryIdx, pair[0].trainIdx)
        for pair in pairs
        if len(pair) == 2
        and pair[0].distance < DESCRIPTOR_RATIO * pair[1].distance
    }


def descriptor_score(reference: np.ndarray, query: np.ndarray) -> float:
    if len(reference) < 2 or len(query) < 2:
        return 0.0
    forward = _ratio_matches(reference, query)
    reverse = _ratio_matches(query, reference)
    mutual_count = sum(
        (query_index, reference_index) in reverse
        for reference_index, query_index in forward
    )
    return mutual_count / min(len(reference), len(query))


def _aligned_pairs(
    reference: tuple[Minutia, ...],
    query: tuple[Minutia, ...],
    rotation: float,
    dx: float,
    dy: float,
    distance_tolerance: float,
    angle_tolerance: float,
) -> int:
    radians = math.radians(rotation)
    cosine, sine = math.cos(radians), math.sin(radians)
    candidates: list[tuple[float, int, int]] = []
    for query_index, query_point in enumerate(query):
        x = cosine * query_point.x - sine * query_point.y + dx
        y = sine * query_point.x + cosine * query_point.y + dy
        angle = (query_point.angle + rotation) % 360.0
        for reference_index, reference_point in enumerate(reference):
            if query_point.kind != reference_point.kind:
                continue
            distance = math.hypot(x - reference_point.x, y - reference_point.y)
            if distance <= distance_tolerance and _angle_difference(
                angle, reference_point.angle
            ) <= angle_tolerance:
                candidates.append((distance, reference_index, query_index))

    used_reference: set[int] = set()
    used_query: set[int] = set()
    for _, reference_index, query_index in sorted(candidates):
        if reference_index in used_reference or query_index in used_query:
            continue
        used_reference.add(reference_index)
        used_query.add(query_index)
    return len(used_reference)


def match_templates(
    reference_template: FingerprintTemplate,
    query_template: FingerprintTemplate,
    threshold: float = DEFAULT_THRESHOLD,
    distance_tolerance: float = 0.035,
    angle_tolerance: float = 25.0,
) -> MatchResult:
    """Align a query template to a reference and return a Dice-style score."""
    if reference_template.descriptor_data and query_template.descriptor_data:
        reference_descriptors = decode_descriptors(
            reference_template.descriptor_data, reference_template.descriptor_count
        )
        query_descriptors = decode_descriptors(
            query_template.descriptor_data, query_template.descriptor_count
        )
        score = descriptor_score(reference_descriptors, query_descriptors)
        matched = round(score * min(len(reference_descriptors), len(query_descriptors)))
        return MatchResult(
            score=score,
            matched_count=matched,
            rotation=0.0, dx=0.0, dy=0.0,
            accepted=score >= threshold,
        )
    reference = tuple(
        sorted(reference_template.minutiae, key=lambda item: item.quality, reverse=True)[:80]
    )
    query = tuple(
        sorted(query_template.minutiae, key=lambda item: item.quality, reverse=True)[:80]
    )
    if not reference or not query:
        return MatchResult(0.0, 0, 0.0, 0.0, 0.0, False)

    best_count = 0
    best_transform = (0.0, 0.0, 0.0)
    for reference_anchor in reference:
        for query_anchor in query:
            if reference_anchor.kind != query_anchor.kind:
                continue
            rotation = (
                reference_anchor.angle - query_anchor.angle + 180.0
            ) % 360.0 - 180.0
            radians = math.radians(rotation)
            cosine, sine = math.cos(radians), math.sin(radians)
            rotated_x = cosine * query_anchor.x - sine * query_anchor.y
            rotated_y = sine * query_anchor.x + cosine * query_anchor.y
            dx = reference_anchor.x - rotated_x
            dy = reference_anchor.y - rotated_y
            count = _aligned_pairs(
                reference,
                query,
                rotation,
                dx,
                dy,
                distance_tolerance,
                angle_tolerance,
            )
            if count > best_count:
                best_count = count
                best_transform = (rotation, dx, dy)

    score = 2.0 * best_count / (len(reference) + len(query))
    rotation, dx, dy = best_transform
    return MatchResult(
        score=score,
        matched_count=best_count,
        rotation=rotation,
        dx=dx,
        dy=dy,
        accepted=best_count > 0 and score >= threshold,
    )
