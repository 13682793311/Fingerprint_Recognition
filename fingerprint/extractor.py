"""Fingerprint image loading and serializable minutiae templates."""

import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable
import zlib

import cv2
import numpy as np
from skimage import morphology

from .roi import clean_ridge_map, estimate_fingerprint_roi, safe_feature_mask


@dataclass(frozen=True)
class Minutia:
    x: float
    y: float
    angle: float
    kind: str
    quality: float = 1.0


@dataclass(frozen=True)
class FingerprintTemplate:
    width: int
    height: int
    minutiae: tuple[Minutia, ...]
    source: str = ""
    descriptor_data: str = ""
    descriptor_count: int = 0

    def to_json(self) -> str:
        payload = {
            "version": 1,
            "width": self.width,
            "height": self.height,
            "source": self.source,
            "minutiae": [asdict(point) for point in self.minutiae],
            "descriptor_data": self.descriptor_data,
            "descriptor_count": self.descriptor_count,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, value: str) -> "FingerprintTemplate":
        payload = json.loads(value)
        if payload.get("version") != 1:
            raise ValueError("Unsupported fingerprint template version")
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            source=str(payload.get("source", "")),
            minutiae=tuple(Minutia(**point) for point in payload["minutiae"]),
            descriptor_data=str(payload.get("descriptor_data", "")),
            descriptor_count=int(payload.get("descriptor_count", 0)),
        )


def read_image(path: str | Path, grayscale: bool = False) -> np.ndarray | None:
    """Read an image from a Unicode path using OpenCV's memory decoder."""
    encoded = np.fromfile(str(path), dtype=np.uint8)
    if encoded.size == 0:
        return None
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    return cv2.imdecode(encoded, mode)


def encode_descriptors(descriptors: np.ndarray | None) -> str:
    if descriptors is None or descriptors.size == 0:
        return ""
    data = np.asarray(descriptors, dtype=np.float32).tobytes()
    return base64.b64encode(zlib.compress(data)).decode("ascii")


def decode_descriptors(value: str, count: int) -> np.ndarray:
    if not value or count <= 0:
        return np.empty((0, 0), dtype=np.float32)
    data = zlib.decompress(base64.b64decode(value))
    values = np.frombuffer(data, dtype=np.float32)
    if values.size % count:
        raise ValueError("Invalid descriptor payload")
    return values.reshape(count, values.size // count).copy()


def filter_minutiae(
    points: Iterable[Minutia], border: float = 0.04, merge_distance: float = 0.025
) -> tuple[Minutia, ...]:
    """Remove edge artifacts and retain the best point in each local cluster."""
    usable = [
        point
        for point in points
        if border <= point.x <= 1.0 - border and border <= point.y <= 1.0 - border
    ]
    selected: list[Minutia] = []
    for point in sorted(usable, key=lambda item: item.quality, reverse=True):
        duplicate = any(
            point.kind == kept.kind
            and math.hypot(point.x - kept.x, point.y - kept.y) < merge_distance
            for kept in selected
        )
        if not duplicate:
            selected.append(point)
    return tuple(selected)
def extract_minutiae_from_skeleton(
    skeleton: np.ndarray, valid_mask: np.ndarray | None = None
) -> tuple[Minutia, ...]:
    """Extract endings and bifurcations with the crossing-number rule."""
    ridge = (skeleton > 0).astype(np.uint8)
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid is not None and valid.shape != ridge.shape:
        raise ValueError("Skeleton and valid mask must have the same shape")
    height, width = ridge.shape
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    points: list[Minutia] = []
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if not ridge[y, x]:
                continue
            if valid is not None and not valid[y, x]:
                continue
            neighbors = [int(ridge[y + dy, x + dx]) for dy, dx in offsets]
            crossing = sum(abs(neighbors[i] - neighbors[(i + 1) % 8]) for i in range(8)) // 2
            if crossing not in {1, 3}:
                continue
            active = [offsets[i] for i, value in enumerate(neighbors) if value]
            angle = math.degrees(math.atan2(active[0][0], active[0][1])) % 360 if active else 0.0
            local = ridge[max(0, y - 5):y + 6, max(0, x - 5):x + 6]
            points.append(Minutia(
                x / max(1, width - 1), y / max(1, height - 1), angle,
                "ending" if crossing == 1 else "bifurcation",
                min(1.0, 0.5 + float(local.mean())),
            ))
    return filter_minutiae(points)


def extract_template(path: str | Path, max_dimension: int = 480) -> FingerprintTemplate:
    """Build a normalized minutiae template from a local fingerprint image."""
    image = read_image(path, grayscale=True)
    if image is None:
        raise ValueError(f"Unable to read fingerprint image: {path}")
    original_height, original_width = image.shape
    scale = min(1.0, max_dimension / max(image.shape))
    if scale < 1.0:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    enhanced = cv2.createCLAHE(2.0, (8, 8)).apply(image)
    roi = estimate_fingerprint_roi(enhanced)
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 17, 4)
    processing_margin = max(4, round(min(image.shape) * 0.01))
    processing_roi = safe_feature_mask(roi, margin=processing_margin)
    cleaned = clean_ridge_map(binary > 0, processing_roi, min_size=12)
    skeleton = morphology.skeletonize(cleaned)
    feature_margin = max(4, round(min(image.shape) * 0.02))
    valid_mask = safe_feature_mask(roi, margin=feature_margin)
    sift_mask = roi.astype(np.uint8) * 255
    _, descriptors = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.02).detectAndCompute(enhanced, sift_mask)
    descriptor_count = 0 if descriptors is None else len(descriptors)
    return FingerprintTemplate(
        width=original_width,
        height=original_height,
        minutiae=extract_minutiae_from_skeleton(
            skeleton, valid_mask=valid_mask
        ),
        source=str(path),
        descriptor_data=encode_descriptors(descriptors),
        descriptor_count=descriptor_count,
    )
