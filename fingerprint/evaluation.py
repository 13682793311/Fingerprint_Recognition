"""Reproducible calibration and held-out evaluation for fingerprint matching."""

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from typing import Callable, Iterable, Mapping

from .dataset import discover_dataset
from .extractor import FingerprintTemplate, extract_template
from .matcher import match_templates


@dataclass(frozen=True)
class EvaluationReport:
    threshold: float
    calibration_far: float
    calibration_frr: float
    eer_threshold: float
    eer_far: float
    eer_frr: float
    test_far: float
    test_frr: float
    calibration_genuine_count: int
    calibration_impostor_count: int
    test_genuine_count: int
    test_impostor_count: int
    identity_count: int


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
        key=lambda value: abs(
            error_rates(genuine, impostor, value)[0]
            - error_rates(genuine, impostor, value)[1]
        ),
    )
    far, frr = error_rates(genuine, impostor, threshold)
    return threshold, far, frr


def _best_score(references, query, matcher) -> float:
    return max(float(matcher(reference, query).score) for reference in references)


def _scores_for_scans(
    template_groups: Mapping[tuple[str, str], Mapping[int, object]],
    query_scans: Iterable[int],
    matcher,
) -> tuple[list[float], list[float], int]:
    enrolled = {
        key: (templates[1], templates[2])
        for key, templates in template_groups.items()
        if 1 in templates and 2 in templates
    }
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    for true_key, templates in template_groups.items():
        if true_key not in enrolled:
            continue
        for scan in query_scans:
            query = templates.get(scan)
            if query is None:
                continue
            genuine_scores.append(_best_score(enrolled[true_key], query, matcher))
            for claimed_key, references in enrolled.items():
                if claimed_key != true_key:
                    impostor_scores.append(_best_score(references, query, matcher))
    return genuine_scores, impostor_scores, len(enrolled)


def evaluate_template_groups(
    template_groups: Mapping[tuple[str, str], Mapping[int, object]],
    max_far: float = 0.05,
    matcher=match_templates,
) -> EvaluationReport:
    if not 0.0 <= max_far <= 1.0:
        raise ValueError("max_far must be between 0 and 1")
    calibration_genuine, calibration_impostor, identity_count = _scores_for_scans(
        template_groups, range(3, 6), matcher
    )
    threshold = select_threshold(
        calibration_genuine, calibration_impostor, max_far=max_far
    )
    calibration_far, calibration_frr = error_rates(
        calibration_genuine, calibration_impostor, threshold
    )
    eer_threshold, eer_far, eer_frr = equal_error_threshold(
        calibration_genuine, calibration_impostor
    )
    test_genuine, test_impostor, _ = _scores_for_scans(
        template_groups, range(6, 9), matcher
    )
    if not test_genuine or not test_impostor:
        raise ValueError("Held-out scans 6-8 are required for evaluation")
    test_far, test_frr = error_rates(test_genuine, test_impostor, threshold)
    return EvaluationReport(
        threshold=threshold,
        calibration_far=calibration_far,
        calibration_frr=calibration_frr,
        eer_threshold=eer_threshold,
        eer_far=eer_far,
        eer_frr=eer_frr,
        test_far=test_far,
        test_frr=test_frr,
        calibration_genuine_count=len(calibration_genuine),
        calibration_impostor_count=len(calibration_impostor),
        test_genuine_count=len(test_genuine),
        test_impostor_count=len(test_impostor),
        identity_count=identity_count,
    )


def load_cached_template(
    image_path: str | Path,
    cache_dir: str | Path,
    extractor: Callable[[str | Path], FingerprintTemplate] = extract_template,
) -> FingerprintTemplate:
    path = Path(image_path)
    stat = path.stat()
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    fingerprint = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    cache_path = cache_root / f"{sha256(fingerprint.encode('utf-8')).hexdigest()}.json"
    if cache_path.is_file():
        try:
            return FingerprintTemplate.from_json(cache_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            pass
    template = extractor(path)
    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(template.to_json(), encoding="utf-8")
    temporary_path.replace(cache_path)
    return template


def load_dataset_templates(
    dataset_root: str | Path,
    cache_dir: str | Path,
    extractor: Callable[[str | Path], FingerprintTemplate] = extract_template,
    progress: Callable[[int, int, Path], None] | None = None,
) -> dict[tuple[str, str], dict[int, FingerprintTemplate]]:
    dataset_path = Path(dataset_root).resolve()
    cache_path = Path(cache_dir).resolve()
    if cache_path == dataset_path or dataset_path in cache_path.parents:
        raise ValueError("Template cache must be outside the dataset directory")
    discovered = discover_dataset(dataset_path)
    samples = [sample for group in discovered.values() for sample in group]
    templates: dict[tuple[str, str], dict[int, FingerprintTemplate]] = {}
    total = len(samples)
    for index, sample in enumerate(samples, start=1):
        templates.setdefault((sample.person_id, sample.finger_id), {})[
            sample.scan
        ] = load_cached_template(sample.path, cache_path, extractor)
        if progress is not None:
            progress(index, total, sample.path)
    return templates


def evaluate_dataset(
    dataset_root: str | Path,
    cache_dir: str | Path = ".fingerprint_cache",
    max_far: float = 0.05,
    progress: Callable[[int, int, Path], None] | None = None,
) -> EvaluationReport:
    template_groups = load_dataset_templates(
        dataset_root, cache_dir, progress=progress
    )
    return evaluate_template_groups(template_groups, max_far=max_far)
