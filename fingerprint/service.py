"""Application use cases for local fingerprint enrollment and verification."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Iterable

from .database import FingerprintDatabase
from .extractor import FingerprintTemplate, extract_template
from .matcher import DEFAULT_THRESHOLD, match_templates


@dataclass(frozen=True)
class VerificationResult:
    score: float
    accepted: bool
    matched_count: int
    template_count: int
    threshold: float


class FingerprintService:
    def __init__(
        self,
        database: FingerprintDatabase,
        extractor: Callable[[str | Path], FingerprintTemplate] = extract_template,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.database = database
        self.extractor = extractor
        self.threshold = threshold

    def enroll(
        self,
        person_id: str,
        name: str,
        finger_id: str,
        image_paths: Iterable[str | Path],
    ) -> None:
        paths = tuple(image_paths)
        if len(paths) != 2:
            raise ValueError("Enrollment requires exactly two fingerprint images")
        normalized_paths = {
            os.path.normcase(os.path.abspath(os.fspath(path))) for path in paths
        }
        if len(normalized_paths) != 2:
            raise ValueError("Enrollment requires two distinct fingerprint images")
        templates = tuple(self.extractor(path) for path in paths)
        self.database.replace_finger_templates(
            person_id,
            name,
            finger_id,
            tuple(zip(templates, (str(path) for path in paths))),
        )

    def verify(
        self, person_id: str, finger_id: str, query_path: str | Path
    ) -> VerificationResult:
        references = self.database.get_templates(person_id, finger_id)
        if not references:
            raise LookupError("No enrolled fingerprint for this person and finger")
        query = self.extractor(query_path)
        best = max(
            (
                match_templates(reference, query, self.threshold)
                for reference in references
            ),
            key=lambda result: result.score,
        )
        return VerificationResult(
            score=best.score,
            accepted=best.accepted,
            matched_count=best.matched_count,
            template_count=len(references),
            threshold=self.threshold,
        )

    def list_enrollments(self):
        return self.database.list_enrollments()

    def delete_finger(self, person_id: str, finger_id: str) -> int:
        return self.database.delete_finger(person_id, finger_id)
