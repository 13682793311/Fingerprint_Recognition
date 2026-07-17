from pathlib import Path
import tempfile
import unittest

from fingerprint.database import FingerprintDatabase
from fingerprint.extractor import FingerprintTemplate, Minutia
from fingerprint.service import FingerprintService


def make_template(offset=0.0):
    points = (
        Minutia(0.20 + offset, 0.20, 10, "ending"),
        Minutia(0.45 + offset, 0.22, 80, "bifurcation"),
        Minutia(0.30 + offset, 0.55, 145, "ending"),
        Minutia(0.65 + offset, 0.60, 210, "ending"),
    )
    return FingerprintTemplate(500, 400, points)


class FingerprintServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = FingerprintDatabase(Path(self.temp.name) / "fingerprints.db")
        self.templates = {
            "one.tif": make_template(),
            "two.tif": make_template(0.001),
            "three.tif": make_template(0.003),
            "four.tif": make_template(0.004),
            "query.tif": make_template(0.002),
        }
        self.service = FingerprintService(
            self.database, extractor=lambda path: self.templates[str(path)]
        )

    def tearDown(self):
        self.database.close()
        self.temp.cleanup()

    def test_enroll_requires_exactly_two_images(self):
        with self.assertRaisesRegex(ValueError, "two fingerprint images"):
            self.service.enroll("001", "Alice", "right_index", ["one.tif"])

    def test_enroll_stores_two_templates(self):
        self.service.enroll(
            "001", "Alice", "right_index", ["one.tif", "two.tif"]
        )

        stored = self.database.get_templates("001", "right_index")

        self.assertEqual(len(stored), 2)

    def test_enroll_rejects_duplicate_image_paths(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.service.enroll(
                "001", "Alice", "right_index", ["one.tif", "one.tif"]
            )

        self.assertEqual(self.database.get_templates("001", "right_index"), [])

    def test_enroll_is_unchanged_when_second_extraction_fails(self):
        calls = []

        def failing_extractor(path):
            calls.append(str(path))
            if str(path) == "two.tif":
                raise ValueError("second extraction failed")
            return self.templates[str(path)]

        service = FingerprintService(self.database, extractor=failing_extractor)

        with self.assertRaisesRegex(ValueError, "second extraction failed"):
            service.enroll(
                "001", "Alice", "right_index", ["one.tif", "two.tif"]
            )

        self.assertEqual(calls, ["one.tif", "two.tif"])
        self.assertEqual(self.database.get_templates("001", "right_index"), [])

    def test_reenrollment_replaces_existing_two_templates(self):
        self.service.enroll(
            "001", "Alice", "right_index", ["one.tif", "two.tif"]
        )

        self.service.enroll(
            "001", "Alice", "right_index", ["three.tif", "four.tif"]
        )

        stored = self.database.get_templates("001", "right_index")
        self.assertEqual(len(stored), 2)
        self.assertEqual(stored, [self.templates["three.tif"], self.templates["four.tif"]])

    def test_verify_returns_best_enrolled_score(self):
        self.service.enroll(
            "001", "Alice", "right_index", ["one.tif", "two.tif"]
        )

        result = self.service.verify("001", "right_index", "query.tif")

        self.assertTrue(result.accepted)
        self.assertEqual(result.template_count, 2)
        self.assertGreater(result.score, 0.9)

    def test_verify_rejects_missing_enrollment(self):
        with self.assertRaisesRegex(LookupError, "No enrolled fingerprint"):
            self.service.verify("404", "right_index", "query.tif")


if __name__ == "__main__":
    unittest.main()
