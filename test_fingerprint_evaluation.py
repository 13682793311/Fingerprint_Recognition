from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from fingerprint.evaluation import (
    error_rates,
    evaluate_template_groups,
    load_cached_template,
    select_threshold,
)
from fingerprint.extractor import FingerprintTemplate


class EvaluationTests(unittest.TestCase):
    def test_error_rates_use_accept_when_score_reaches_threshold(self):
        far, frr = error_rates([0.8, 0.9], [0.1, 0.2], 0.2)

        self.assertEqual(far, 0.5)
        self.assertEqual(frr, 0.0)

    def test_selects_lowest_frr_threshold_within_far_target(self):
        threshold = select_threshold([0.8, 0.9], [0.1, 0.2], max_far=0.0)
        far, frr = error_rates([0.8, 0.9], [0.1, 0.2], threshold)

        self.assertGreater(threshold, 0.2)
        self.assertEqual((far, frr), (0.0, 0.0))

    def test_evaluates_calibration_and_held_out_template_groups(self):
        groups = {
            ("001", "1"): {
                scan: ("001", scan) for scan in range(1, 9)
            },
            ("002", "1"): {
                scan: ("002", scan) for scan in range(1, 9)
            },
        }

        def matcher(reference, query):
            score = 0.9 if reference[0] == query[0] else 0.1
            return SimpleNamespace(score=score)

        report = evaluate_template_groups(groups, max_far=0.0, matcher=matcher)

        self.assertGreater(report.threshold, 0.1)
        self.assertEqual(report.calibration_far, 0.0)
        self.assertEqual(report.calibration_frr, 0.0)
        self.assertEqual(report.test_far, 0.0)
        self.assertEqual(report.test_frr, 0.0)
        self.assertEqual(report.calibration_genuine_count, 6)
        self.assertEqual(report.calibration_impostor_count, 6)
        self.assertEqual(report.test_genuine_count, 6)
        self.assertEqual(report.test_impostor_count, 6)

    def test_cached_template_is_reused_without_reextracting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "dataset" / "001_1_1.tif"
            image_path.parent.mkdir()
            image_path.write_bytes(b"not-an-image")
            cache_dir = root / "cache"
            expected = FingerprintTemplate(10, 10, ())
            calls = []

            def extractor(path):
                calls.append(Path(path))
                return expected

            first = load_cached_template(image_path, cache_dir, extractor)
            second = load_cached_template(image_path, cache_dir, extractor)

            self.assertEqual(first, expected)
            self.assertEqual(second, expected)
            self.assertEqual(calls, [image_path])

if __name__ == "__main__":
    unittest.main()
