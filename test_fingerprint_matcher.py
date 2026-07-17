import math
import unittest
import numpy as np


from fingerprint.extractor import FingerprintTemplate, Minutia
from fingerprint.matcher import (
    DEFAULT_THRESHOLD,
    DESCRIPTOR_RATIO,
    descriptor_score,
    match_templates,
)


def template(points):
    return FingerprintTemplate(500, 400, tuple(points))


def transformed(points, degrees, dx, dy):
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return [
        Minutia(
            cosine * point.x - sine * point.y + dx,
            sine * point.x + cosine * point.y + dy,
            (point.angle + degrees) % 360,
            point.kind,
            point.quality,
        )
        for point in points
    ]


class FingerprintMatcherTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            Minutia(0.20, 0.20, 10, "ending"),
            Minutia(0.45, 0.22, 80, "bifurcation"),
            Minutia(0.30, 0.55, 145, "ending"),
            Minutia(0.65, 0.60, 210, "ending"),
        ]

    def test_matches_rotated_and_translated_template(self):
        query = transformed(self.points, 12, 0.08, -0.04)

        result = match_templates(template(self.points), template(query), threshold=0.75)

        self.assertTrue(result.accepted)
        self.assertEqual(result.matched_count, 4)
        self.assertAlmostEqual(result.score, 1.0)

    def test_empty_templates_score_zero(self):
        result = match_templates(template([]), template([]), threshold=0.1)

        self.assertEqual(result.score, 0.0)
        self.assertFalse(result.accepted)

    def test_each_minutia_is_matched_at_most_once(self):
        reference = template([Minutia(0.5, 0.5, 0, "ending")])
        query = template([
            Minutia(0.5, 0.5, 0, "ending"),
            Minutia(0.505, 0.5, 0, "ending"),
        ])

        result = match_templates(reference, query, threshold=0.5)

        self.assertEqual(result.matched_count, 1)
        self.assertAlmostEqual(result.score, 2 / 3)

    def test_descriptor_score_separates_similar_and_unrelated_features(self):
        reference = np.eye(4, dtype=np.float32)
        similar = reference + 0.001
        unrelated = np.full((4, 4), 0.5, dtype=np.float32)

        genuine = descriptor_score(reference, similar)
        impostor = descriptor_score(reference, unrelated)

        self.assertGreater(genuine, 0.9)
        self.assertEqual(impostor, 0.0)


    def test_descriptor_score_pairs_each_descriptor_at_most_once(self):
        reference = np.array(
            [[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [1.01, 1.0]],
            dtype=np.float32,
        )
        query = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

        score = descriptor_score(reference, query)

        self.assertAlmostEqual(score, 1.0)

    def test_crossmatch_calibration_constants(self):
        self.assertEqual(DESCRIPTOR_RATIO, 0.75)
        self.assertEqual(DEFAULT_THRESHOLD, 0.008)

if __name__ == "__main__":
    unittest.main()
