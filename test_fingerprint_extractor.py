import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from fingerprint.extractor import (
    FingerprintTemplate,
    Minutia,
    decode_descriptors,
    encode_descriptors,
    extract_minutiae_from_skeleton,
    extract_template,
    filter_minutiae,
    read_image,
)


class FingerprintExtractorTests(unittest.TestCase):
    def test_template_json_round_trip(self):
        template = FingerprintTemplate(
            width=500,
            height=400,
            minutiae=(Minutia(0.25, 0.5, 90.0, "ending", 0.8),),
            source="sample.tif",
        )

        restored = FingerprintTemplate.from_json(template.to_json())

        self.assertEqual(restored, template)
        self.assertEqual(json.loads(template.to_json())["version"], 1)

    def test_descriptor_encoding_round_trip(self):
        descriptors = np.arange(24, dtype=np.float32).reshape(3, 8)

        restored = decode_descriptors(encode_descriptors(descriptors), 3)

        np.testing.assert_allclose(restored, descriptors)

    def test_filter_removes_border_points_and_merges_duplicates(self):
        points = [
            Minutia(0.01, 0.5, 0.0, "ending", 1.0),
            Minutia(0.50, 0.50, 10.0, "ending", 0.6),
            Minutia(0.51, 0.50, 12.0, "ending", 0.9),
            Minutia(0.75, 0.75, 30.0, "bifurcation", 0.7),
        ]

        filtered = filter_minutiae(points, border=0.04, merge_distance=0.03)

        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[0].quality, 0.9)
        self.assertEqual(filtered[1].kind, "bifurcation")

    def test_read_image_supports_unicode_tiff_path(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "\u6307\u7eb9\u6837\u672c.tif")
            ok, encoded = cv2.imencode(".tif", image)
            self.assertTrue(ok)
            with open(path, "wb") as output:
                output.write(encoded.tobytes())
            loaded = read_image(path, grayscale=True)

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (8, 8))

    def test_extracts_two_endings_from_straight_skeleton_ridge(self):
        skeleton = np.zeros((40, 40), dtype=np.uint8)
        skeleton[10:30, 20] = 1

        points = extract_minutiae_from_skeleton(skeleton)

        endings = [point for point in points if point.kind == "ending"]
        self.assertEqual(len(endings), 2)

    def test_minutiae_extraction_respects_valid_mask(self):
        skeleton = np.zeros((40, 40), dtype=np.uint8)
        skeleton[10:30, 20] = 1
        valid = np.zeros((40, 40), dtype=bool)

        points = extract_minutiae_from_skeleton(
            skeleton, valid_mask=valid
        )

        self.assertEqual(points, ())

    def test_blank_image_produces_empty_template(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "blank.tif")
            cv2.imwrite(path, np.full((160, 200), 255, dtype=np.uint8))

            template = extract_template(path)

        self.assertEqual(template.minutiae, ())
        self.assertEqual(template.descriptor_count, 0)


if __name__ == "__main__":
    unittest.main()
