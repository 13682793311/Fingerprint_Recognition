import unittest

import cv2
import numpy as np

from fingerprint.roi import (
    clean_ridge_map,
    estimate_fingerprint_roi,
    safe_feature_mask,
)


def synthetic_fingerprint(center):
    image = np.full((160, 200), 255, dtype=np.uint8)
    yy, xx = np.indices(image.shape)
    ellipse = ((xx - center[0]) / 48.0) ** 2 + ((yy - center[1]) / 62.0) ** 2 <= 1.0
    ridges = 75 + 55 * np.sin((xx + 0.22 * yy) * np.pi / 5.0)
    image[ellipse] = np.clip(ridges[ellipse], 0, 255).astype(np.uint8)
    return image, ellipse


class FingerprintRoiTests(unittest.TestCase):
    def test_roi_follows_shifted_fingerprint_texture(self):
        image, expected = synthetic_fingerprint((142, 82))

        mask = estimate_fingerprint_roi(image)

        self.assertGreater(
            np.count_nonzero(mask & expected) / np.count_nonzero(expected), 0.80
        )
        self.assertLess(
            np.count_nonzero(mask & ~expected) / np.count_nonzero(~expected), 0.08
        )
        self.assertGreater(np.nonzero(mask)[1].mean(), 120)

    def test_flat_image_has_no_fingerprint_roi(self):
        mask = estimate_fingerprint_roi(np.full((160, 200), 255, dtype=np.uint8))

        self.assertFalse(mask.any())

    def test_clean_ridge_map_removes_pixels_outside_roi(self):
        roi = np.zeros((80, 80), dtype=bool)
        roi[15:65, 20:60] = True
        binary = np.zeros((80, 80), dtype=bool)
        binary[20:60, 30:50] = True
        binary[2:6, 2:6] = True

        cleaned = clean_ridge_map(binary, roi, min_size=20)

        self.assertTrue(cleaned[30, 40])
        self.assertFalse(cleaned[3, 3])
        self.assertFalse(cleaned[~roi].any())

    def test_safe_feature_mask_excludes_roi_boundary(self):
        roi = np.zeros((80, 80), dtype=np.uint8)
        cv2.ellipse(roi, (40, 40), (25, 30), 0, 0, 360, 1, -1)
        roi = roi.astype(bool)

        safe = safe_feature_mask(roi, margin=6)

        self.assertTrue(safe[40, 40])
        self.assertFalse(safe[40, 16])
        self.assertLess(np.count_nonzero(safe), np.count_nonzero(roi))

    def test_safe_feature_mask_excludes_image_edge(self):
        roi = np.zeros((80, 80), dtype=bool)
        roi[10:70, :50] = True

        safe = safe_feature_mask(roi, margin=6)

        self.assertFalse(safe[:, :6].any())


if __name__ == "__main__":
    unittest.main()
