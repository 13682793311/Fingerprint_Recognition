import unittest

import cv2
import numpy as np

from fingerprint.roi import estimate_fingerprint_roi, safe_feature_mask
from pre_process import feature_detect, process
from test_fingerprint_roi import synthetic_fingerprint


class PreProcessRoiTests(unittest.TestCase):
    def test_process_keeps_api_and_removes_skeleton_outside_roi(self):
        gray, _ = synthetic_fingerprint((132, 82))
        image = np.repeat(gray[:, :, None], 3, axis=2)

        outputs = process(image)

        self.assertEqual(len(outputs), 6)
        skeleton = outputs[2][:, :, 0] < 128
        resized_gray = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
        processing_roi = safe_feature_mask(
            estimate_fingerprint_roi(resized_gray), margin=4
        )
        processing_roi_2x = np.repeat(
            np.repeat(processing_roi, 2, axis=0), 2, axis=1
        )
        self.assertFalse(skeleton[~processing_roi_2x].any())

    def test_feature_detection_respects_valid_mask(self):
        skeleton = np.full((40, 40), 255.0)
        skeleton[20, 10:14] = 0.0
        valid = np.zeros((40, 40), dtype=bool)

        _, _, endings, branches = feature_detect(
            skeleton, valid_mask=valid
        )

        self.assertEqual(len(endings), 0)
        self.assertEqual(len(branches), 0)

    def test_skeleton_resize_does_not_create_dark_pixels(self):
        skeleton = np.full((40, 40), 255, dtype=np.uint8)
        skeleton[20, 19] = 0
        skeleton[21, 19:21] = 0

        raw, feature, _, _ = feature_detect(
            skeleton, valid_mask=np.zeros((40, 40), dtype=bool)
        )

        expected = np.repeat(
            np.repeat(skeleton < 128, 2, axis=0), 2, axis=1
        )
        actual = raw[:, :, 0] < 128
        self.assertFalse(actual[~expected].any())
        feature_ridges = feature[:, :, 0] < 128
        self.assertFalse(feature_ridges[~expected].any())


if __name__ == "__main__":
    unittest.main()
