import os
import tempfile
import unittest

from fingerprint.dataset import discover_dataset, parse_crossmatch_filename, split_samples


class CrossMatchDatasetTests(unittest.TestCase):
    def test_parses_person_finger_and_scan(self):
        sample = parse_crossmatch_filename("001_003_008.tif")

        self.assertEqual((sample.person_id, sample.finger_id, sample.scan), ("001", "003", 8))

    def test_rejects_unrelated_filename(self):
        with self.assertRaises(ValueError):
            parse_crossmatch_filename("notes.txt")

    def test_groups_identity_and_splits_scans_deterministically(self):
        with tempfile.TemporaryDirectory() as directory:
            for scan in range(1, 9):
                open(os.path.join(directory, f"001_003_{scan:03d}.tif"), "wb").close()
            open(os.path.join(directory, "001_004_001.tif"), "wb").close()

            groups = discover_dataset(directory)
            split = split_samples(groups[("001", "003")])

        self.assertEqual(len(groups), 2)
        self.assertEqual([item.scan for item in split.enrollment], [1, 2])
        self.assertEqual([item.scan for item in split.calibration], [3, 4, 5])
        self.assertEqual([item.scan for item in split.test], [6, 7, 8])


if __name__ == "__main__":
    unittest.main()
