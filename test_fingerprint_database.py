import os
import tempfile
import unittest

from fingerprint.database import FingerprintDatabase
from fingerprint.extractor import FingerprintTemplate, Minutia


class FingerprintDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database = FingerprintDatabase(os.path.join(self.directory.name, "fingerprints.db"))
        self.template = FingerprintTemplate(
            500, 400, (Minutia(0.4, 0.5, 90, "ending", 0.8),)
        )

    def tearDown(self):
        self.database.close()
        self.directory.cleanup()

    def test_enrolls_and_loads_two_templates_for_a_finger(self):
        self.database.enroll("001", "Alice", "right_index", self.template, "001.tif")
        self.database.enroll("001", "Alice", "right_index", self.template, "002.tif")

        loaded = self.database.get_templates("001", "right_index")

        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0], self.template)

    def test_reenrolling_same_source_does_not_duplicate_template(self):
        self.database.enroll("001", "Alice", "right_index", self.template, "001.tif")
        self.database.enroll("001", "Alice", "right_index", self.template, "001.tif")

        self.assertEqual(len(self.database.get_templates("001", "right_index")), 1)

    def test_lists_and_deletes_enrollment(self):
        self.database.enroll("001", "Alice", "right_index", self.template, "001.tif")

        records = self.database.list_enrollments()
        deleted = self.database.delete_finger("001", "right_index")

        self.assertEqual(records[0].template_count, 1)
        self.assertEqual(records[0].name, "Alice")
        self.assertEqual(deleted, 1)
        self.assertEqual(self.database.list_enrollments(), [])


if __name__ == "__main__":
    unittest.main()
