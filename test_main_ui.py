import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtWidgets import QApplication

from main import Ui_MainWindow


class MainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Ui_MainWindow()

    def tearDown(self):
        self.window.close()

    def test_np2str_preserves_rows_and_count(self):
        count, text = self.window.np2str(np.array([[1, 2, 45], [3, 4, 90]]))

        self.assertEqual(count, "2")
        self.assertEqual(text, "1 2 45 \n3 4 90 \n")

    def test_dashboard_exposes_three_images_and_read_only_results(self):
        self.assertEqual(self.window.windowTitle(), "\u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1\u7cfb\u7edf")
        self.assertEqual(
            [
                self.window.raw_img.objectName(),
                self.window.ske_img.objectName(),
                self.window.fea_img.objectName(),
            ],
            ["rawImage", "skeletonImage", "featureImage"],
        )
        self.assertTrue(self.window.textbox1.isReadOnly())
        self.assertTrue(self.window.textbox2.isReadOnly())
        self.assertGreaterEqual(self.window.minimumWidth(), 1060)
        self.assertGreaterEqual(self.window.minimumHeight(), 680)

    def test_window_exposes_four_modes(self):
        self.assertEqual(
            set(self.window.mode_buttons),
            {"analysis", "enroll", "verify", "records"},
        )
        self.assertEqual(self.window.content_stack.count(), 4)

    def test_switch_mode_changes_content_without_replacing_header(self):
        header = self.window.header

        self.window.switch_mode("verify")

        self.assertIs(self.window.header, header)
        self.assertIs(
            self.window.content_stack.currentWidget(), self.window.verify_page
        )

    def test_read_image_supports_unicode_path(self):
        image = self.window.read_image(os.path.abspath(os.path.join("img", "fp.bmp")))

        self.assertIsNotNone(image)
        self.assertEqual(image.ndim, 3)

    def test_write_image_supports_unicode_path(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        path = os.path.abspath(os.path.join("tmp", "测试写入.bmp"))
        try:
            self.assertTrue(self.window.write_image(path, image))
            self.assertTrue(os.path.exists(path))
            self.assertIsNotNone(self.window.read_image(path))
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_labels_match_their_parent_surfaces(self):
        stylesheet = self.window.styleSheet()

        self.assertIn(
            "QLabel#pageTitle, QLabel#subtitle, QLabel#cardTitle",
            stylesheet,
        )
        self.assertIn("QLabel#sectionTitle, QLabel#footerNote", stylesheet)

    @patch("main.process")
    @patch("main.QFileDialog.getOpenFileName", return_value=("", ""))
    def test_cancel_file_dialog_does_not_process(self, _dialog, mocked_process):
        self.window.open_img_extract()

        mocked_process.assert_not_called()

    @patch("main.process")
    @patch("main.Ui_MainWindow.read_image")
    @patch("main.QFileDialog.getOpenFileName")
    def test_selected_absolute_path_is_read(self, dialog, read_image, mocked_process):
        path = os.path.abspath(os.path.join("img", "fp.bmp"))
        dialog.return_value = (path, "Bitmap (*.bmp)")
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        skeleton = np.zeros((10, 10), dtype=np.uint8)
        feature = np.zeros((10, 10, 3), dtype=np.uint8)
        points = np.empty((0, 3), dtype=int)
        read_image.return_value = image
        mocked_process.return_value = (
            image,
            skeleton,
            skeleton,
            feature,
            points,
            points,
        )

        self.window.open_img_extract()

        read_image.assert_called_once_with(path)


if __name__ == "__main__":
    unittest.main()
