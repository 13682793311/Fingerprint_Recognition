import os
import sys

import cv2
import numpy as np
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QComboBox,
    QGridLayout,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fingerprint.database import FingerprintDatabase
from fingerprint.service import FingerprintService
from pre_process import process


class Ui_MainWindow(QtWidgets.QWidget):
    IMAGE_FILTER = (
        "\u56fe\u50cf\u6587\u4ef6 (*.bmp *.png *.jpg *.jpeg *.tif *.tiff);;"
        "\u6240\u6709\u6587\u4ef6 (*)"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self._database = None
        self._service = None
        self.enrollment_paths = [None, None]
        self.verification_path = None
        self.resize(1280, 760)
        self.setMinimumSize(1060, 680)
        self.setWindowTitle("\u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1\u7cfb\u7edf")
        self.setWindowIcon(QIcon(os.path.join(self.base_dir, "img", "icon.jpg")))
        self.set_ui()
        self.apply_styles()

    def set_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(14)

        self.header = QFrame()
        self.header.setObjectName("header")
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(20, 16, 18, 16)
        header_layout.setSpacing(14)

        brand = QLabel("F")
        brand.setObjectName("brandMark")
        brand.setAlignment(Qt.AlignCenter)
        brand.setFixedSize(42, 42)

        title_group = QVBoxLayout()
        title_group.setSpacing(2)
        title = QLabel("\u6307\u7eb9\u7279\u5f81\u5206\u6790")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Fingerprint Feature Analysis")
        subtitle.setObjectName("subtitle")
        title_group.addWidget(title)
        title_group.addWidget(subtitle)

        self.status_label = QLabel("\u7b49\u5f85\u9009\u62e9\u56fe\u50cf")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)

        self.select_button = QPushButton("\u9009\u62e9\u6307\u7eb9\u56fe\u50cf")
        self.select_button.setCursor(Qt.PointingHandCursor)
        self.select_button.setMinimumHeight(42)
        self.select_button.clicked.connect(self.open_img_extract)

        header_layout.addWidget(brand)
        header_layout.addLayout(title_group)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)
        header_layout.addWidget(self.select_button)
        root.addWidget(self.header)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        self.mode_buttons = {}
        for key, label in (
            ("analysis", "\u7279\u5f81\u5206\u6790"),
            ("enroll", "\u6307\u7eb9\u767b\u8bb0"),
            ("verify", "\u8eab\u4efd\u9a8c\u8bc1"),
            ("records", "\u8bb0\u5f55\u7ba1\u7406"),
        ):
            button = QPushButton(label)
            button.setObjectName("modeButton")
            button.setCheckable(True)
            button.clicked.connect(
                lambda checked=False, name=key: self.switch_mode(name)
            )
            self.mode_buttons[key] = button
            mode_row.addWidget(button)
        mode_row.addStretch()
        root.addLayout(mode_row)

        self.content_stack = QStackedWidget()
        self.analysis_page = self.create_analysis_page()
        self.enroll_page = self.create_enroll_page()
        self.verify_page = self.create_verify_page()
        self.records_page = self.create_records_page()
        self.pages = {
            "analysis": self.analysis_page,
            "enroll": self.enroll_page,
            "verify": self.verify_page,
            "records": self.records_page,
        }
        for page in self.pages.values():
            self.content_stack.addWidget(page)
        root.addWidget(self.content_stack, 1)

        footer = QLabel("\u56fe\u50cf\u4e0e\u6307\u7eb9\u6570\u636e\u4ec5\u5728\u672c\u5730\u5904\u7406")
        footer.setObjectName("footerNote")
        footer.setAlignment(Qt.AlignRight)
        root.addWidget(footer)
        self.switch_mode("analysis")

    def create_analysis_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        image_heading = QLabel("\u56fe\u50cf\u5904\u7406\u6d41\u7a0b")
        image_heading.setObjectName("sectionTitle")
        layout.addWidget(image_heading)

        image_row = QHBoxLayout()
        image_row.setSpacing(14)
        raw_card, self.raw_img = self.create_image_card(
            "01", "\u539f\u59cb\u56fe\u50cf", "rawImage"
        )
        skeleton_card, self.ske_img = self.create_image_card(
            "02", "\u9aa8\u67b6\u56fe\u50cf", "skeletonImage"
        )
        feature_card, self.fea_img = self.create_image_card(
            "03", "\u7279\u5f81\u56fe\u50cf", "featureImage"
        )
        image_row.addWidget(raw_card, 1)
        image_row.addWidget(skeleton_card, 1)
        image_row.addWidget(feature_card, 1)
        layout.addLayout(image_row, 3)

        result_heading = QLabel("\u7279\u5f81\u63d0\u53d6\u7ed3\u679c")
        result_heading.setObjectName("sectionTitle")
        layout.addWidget(result_heading)

        result_row = QHBoxLayout()
        result_row.setSpacing(14)
        end_card, self.textbox1, self.textbox1_1 = self.create_result_card(
            "\u7ec8\u7ed3\u70b9\u7279\u5f81"
        )
        cross_card, self.textbox2, self.textbox2_1 = self.create_result_card(
            "\u5206\u53c9\u70b9\u7279\u5f81"
        )
        result_row.addWidget(end_card, 1)
        result_row.addWidget(cross_card, 1)
        layout.addLayout(result_row, 2)
        return page

    def create_placeholder_page(self, title, subtitle):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        message = QLabel(subtitle)
        message.setAlignment(Qt.AlignCenter)
        message.setObjectName("placeholderText")
        card_layout.addStretch()
        card_layout.addWidget(message)
        card_layout.addStretch()
        layout.addWidget(heading)
        layout.addWidget(card, 1)
        return page

    def create_records_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        heading = QLabel("\u672c\u5730\u767b\u8bb0\u8bb0\u5f55")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 16, 16, 16)
        card_layout.setSpacing(12)

        toolbar = QHBoxLayout()
        helper = QLabel("\u67e5\u770b\u548c\u5220\u9664\u5df2\u767b\u8bb0\u6307\u7eb9")
        helper.setObjectName("helperText")
        refresh_button = QPushButton("\u5237\u65b0\u8bb0\u5f55")
        refresh_button.clicked.connect(self.refresh_records)
        delete_button = QPushButton("\u5220\u9664\u9009\u4e2d\u8bb0\u5f55")
        delete_button.clicked.connect(self.delete_selected_record)
        toolbar.addWidget(helper)
        toolbar.addStretch()
        toolbar.addWidget(refresh_button)
        toolbar.addWidget(delete_button)
        card_layout.addLayout(toolbar)

        self.records_table = QTableWidget(0, 4)
        self.records_table.setHorizontalHeaderLabels(
            [
                "\u4eba\u5458\u7f16\u53f7",
                "\u59d3\u540d",
                "\u624b\u6307\u7f16\u53f7",
                "\u6a21\u677f\u6570",
            ]
        )
        self.records_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.records_table.setSelectionMode(QTableWidget.SingleSelection)
        self.records_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.records_table.verticalHeader().setVisible(False)
        self.records_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        card_layout.addWidget(self.records_table, 1)
        layout.addWidget(card, 1)
        return page

    def create_finger_combo(self):
        combo = QComboBox()
        for label, value in (
            ("\u53f3\u624b\u62c7\u6307", "right_thumb"),
            ("\u53f3\u624b\u98df\u6307", "right_index"),
            ("\u53f3\u624b\u4e2d\u6307", "right_middle"),
            ("\u53f3\u624b\u65e0\u540d\u6307", "right_ring"),
            ("\u53f3\u624b\u5c0f\u6307", "right_little"),
            ("\u5de6\u624b\u62c7\u6307", "left_thumb"),
            ("\u5de6\u624b\u98df\u6307", "left_index"),
            ("\u5de6\u624b\u4e2d\u6307", "left_middle"),
            ("\u5de6\u624b\u65e0\u540d\u6307", "left_ring"),
            ("\u5de6\u624b\u5c0f\u6307", "left_little"),
        ):
            combo.addItem(label, value)
        return combo

    def create_enroll_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        heading = QLabel("\u767b\u8bb0\u4eba\u5458\u4fe1\u606f")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 18, 18, 18)
        card_layout.setSpacing(14)
        form = QGridLayout()
        self.enroll_person_id = QLineEdit()
        self.enroll_person_id.setPlaceholderText("001")
        self.enroll_name = QLineEdit()
        self.enroll_name.setPlaceholderText("\u59d3\u540d")
        self.enroll_finger_id = self.create_finger_combo()
        for column, (label, widget) in enumerate((
            ("\u4eba\u5458\u7f16\u53f7", self.enroll_person_id),
            ("\u59d3\u540d", self.enroll_name),
            ("\u624b\u6307", self.enroll_finger_id),
        )):
            form.addWidget(QLabel(label), 0, column)
            form.addWidget(widget, 1, column)
        card_layout.addLayout(form)
        path_row = QHBoxLayout()
        self.enrollment_path_labels = []
        for slot in range(2):
            upload = QFrame()
            upload.setObjectName("uploadCard")
            upload_layout = QVBoxLayout(upload)
            path_label = QLabel(
                f"\u767b\u8bb0\u56fe\u50cf {slot + 1}\n\u672a\u9009\u62e9\u6587\u4ef6"
            )
            path_label.setObjectName("uploadText")
            path_label.setAlignment(Qt.AlignCenter)
            button = QPushButton("\u9009\u62e9\u56fe\u50cf")
            button.clicked.connect(
                lambda checked=False, index=slot: self.select_enrollment_image(index)
            )
            upload_layout.addStretch()
            upload_layout.addWidget(path_label)
            upload_layout.addWidget(button)
            upload_layout.addStretch()
            self.enrollment_path_labels.append(path_label)
            path_row.addWidget(upload, 1)
        card_layout.addLayout(path_row, 1)
        action_row = QHBoxLayout()
        self.enroll_status = QLabel(
            "\u8bf7\u9009\u62e9\u540c\u4e00\u624b\u6307\u7684\u4e24\u5f20\u56fe\u50cf"
        )
        self.enroll_status.setObjectName("helperText")
        self.enroll_button = QPushButton("\u4fdd\u5b58\u6307\u7eb9\u767b\u8bb0")
        self.enroll_button.clicked.connect(self.enroll_current_finger)
        action_row.addWidget(self.enroll_status)
        action_row.addStretch()
        action_row.addWidget(self.enroll_button)
        card_layout.addLayout(action_row)
        layout.addWidget(card, 1)
        return page

    def create_verify_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        heading = QLabel("1:1 \u6307\u7eb9\u8eab\u4efd\u9a8c\u8bc1")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 18, 18, 18)
        card_layout.setSpacing(14)
        form = QGridLayout()
        self.verify_person_id = QLineEdit()
        self.verify_person_id.setPlaceholderText("001")
        self.verify_finger_id = self.create_finger_combo()
        form.addWidget(QLabel("\u4eba\u5458\u7f16\u53f7"), 0, 0)
        form.addWidget(QLabel("\u624b\u6307"), 0, 1)
        form.addWidget(self.verify_person_id, 1, 0)
        form.addWidget(self.verify_finger_id, 1, 1)
        card_layout.addLayout(form)
        self.verification_path_label = QLabel(
            "\u5f85\u9a8c\u8bc1\u56fe\u50cf\n\u672a\u9009\u62e9\u6587\u4ef6"
        )
        self.verification_path_label.setObjectName("uploadText")
        self.verification_path_label.setAlignment(Qt.AlignCenter)
        self.verification_path_label.setMinimumHeight(120)
        card_layout.addWidget(self.verification_path_label)
        choose_button = QPushButton("\u9009\u62e9\u5f85\u9a8c\u8bc1\u56fe\u50cf")
        choose_button.clicked.connect(self.select_verification_image)
        card_layout.addWidget(choose_button)
        self.verify_button = QPushButton("\u5f00\u59cb\u8eab\u4efd\u9a8c\u8bc1")
        self.verify_button.clicked.connect(self.verify_current_finger)
        card_layout.addWidget(self.verify_button)
        self.verify_result = QLabel("\u7b49\u5f85\u9a8c\u8bc1")
        self.verify_result.setObjectName("verifyResult")
        self.verify_result.setAlignment(Qt.AlignCenter)
        self.verify_score = QLabel("")
        self.verify_score.setObjectName("helperText")
        self.verify_score.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(self.verify_result)
        card_layout.addWidget(self.verify_score)
        layout.addWidget(card, 1)
        return page
    def switch_mode(self, mode):
        self.content_stack.setCurrentWidget(self.pages[mode])
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        status = {
            "analysis": "\u7b49\u5f85\u9009\u62e9\u56fe\u50cf",
            "enroll": "\u586b\u5199\u767b\u8bb0\u4fe1\u606f",
            "verify": "\u7b49\u5f85\u8eab\u4efd\u9a8c\u8bc1",
            "records": "\u672c\u5730\u767b\u8bb0\u8bb0\u5f55",
        }
        self.status_label.setText(status[mode])
        self.select_button.setVisible(mode == "analysis")
        if mode == "records":
            self.refresh_records()

    def get_service(self):
        if self._service is None:
            database_path = os.path.join(self.base_dir, "data", "fingerprints.db")
            self._database = FingerprintDatabase(database_path)
            self._service = FingerprintService(self._database)
        return self._service

    def select_enrollment_image(self, slot):
        path, _ = QFileDialog.getOpenFileName(
            self, "\u9009\u62e9\u767b\u8bb0\u6307\u7eb9\u56fe\u50cf", "", self.IMAGE_FILTER
        )
        if not path:
            return
        self.enrollment_paths[slot] = path
        self.enrollment_path_labels[slot].setText(
            f"\u767b\u8bb0\u56fe\u50cf {slot + 1}\n{os.path.basename(path)}"
        )

    def select_verification_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "\u9009\u62e9\u5f85\u9a8c\u8bc1\u6307\u7eb9\u56fe\u50cf", "", self.IMAGE_FILTER
        )
        if not path:
            return
        self.verification_path = path
        self.verification_path_label.setText(
            f"\u5f85\u9a8c\u8bc1\u56fe\u50cf\n{os.path.basename(path)}"
        )

    def enroll_current_finger(self):
        person_id = self.enroll_person_id.text().strip()
        name = self.enroll_name.text().strip()
        if not person_id or not name or any(path is None for path in self.enrollment_paths):
            QMessageBox.warning(
                self,
                "\u767b\u8bb0\u5931\u8d25",
                "\u8bf7\u586b\u5199\u4eba\u5458\u4fe1\u606f\u5e76\u9009\u62e9\u4e24\u5f20\u6307\u7eb9\u56fe\u50cf",
            )
            return
        self.enroll_button.setEnabled(False)
        QApplication.processEvents()
        try:
            self.get_service().enroll(
                person_id,
                name,
                self.enroll_finger_id.currentData(),
                self.enrollment_paths,
            )
            self.enroll_status.setText("\u6307\u7eb9\u767b\u8bb0\u5df2\u4fdd\u5b58")
            self.status_label.setText("\u767b\u8bb0\u5b8c\u6210")
        except Exception as error:
            QMessageBox.warning(
                self,
                "\u767b\u8bb0\u5931\u8d25",
                f"\u6307\u7eb9\u767b\u8bb0\u65f6\u53d1\u751f\u9519\u8bef:\n{error}",
            )
        finally:
            self.enroll_button.setEnabled(True)

    def verify_current_finger(self):
        person_id = self.verify_person_id.text().strip()
        if not person_id or not self.verification_path:
            QMessageBox.warning(
                self,
                "\u9a8c\u8bc1\u5931\u8d25",
                "\u8bf7\u586b\u5199\u4eba\u5458\u7f16\u53f7\u5e76\u9009\u62e9\u5f85\u9a8c\u8bc1\u56fe\u50cf",
            )
            return
        self.verify_button.setEnabled(False)
        QApplication.processEvents()
        try:
            result = self.get_service().verify(
                person_id,
                self.verify_finger_id.currentData(),
                self.verification_path,
            )
            self.verify_result.setText(
                "\u8eab\u4efd\u9a8c\u8bc1\u901a\u8fc7"
                if result.accepted
                else "\u8eab\u4efd\u9a8c\u8bc1\u672a\u901a\u8fc7"
            )
            self.verify_score.setText(
                f"\u5339\u914d\u5206\u6570 {result.score:.3f} | "
                f"\u9608\u503c {result.threshold:.3f} | "
                f"{result.template_count} \u4e2a\u767b\u8bb0\u6a21\u677f"
            )
            self.status_label.setText("\u9a8c\u8bc1\u5b8c\u6210")
        except Exception as error:
            QMessageBox.warning(
                self,
                "\u9a8c\u8bc1\u5931\u8d25",
                f"\u6307\u7eb9\u9a8c\u8bc1\u65f6\u53d1\u751f\u9519\u8bef:\n{error}",
            )
        finally:
            self.verify_button.setEnabled(True)

    def populate_records(self, records):
        self.records_table.setRowCount(len(records))
        for row, record in enumerate(records):
            values = (
                record.person_id,
                record.name,
                record.finger_id,
                str(record.template_count),
            )
            for column, value in enumerate(values):
                self.records_table.setItem(row, column, QTableWidgetItem(value))

    def refresh_records(self):
        try:
            self.populate_records(self.get_service().list_enrollments())
        except Exception as error:
            QMessageBox.warning(
                self,
                "\u5237\u65b0\u5931\u8d25",
                f"\u8bfb\u53d6\u767b\u8bb0\u8bb0\u5f55\u65f6\u53d1\u751f\u9519\u8bef:\n{error}",
            )

    def delete_selected_record(self):
        row = self.records_table.currentRow()
        if row < 0:
            QMessageBox.warning(
                self,
                "\u672a\u9009\u62e9\u8bb0\u5f55",
                "\u8bf7\u5148\u9009\u62e9\u8981\u5220\u9664\u7684\u6307\u7eb9\u8bb0\u5f55",
            )
            return
        person_id = self.records_table.item(row, 0).text()
        finger_id = self.records_table.item(row, 2).text()
        answer = QMessageBox.question(
            self,
            "\u786e\u8ba4\u5220\u9664",
            f"\u786e\u5b9a\u5220\u9664 {person_id} / {finger_id} \u7684\u6307\u7eb9\u6a21\u677f\u5417?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.get_service().delete_finger(person_id, finger_id)
            self.refresh_records()
        except Exception as error:
            QMessageBox.warning(
                self,
                "\u5220\u9664\u5931\u8d25",
                f"\u5220\u9664\u6307\u7eb9\u8bb0\u5f55\u65f6\u53d1\u751f\u9519\u8bef:\n{error}",
            )

    def closeEvent(self, event):
        if self._database is not None:
            self._database.close()
            self._database = None
        super().closeEvent(event)
    def create_image_card(self, step, title, object_name):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)
        heading = QLabel(f"{step}   {title}")
        heading.setObjectName("cardTitle")
        image = QLabel("\u7b49\u5f85\u56fe\u50cf")
        image.setObjectName(object_name)
        image.setAlignment(Qt.AlignCenter)
        image.setMinimumSize(280, 180)
        image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(heading)
        layout.addWidget(image, 1)
        return card, image

    def create_result_card(self, title):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)
        top = QHBoxLayout()
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        count = QLineEdit("0")
        count.setObjectName("countBadge")
        count.setReadOnly(True)
        count.setAlignment(Qt.AlignCenter)
        count.setFixedWidth(76)
        table_label = QLabel("X                    Y                    \u89d2\u5ea6")
        table_label.setObjectName("tableHeader")
        data = QTextEdit()
        data.setReadOnly(True)
        data.setPlaceholderText("\u9009\u62e9\u56fe\u50cf\u540e\u663e\u793a\u7279\u5f81\u6570\u636e")
        data.setFont(QFont("Consolas", 10))
        top.addWidget(heading)
        top.addStretch()
        top.addWidget(count)
        layout.addLayout(top)
        layout.addWidget(table_label)
        layout.addWidget(data, 1)
        return card, data, count

    def apply_styles(self):
        self.setStyleSheet(
            """
            QWidget { background: #F6F1EA; color: #302A25; font-family: "Microsoft YaHei UI", "Segoe UI"; font-size: 13px; }
            QFrame#header, QFrame#card { background: #FFFDFA; border: 1px solid #E5D9CD; border-radius: 12px; }
            QLabel#pageTitle, QLabel#subtitle, QLabel#cardTitle { background: #FFFDFA; }
            QLabel#sectionTitle, QLabel#footerNote { background: #F6F1EA; }
            QLabel#brandMark { background: #A44A3F; color: white; border-radius: 11px; font-size: 18px; font-weight: 700; }
            QLabel#pageTitle { font-size: 22px; font-weight: 700; }
            QLabel#subtitle, QLabel#footerNote, QLabel#placeholderText { color: #7B6F66; font-size: 11px; }
            QLabel#statusLabel { background: #EEE4DB; color: #75685F; border-radius: 11px; padding: 6px 11px; }
            QLabel#sectionTitle, QLabel#cardTitle { font-size: 14px; font-weight: 700; }
            QLabel#rawImage, QLabel#skeletonImage, QLabel#featureImage { background: #F1E9E2; border: 1px dashed #D8C8BB; border-radius: 8px; color: #806F62; }
            QPushButton { background: #A44A3F; color: white; border: 0; border-radius: 9px; padding: 10px 18px; font-weight: 700; }
            QPushButton:hover { background: #913E35; }
            QPushButton:pressed { background: #7D352E; }
            QPushButton:disabled { background: #C9AAA5; }
            QPushButton#modeButton { background: #EEE4DB; color: #75685F; padding: 8px 16px; }
            QPushButton#modeButton:checked { background: #A44A3F; color: white; }
            QFrame#uploadCard { background: #F1E9E2; border: 1px dashed #D8C8BB; border-radius: 8px; }
            QLabel#uploadText, QLabel#helperText { background: transparent; color: #7B6F66; }
            QLabel#verifyResult { background: #F2DFDC; color: #8B423A; border-radius: 8px; padding: 14px; font-size: 18px; font-weight: 700; }
            QTextEdit, QLineEdit, QComboBox { background: #FFFDFA; border: 1px solid #E5D9CD; border-radius: 7px; padding: 7px; selection-background-color: #D9B4AE; }
            QLineEdit#countBadge { background: #F2DFDC; color: #8B423A; border: 0; font-weight: 700; }
            QLabel#tableHeader { background: #F1E9E2; color: #75685F; border-radius: 6px; padding: 7px; font-weight: 700; }
            QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
            QScrollBar::handle:vertical { background: #D5C6BA; border-radius: 4px; min-height: 24px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            """
        )

    def set_preview(self, label, source):
        pixmap = source if isinstance(source, QPixmap) else QPixmap(source)
        if pixmap.isNull():
            label.clear()
            label.setText("\u65e0\u6cd5\u663e\u793a\u56fe\u50cf")
            return
        label.setPixmap(
            pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def read_image(self, path):
        encoded = np.fromfile(path, dtype=np.uint8)
        if encoded.size == 0:
            return None
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    def write_image(self, path, image):
        extension = os.path.splitext(path)[1] or ".bmp"
        success, encoded = cv2.imencode(extension, image)
        if not success:
            return False
        encoded.tofile(path)
        return True

    def open_img_extract(self):
        img_name, _ = QFileDialog.getOpenFileName(
            self, "\u9009\u62e9\u6307\u7eb9\u56fe\u50cf", "", self.IMAGE_FILTER
        )
        if not img_name:
            return
        raw_img_mat = self.read_image(img_name)
        if raw_img_mat is None:
            QMessageBox.warning(
                self,
                "\u65e0\u6cd5\u6253\u5f00\u56fe\u50cf",
                "\u6240\u9009\u6587\u4ef6\u4e0d\u662f\u6709\u6548\u7684\u56fe\u50cf",
            )
            return
        self.select_button.setEnabled(False)
        self.select_button.setText("\u5904\u7406\u4e2d...")
        self.status_label.setText("\u6b63\u5728\u63d0\u53d6\u7279\u5f81")
        QApplication.processEvents()
        try:
            self.set_preview(self.raw_img, QPixmap(img_name))
            _, _, skeleton_img, feature_img, end_data, cross_data = process(raw_img_mat)
            tmp_dir = os.path.join(self.base_dir, "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            skeleton_path = os.path.join(tmp_dir, "skeleton_img.bmp")
            feature_path = os.path.join(tmp_dir, "feature_img.bmp")
            if not self.write_image(skeleton_path, skeleton_img):
                raise RuntimeError("\u65e0\u6cd5\u4fdd\u5b58\u9aa8\u67b6\u56fe\u50cf")
            if not self.write_image(feature_path, feature_img):
                raise RuntimeError("\u65e0\u6cd5\u4fdd\u5b58\u7279\u5f81\u56fe\u50cf")
            self.set_preview(self.ske_img, skeleton_path)
            self.set_preview(self.fea_img, feature_path)
            sum_end, end_data_str = self.np2str(end_data)
            sum_cross, cross_data_str = self.np2str(cross_data)
            self.textbox1.setPlainText(end_data_str)
            self.textbox1_1.setText(sum_end)
            self.textbox2.setPlainText(cross_data_str)
            self.textbox2_1.setText(sum_cross)
            self.status_label.setText("\u5904\u7406\u5b8c\u6210")
        except Exception as error:
            self.status_label.setText("\u5904\u7406\u5931\u8d25")
            QMessageBox.critical(
                self,
                "\u5904\u7406\u5931\u8d25",
                f"\u56fe\u50cf\u5904\u7406\u65f6\u53d1\u751f\u9519\u8bef:\n{error}",
            )
        finally:
            self.select_button.setEnabled(True)
            self.select_button.setText("\u9009\u62e9\u6307\u7eb9\u56fe\u50cf")

    def np2str(self, np_mat):
        text = "".join(
            " ".join(str(value) for value in row) + " \n" for row in np_mat
        )
        return str(np_mat.shape[0]), text


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = Ui_MainWindow()
    ui.show()
    sys.exit(app.exec_())