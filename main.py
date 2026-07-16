import os
import sys

import cv2
import numpy as np
from PyQt5 import QtGui, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
)

from pre_process import process


class Ui_MainWindow(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.resize(1280, 760)
        self.setMinimumSize(1060, 680)
        self.setWindowTitle("指纹特征分析")
        self.setWindowIcon(QIcon(os.path.join(self.base_dir, "img", "icon.jpg")))
        self.set_ui()
        self.apply_styles()

    def set_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(16)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 16, 18, 16)
        header_layout.setSpacing(14)

        brand = QLabel("F")
        brand.setObjectName("brandMark")
        brand.setAlignment(Qt.AlignCenter)
        brand.setFixedSize(42, 42)

        title_group = QVBoxLayout()
        title_group.setSpacing(2)
        title = QLabel("指纹特征分析")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Fingerprint Feature Analysis")
        subtitle.setObjectName("subtitle")
        title_group.addWidget(title)
        title_group.addWidget(subtitle)

        self.status_label = QLabel("等待选择图像")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignCenter)

        self.select_button = QPushButton("选择指纹图像")
        self.select_button.setCursor(Qt.PointingHandCursor)
        self.select_button.setMinimumHeight(42)
        self.select_button.clicked.connect(self.open_img_extract)

        header_layout.addWidget(brand)
        header_layout.addLayout(title_group)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)
        header_layout.addWidget(self.select_button)
        root.addWidget(header)

        image_heading = QLabel("图像处理流程")
        image_heading.setObjectName("sectionTitle")
        root.addWidget(image_heading)

        image_row = QHBoxLayout()
        image_row.setSpacing(14)
        raw_card, self.raw_img = self.create_image_card(
            "01", "原始图像", "rawImage"
        )
        skeleton_card, self.ske_img = self.create_image_card(
            "02", "骨架图像", "skeletonImage"
        )
        feature_card, self.fea_img = self.create_image_card(
            "03", "特征图像", "featureImage"
        )
        image_row.addWidget(raw_card, 1)
        image_row.addWidget(skeleton_card, 1)
        image_row.addWidget(feature_card, 1)
        root.addLayout(image_row, 3)

        result_heading = QLabel("特征提取结果")
        result_heading.setObjectName("sectionTitle")
        root.addWidget(result_heading)

        result_row = QHBoxLayout()
        result_row.setSpacing(14)
        end_card, self.textbox1, self.textbox1_1 = self.create_result_card(
            "终结点特征"
        )
        cross_card, self.textbox2, self.textbox2_1 = self.create_result_card(
            "分叉点特征"
        )
        result_row.addWidget(end_card, 1)
        result_row.addWidget(cross_card, 1)
        root.addLayout(result_row, 2)

        footer = QLabel("图像仅用于本地处理")
        footer.setObjectName("footerNote")
        footer.setAlignment(Qt.AlignRight)
        root.addWidget(footer)

    def create_image_card(self, step, title, object_name):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)

        heading = QLabel(f"{step}   {title}")
        heading.setObjectName("cardTitle")

        image = QLabel("等待图像")
        image.setObjectName(object_name)
        image.setAlignment(Qt.AlignCenter)
        image.setMinimumSize(280, 210)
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

        table_label = QLabel("X                    Y                    角度")
        table_label.setObjectName("tableHeader")

        data = QTextEdit()
        data.setReadOnly(True)
        data.setPlaceholderText("选择图像后显示特征数据")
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
            QWidget {
                background: #F6F1EA;
                color: #302A25;
                font-family: "Microsoft YaHei UI", "Segoe UI";
                font-size: 13px;
            }
            QFrame#header, QFrame#card {
                background: #FFFDFA;
                border: 1px solid #E5D9CD;
                border-radius: 12px;
            }
            QLabel#pageTitle, QLabel#subtitle, QLabel#cardTitle {
                background: #FFFDFA;
            }
            QLabel#sectionTitle, QLabel#footerNote {
                background: #F6F1EA;
            }
            QLabel#brandMark {
                background: #A44A3F;
                color: white;
                border-radius: 11px;
                font-size: 18px;
                font-weight: 700;
            }
            QLabel#pageTitle {
                font-size: 22px;
                font-weight: 700;
            }
            QLabel#subtitle, QLabel#footerNote {
                color: #7B6F66;
                font-size: 11px;
            }
            QLabel#statusLabel {
                background: #EEE4DB;
                color: #75685F;
                border-radius: 11px;
                padding: 6px 11px;
            }
            QLabel#sectionTitle, QLabel#cardTitle {
                font-size: 14px;
                font-weight: 700;
            }
            QLabel#rawImage, QLabel#skeletonImage, QLabel#featureImage {
                background: #F1E9E2;
                border: 1px dashed #D8C8BB;
                border-radius: 8px;
                color: #806F62;
            }
            QPushButton {
                background: #A44A3F;
                color: white;
                border: 0;
                border-radius: 9px;
                padding: 10px 18px;
                font-weight: 700;
            }
            QPushButton:hover { background: #913E35; }
            QPushButton:pressed { background: #7D352E; }
            QPushButton:disabled { background: #C9AAA5; }
            QTextEdit, QLineEdit {
                background: #FFFDFA;
                border: 1px solid #E5D9CD;
                border-radius: 7px;
                padding: 7px;
                selection-background-color: #D9B4AE;
            }
            QLineEdit#countBadge {
                background: #F2DFDC;
                color: #8B423A;
                border: 0;
                font-weight: 700;
            }
            QLabel#tableHeader {
                background: #F1E9E2;
                color: #75685F;
                border-radius: 6px;
                padding: 7px;
                font-weight: 700;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 10px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #D5C6BA;
                border-radius: 4px;
                min-height: 24px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            """
        )

    def set_preview(self, label, source):
        pixmap = source if isinstance(source, QPixmap) else QPixmap(source)
        if pixmap.isNull():
            label.clear()
            label.setText("无法显示图像")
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
            self,
            "选择指纹图像",
            "",
            "图像文件 (*.bmp *.png *.jpg *.jpeg);;所有文件 (*)",
        )
        if not img_name:
            return

        raw_img_mat = self.read_image(img_name)
        if raw_img_mat is None:
            QMessageBox.warning(self, "无法打开图像", "所选文件不是有效的图像。")
            return

        self.select_button.setEnabled(False)
        self.select_button.setText("处理中…")
        self.status_label.setText("正在提取特征")
        QApplication.processEvents()

        try:
            self.set_preview(self.raw_img, QPixmap(img_name))
            _, _, skeleton_img, feature_img, end_data, cross_data = process(
                raw_img_mat
            )

            tmp_dir = os.path.join(self.base_dir, "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            skeleton_path = os.path.join(tmp_dir, "skeleton_img.bmp")
            feature_path = os.path.join(tmp_dir, "feature_img.bmp")
            if not self.write_image(skeleton_path, skeleton_img):
                raise RuntimeError("无法保存骨架图像。")
            if not self.write_image(feature_path, feature_img):
                raise RuntimeError("无法保存特征图像。")

            self.set_preview(self.ske_img, skeleton_path)
            self.set_preview(self.fea_img, feature_path)

            sum_end, end_data_str = self.np2str(end_data)
            sum_cross, cross_data_str = self.np2str(cross_data)
            self.textbox1.setPlainText(end_data_str)
            self.textbox1_1.setText(sum_end)
            self.textbox2.setPlainText(cross_data_str)
            self.textbox2_1.setText(sum_cross)
            self.status_label.setText("处理完成")
        except Exception as error:
            self.status_label.setText("处理失败")
            QMessageBox.critical(self, "处理失败", f"图像处理时发生错误：\n{error}")
        finally:
            self.select_button.setEnabled(True)
            self.select_button.setText("选择指纹图像")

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
