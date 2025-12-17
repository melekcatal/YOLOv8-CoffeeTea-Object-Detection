import sys
import os
from collections import Counter

import cv2
from ultralytics import YOLO

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QFileDialog, QHBoxLayout, QVBoxLayout,
    QListWidget, QMessageBox
)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt


def cv_to_pixmap(img_bgr, max_w=420, max_h=420):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class YOLOApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv8 Object Detection")
        self.setFixedSize(1250, 700)

        model_path = os.path.join(os.path.dirname(__file__), "best.pt")
        if not os.path.exists(model_path):
            QMessageBox.critical(self, "Hata", "best.pt bulunamadı!")
            sys.exit(1)

        self.model = YOLO(model_path)
        print("Model sınıfları:", self.model.names)

        self.current_image = None
        self.annotated = None

        self.init_ui()

    def init_ui(self):
        header = QLabel("YOLOv8 – Kahve Fincanı & Çay Bardağı Tespiti")
        header.setFont(QFont("Segoe UI", 18, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("""
            QLabel {
                background-color: #1e3c72;
                color: white;
                padding: 15px;
            }
        """)

        self.lbl_original = QLabel("Original Image")
        self.lbl_result = QLabel("Detection Result")

        for lbl in (self.lbl_original, self.lbl_result):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedSize(450, 450)
            lbl.setFont(QFont("Segoe UI", 10))
            lbl.setStyleSheet("""
                QLabel {
                    border-radius: 10px;
                    border: 2px solid #d0d0d0;
                    background-color: #f7f9fc;
                }
            """)

        self.btn_select = QPushButton("📂 Görsel Seç")
        self.btn_test = QPushButton("▶ Test Et")
        self.btn_save = QPushButton("💾 Kaydet")

        self.btn_select.setStyleSheet(self.button_style("#2c7be5"))
        self.btn_test.setStyleSheet(self.button_style("#00a878"))
        self.btn_save.setStyleSheet(self.button_style("#f59f00"))

        for btn in (self.btn_select, self.btn_test, self.btn_save):
            btn.setFixedHeight(45)
            btn.setFont(QFont("Segoe UI", 10, QFont.Bold))

        self.btn_select.clicked.connect(self.select_image)
        self.btn_test.clicked.connect(self.test_image)
        self.btn_save.clicked.connect(self.save_image)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_select)
        button_layout.addWidget(self.btn_test)
        button_layout.addWidget(self.btn_save)

        list_title = QLabel("Tespit Edilen Nesneler")
        list_title.setFont(QFont("Segoe UI", 13, QFont.Bold))

        self.list_widget = QListWidget()
        self.list_widget.setFont(QFont("Segoe UI", 11))

        right_panel = QVBoxLayout()
        right_panel.addWidget(list_title)
        right_panel.addWidget(self.list_widget)

        images_layout = QHBoxLayout()
        images_layout.addWidget(self.lbl_original)
        images_layout.addWidget(self.lbl_result)
        images_layout.addLayout(right_panel)

        main_layout = QVBoxLayout()
        main_layout.addWidget(header)
        main_layout.addLayout(images_layout)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

    def button_style(self, color):
        return f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border-radius: 8px;
            }}
            QPushButton:hover {{
                background-color: #333333;
            }}
        """

    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Görsel Seç", "", "Images (*.jpg *.png *.jpeg)"
        )
        if not path:
            return

        self.current_image = path
        self.annotated = None
        self.list_widget.clear()

        img = cv2.imread(path)
        self.lbl_original.setPixmap(cv_to_pixmap(img))
        self.lbl_result.setText("Detection Result")

    def test_image(self):
        if not self.current_image:
            QMessageBox.information(self, "Uyarı", "Önce bir görsel seçiniz.")
            return

        img_bgr = cv2.imread(self.current_image)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        results = self.model.predict(
            img_rgb,
            conf=0.1,
            iou=0.5,
            verbose=False
        )

        r = results[0]
        img = r.plot()
        self.annotated = img.copy()
        self.lbl_result.setPixmap(cv_to_pixmap(img))

        self.list_widget.clear()
        if r.boxes is None or len(r.boxes) == 0:
            self.list_widget.addItem("Nesne tespit edilmedi")
            return

        names = self.model.names

        # ---- SINIF KARIŞMASI ÇÖZÜMÜ ----
        best_per_class = {}

        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())

            # düşük güvenli tahminleri at
            if conf < 0.3:
                continue

            class_name = names[cls_id]

            # aynı sınıfta en yüksek confidence'ı tut
            if class_name not in best_per_class or conf > best_per_class[class_name]:
                best_per_class[class_name] = conf

        if not best_per_class:
            self.list_widget.addItem("Düşük güvenli tespitler elendi")
            return

        for cls_name in best_per_class.keys():
            self.list_widget.addItem(f"{cls_name} : 1")

    def save_image(self):
        if self.annotated is None:
            QMessageBox.information(self, "Uyarı", "Önce test etmelisiniz.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Kaydet", "sonuc.jpg", "Images (*.jpg *.png)"
        )
        if path:
            cv2.imwrite(path, self.annotated)
            QMessageBox.information(self, "Kaydedildi", path)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOApp()
    window.show()
    sys.exit(app.exec_())
