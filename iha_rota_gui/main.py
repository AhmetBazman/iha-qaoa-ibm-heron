"""İHA Kuantum Rota Optimizasyonu – Masaüstü uygulaması (PySide6).

Çalıştırma:
    python main.py
"""

import os
import sys

os.environ.setdefault("QT_API", "pyside6")  # matplotlib'in PySide6 kullanmasını sağla

from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QMainWindow, QMessageBox, QTabWidget,
)
from PySide6.QtGui import QAction  # noqa: E402

from tabs.tab1_veri import VeriSekmesi  # noqa: E402
from tabs.tab2_ibm import IbmSekmesi  # noqa: E402
from tabs.tab3_devre import DevreSekmesi  # noqa: E402

STIL = """
QMainWindow, QWidget { background: #ffffff; font-size: 10pt; }
QTabWidget::pane { border: 1px solid #dde3ea; border-radius: 6px; top: -1px; }
QTabBar::tab { padding: 8px 18px; color: #4a5562; border: none; }
QTabBar::tab:selected { color: #1f4e79; border-bottom: 3px solid #1f4e79; font-weight: bold; }
QPushButton { padding: 6px 14px; border: 1px solid #c5ced8; border-radius: 6px; background: #f7f9fb; }
QPushButton:hover { background: #eef2f6; }
QPushButton:disabled { color: #a0a9b3; }
QPushButton#birincilButon { background: #1f4e79; color: white; border: none; font-weight: bold; }
QPushButton#birincilButon:hover { background: #2b5f91; }
QFrame#metrikKarti { background: #f7f9fb; border: 1px solid #e1e7ee; border-radius: 8px; }
QLabel#metrikBaslik { color: #6b7785; font-size: 9pt; background: transparent; }
QLabel#metrikDeger { color: #1d2733; font-size: 18pt; font-weight: bold; background: transparent; }
QLabel#dosyaEtiketi { color: #2d6a4f; }
QLabel#uyariEtiketi { background: #fff4e5; color: #8a5300; border: 1px solid #ffd59a;
                      border-radius: 6px; padding: 6px 10px; }
QLabel#bilgiEtiketi { color: #4a5562; font-size: 11pt; }
QGroupBox { border: 1px solid #dde3ea; border-radius: 8px; margin-top: 10px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #1f4e79;
                   font-weight: bold; }
QLineEdit, QSpinBox, QComboBox, QDoubleSpinBox { padding: 4px 6px; border: 1px solid #c5ced8;
                   border-radius: 5px; }
QPlainTextEdit { border: 1px solid #e1e7ee; border-radius: 6px; background: #fbfcfd; }
QTableWidget { gridline-color: #e6ebf0; border: none; }
QHeaderView::section { background: #f1f4f7; padding: 4px; border: none;
                       border-bottom: 1px solid #dde3ea; font-weight: bold; }
"""


class AnaPencere(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("İHA Kuantum Tabanlı Rota Optimizasyonu")
        self.resize(1400, 860)

        self.sekme1 = VeriSekmesi()
        self.sekme3 = DevreSekmesi()
        self.sekme2 = IbmSekmesi(devre_sekmesi=self.sekme3)
        self.sekmeler = QTabWidget()
        self.sekmeler.addTab(self.sekme1, "📍  Veri ve Harita")
        self.sekmeler.addTab(self.sekme2, "☁  IBM Quantum")
        self.sekmeler.addTab(self.sekme3, "⚛  Kuantum Devreleri")
        self.setCentralWidget(self.sekmeler)

        # Sekmeler arası veri paylaşımı
        self.sekme1.aktif_ornek_degisti.connect(self.sekme3.ornek_guncelle)
        self.sekme1.aktif_ornek_degisti.connect(self._durum_guncelle)
        self.sekme3.devre_degisti.connect(self.sekme2.devre_guncelle)
        self.sekme3.ibm_gonder_istegi.connect(lambda: self.sekmeler.setCurrentWidget(self.sekme2))

        self._menu_kur()
        self.statusBar().showMessage("Hazır – veri bekleniyor")

    def _menu_kur(self) -> None:
        def eylem(metin, islev, kisayol=None):
            a = QAction(metin, self)
            if kisayol:
                a.setShortcut(kisayol)
            a.triggered.connect(lambda *_: islev())
            return a

        dosya = self.menuBar().addMenu("&Dosya")
        dosya.addAction(eylem("CSV &Aç…", self.sekme1._dosya_sec, "Ctrl+O"))
        dosya.addAction(eylem("Veriyi &temizle", self.sekme1.temizle))
        dosya.addSeparator()
        dosya.addAction(eylem("Çı&kış", self.close, "Ctrl+Q"))

        yardim = self.menuBar().addMenu("&Yardım")
        yardim.addAction(eylem("&Hakkında", self._hakkinda))

    def _durum_guncelle(self, aktif) -> None:
        if aktif is None:
            self.statusBar().showMessage("Hazır – veri bekleniyor")
        else:
            riskli = sum(k["tehdit_kesiyor"] for k in aktif["kenarlar"])
            self.statusBar().showMessage(
                f"Aktif örnek: {aktif['ad']}  ·  {len(aktif['dugumler'])} düğüm  ·  "
                f"{riskli} riskli kenar  ·  tampon {aktif['tampon_km']:g} km"
            )

    def _hakkinda(self) -> None:
        QMessageBox.about(
            self, "Hakkında",
            "<b>İnsansız Hava Araçlarının Kuantum Tabanlı Rota Optimizasyonu</b><br>"
            "Yüksek Lisans Tezi – Marmara Üniversitesi<br>Ahmet BAZMAN",
        )


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STIL)
    pencere = AnaPencere()
    pencere.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
