"""Tab 3 – Kuantum devreleri.

İki panel:
  * Bell (bağlantı testi)      → tabs/tab3_bell.py
  * QAOA – İHA rota seçimi     → tabs/tab3_qaoa.py  (tez kodu ~/tez/src)

Tab2 gönderim yaparken yalnız bu sınıfın `aktif_devre()`, `aktif_devre_adi()` ve
`aktif_devre_bilgisi()` metodlarını kullanır; hangi panelin seçili olduğunu bilmez.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QPushButton, QRadioButton, QStackedWidget,
    QVBoxLayout, QWidget,
)

from tabs.tab3_bell import BellPaneli
from tabs.tab3_qaoa import QaoaPaneli


class DevreSekmesi(QWidget):
    devre_degisti = Signal(str)       # Tab2'deki "Devre (Tab3)" etiketi için
    ibm_gonder_istegi = Signal()      # ana pencere Tab2'ye geçer

    def __init__(self, parent=None):
        super().__init__(parent)
        duzen = QVBoxLayout(self)
        duzen.setContentsMargins(12, 12, 12, 12)

        ust = QHBoxLayout()
        ust.addWidget(QLabel("<b>Devre türü:</b>"))
        self.rd_qaoa = QRadioButton("QAOA – İHA rota optimizasyonu")
        self.rd_bell = QRadioButton("Bell devresi (bağlantı testi)")
        self.rd_qaoa.setChecked(True)
        grup = QButtonGroup(self)
        grup.addButton(self.rd_qaoa, 0)
        grup.addButton(self.rd_bell, 1)
        grup.idToggled.connect(self._tur_degisti)
        ust.addWidget(self.rd_qaoa)
        ust.addWidget(self.rd_bell)
        ust.addStretch(1)
        self.btn_ibm = QPushButton("☁  Seçili devreyi IBM Quantum'a gönder  →")
        self.btn_ibm.setObjectName("birincilButon")
        self.btn_ibm.clicked.connect(lambda *_: self.ibm_gonder_istegi.emit())
        ust.addWidget(self.btn_ibm)
        duzen.addLayout(ust)

        self.yigin = QStackedWidget()
        self.qaoa = QaoaPaneli()
        self.bell = BellPaneli()
        self.yigin.addWidget(self.qaoa)
        self.yigin.addWidget(self.bell)
        duzen.addWidget(self.yigin, 1)

        self.qaoa.durum_degisti.connect(self._bildir)
        self.bell.devre_degisti.connect(lambda *_: self._bildir())
        self._bildir()

    def _tur_degisti(self, kimlik: int, secili: bool) -> None:
        if secili:
            self.yigin.setCurrentIndex(kimlik)
            self._bildir()

    def _panel(self):
        return self.yigin.currentWidget()

    def _bildir(self) -> None:
        hazir = self._panel() is self.bell or self.qaoa.hazir_mi()
        self.btn_ibm.setEnabled(hazir)
        self.devre_degisti.emit(self.aktif_devre_adi())

    # ------------------------------------------------------ Tab2 arayüzü
    def aktif_devre_adi(self) -> str:
        return self._panel().ad()

    def aktif_devre_bilgisi(self) -> dict:
        return self._panel().bilgi()

    def aktif_devre(self):
        """Seçili devre (QuantumCircuit) veya QAOA henüz hazır değilse None."""
        return self._panel().devre()

    def ornek_guncelle(self, aktif) -> None:
        self.qaoa.ornek_guncelle(aktif)
