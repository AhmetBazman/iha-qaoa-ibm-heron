"""Tab 3 / Bell paneli – donanım bağlantısını test etmek için basit devreler."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from utils.arka_plan import arka_planda
from utils.devreler import DEVRELER
from utils.grafik import histogram_ciz
from utils.ibm_baglanti import QISKIT_HATA, QISKIT_VAR, yerel_calistir


class BellPaneli(QWidget):
    devre_degisti = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        duzen = QVBoxLayout(self)
        duzen.setContentsMargins(0, 0, 0, 0)

        ust = QHBoxLayout()
        ust.addWidget(QLabel("Devre:"))
        self.cmb = QComboBox()
        self.cmb.addItems(list(DEVRELER))
        self.cmb.currentTextChanged.connect(self._goster)
        ust.addWidget(self.cmb, 1)
        duzen.addLayout(ust)

        self.lbl_aciklama = QLabel()
        self.lbl_aciklama.setWordWrap(True)
        self.lbl_aciklama.setObjectName("bilgiEtiketi")
        duzen.addWidget(self.lbl_aciklama)

        bolucu = QSplitter(Qt.Horizontal)
        kutu = QGroupBox("Devre şeması")
        kd = QVBoxLayout(kutu)
        self.txt_sema = QPlainTextEdit()
        self.txt_sema.setReadOnly(True)
        yazi = QFont("Monospace")
        yazi.setStyleHint(QFont.TypeWriter)
        yazi.setPointSize(11)
        self.txt_sema.setFont(yazi)
        kd.addWidget(self.txt_sema, 1)
        self.lbl_ozet = QLabel()
        self.lbl_ozet.setWordWrap(True)
        kd.addWidget(self.lbl_ozet)
        bolucu.addWidget(kutu)

        sim = QGroupBox("Yerel simülasyon (ideal, gürültüsüz)")
        sd = QVBoxLayout(sim)
        satir = QHBoxLayout()
        satir.addWidget(QLabel("Shots:"))
        self.spn_shots = QSpinBox()
        self.spn_shots.setRange(1, 100_000)
        self.spn_shots.setValue(1024)
        satir.addWidget(self.spn_shots)
        self.btn_sim = QPushButton("▶  Simülasyonu çalıştır")
        self.btn_sim.clicked.connect(lambda *_: self._simule_et())
        satir.addWidget(self.btn_sim)
        satir.addStretch(1)
        sd.addLayout(satir)
        self.fig = Figure(figsize=(5, 3.5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        sd.addWidget(self.canvas, 1)
        bolucu.addWidget(sim)
        duzen.addWidget(bolucu, 1)

        histogram_ciz(self.fig, None)
        self._goster(self.cmb.currentText())

    def _goster(self, ad: str) -> None:
        bilgi = DEVRELER.get(ad)
        if not bilgi:
            return
        self.lbl_aciklama.setText(bilgi["aciklama"])
        histogram_ciz(self.fig, None)
        self.canvas.draw_idle()
        if not QISKIT_VAR:
            self.txt_sema.setPlainText(f"Qiskit kurulu değil ({QISKIT_HATA}).\n\n"
                                       "pip install qiskit qiskit-ibm-runtime")
            self.lbl_ozet.clear()
            self.btn_sim.setEnabled(False)
            return
        qc = bilgi["olustur"]()
        self.txt_sema.setPlainText(str(qc.draw(output="text", fold=-1)))
        self.lbl_ozet.setText(f"Qubit: {qc.num_qubits} · Klasik bit: {qc.num_clbits} · "
                              f"Derinlik: {qc.depth()} · Kapılar: {dict(qc.count_ops())}")
        self.devre_degisti.emit(ad)

    def _simule_et(self) -> None:
        self.btn_sim.setEnabled(False)
        self.btn_sim.setText("Çalışıyor…")
        arka_planda(yerel_calistir, self.devre(), self.spn_shots.value(),
                    bitti=self._sim_bitti, hata=self._sim_hata)

    def _sim_bitti(self, sayimlar: dict) -> None:
        self._sim_sifirla()
        histogram_ciz(self.fig, sayimlar, "Yerel simülasyon", self.bilgi().get("beklenen"))
        self.canvas.draw_idle()

    def _sim_hata(self, mesaj: str) -> None:
        self._sim_sifirla()
        self.txt_sema.appendPlainText(f"\n[Simülasyon hatası] {mesaj}")

    def _sim_sifirla(self) -> None:
        self.btn_sim.setEnabled(True)
        self.btn_sim.setText("▶  Simülasyonu çalıştır")

    # ---- DevreSekmesi'nin kullandığı arayüz
    def ad(self) -> str:
        return self.cmb.currentText()

    def bilgi(self) -> dict:
        return DEVRELER.get(self.cmb.currentText(), {})

    def devre(self):
        return DEVRELER[self.cmb.currentText()]["olustur"]()
