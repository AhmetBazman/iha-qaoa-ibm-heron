"""Tab 1 – Veri yükleme ve görev alanı haritası (PySide6)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTabWidget, QVBoxLayout, QWidget,
)

from utils.geometri import mesafe_matrisi, nokta_dairede_mi, riskli_kenarlar
from utils.harita import harita_ciz
from utils.qt_yardimci import MetrikKarti, tabloyu_doldur
from utils.veri_yukleme import csv_oku, ornek_listesi, ornek_sec, tehdit_bolgeleri

ORNEK_VERI = Path(__file__).resolve().parent.parent / "data" / "ornek_veri.csv"


class VeriSekmesi(QWidget):
    """CSV yükleme, örnek seçimi, harita ve tablolar."""

    # Tab3 (ileride QAOA) ve ana pencere bu sinyali dinler
    aktif_ornek_degisti = Signal(object)   # dict veya None
    veri_yuklendi = Signal(str)            # dosya adı

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df: pd.DataFrame | None = None
        self.aktif: dict | None = None
        self._musteri_sc = None
        self._ax = None
        self._bilgi = None
        self._arayuz_kur()

    # ------------------------------------------------------------------ UI
    def _arayuz_kur(self) -> None:
        ana = QVBoxLayout(self)
        ana.setContentsMargins(12, 12, 12, 12)
        ana.setSpacing(10)

        # Üst çubuk: yükleme
        ust = QHBoxLayout()
        self.btn_yukle = QPushButton("📂  CSV Yükle…")
        self.btn_yukle.setObjectName("birincilButon")
        self.btn_yukle.clicked.connect(lambda *_: self._dosya_sec())
        self.btn_ornek = QPushButton("Örnek veriyi kullan")
        self.btn_ornek.setEnabled(ORNEK_VERI.exists())
        self.btn_ornek.clicked.connect(lambda: self.dosya_yukle(str(ORNEK_VERI)))
        self.lbl_dosya = QLabel("Henüz veri yüklenmedi.")
        self.lbl_dosya.setObjectName("dosyaEtiketi")
        ust.addWidget(self.btn_yukle)
        ust.addWidget(self.btn_ornek)
        ust.addSpacing(12)
        ust.addWidget(self.lbl_dosya, 1)
        ana.addLayout(ust)

        # Kontroller
        kontrol = QHBoxLayout()
        kontrol.addWidget(QLabel("Problem örneği:"))
        self.cmb_ornek = QComboBox()
        self.cmb_ornek.setMinimumWidth(110)
        self.cmb_ornek.currentTextChanged.connect(self._yenile)
        kontrol.addWidget(self.cmb_ornek)
        kontrol.addSpacing(20)
        self.chk_kenar = QCheckBox("Aday kenarları göster")
        self.chk_kenar.setChecked(True)
        self.chk_kenar.toggled.connect(self._yenile)
        kontrol.addWidget(self.chk_kenar)
        kontrol.addSpacing(20)
        kontrol.addWidget(QLabel("Güvenlik tamponu:"))
        self.spn_tampon = QDoubleSpinBox()
        self.spn_tampon.setRange(0.0, 10.0)
        self.spn_tampon.setSingleStep(0.5)
        self.spn_tampon.setSuffix(" km")
        self.spn_tampon.valueChanged.connect(self._yenile)
        kontrol.addWidget(self.spn_tampon)
        kontrol.addStretch(1)
        ana.addLayout(kontrol)

        # Metrik kartları
        kartlar = QHBoxLayout()
        self.k_dugum = MetrikKarti("Düğüm sayısı")
        self.k_musteri = MetrikKarti("Müşteri sayısı")
        self.k_talep = MetrikKarti("Toplam talep")
        self.k_riskli = MetrikKarti("Tehdidi kesen kenar")
        for k in (self.k_dugum, self.k_musteri, self.k_talep, self.k_riskli):
            kartlar.addWidget(k)
        ana.addLayout(kartlar)

        self.lbl_uyari = QLabel()
        self.lbl_uyari.setObjectName("uyariEtiketi")
        self.lbl_uyari.setWordWrap(True)
        self.lbl_uyari.hide()
        ana.addWidget(self.lbl_uyari)

        # Harita (sol) | Tablolar (sağ)
        bolucu = QSplitter(Qt.Horizontal)

        harita_kutu = QWidget()
        hk = QVBoxLayout(harita_kutu)
        hk.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.fig.patch.set_facecolor("white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.mpl_connect("motion_notify_event", self._fare_hareketi)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        hk.addWidget(self.toolbar)
        hk.addWidget(self.canvas, 1)
        bolucu.addWidget(harita_kutu)

        self.tablolar = QTabWidget()
        self.tbl_dugum = QTableWidget()
        self.tbl_mesafe = QTableWidget()
        self.tbl_kenar = QTableWidget()
        self.tablolar.addTab(self.tbl_dugum, "Düğümler")
        self.tablolar.addTab(self.tbl_mesafe, "Mesafe matrisi (km)")
        self.tablolar.addTab(self.tbl_kenar, "Kenar-tehdit")
        bolucu.addWidget(self.tablolar)
        bolucu.setStretchFactor(0, 3)
        bolucu.setStretchFactor(1, 2)
        ana.addWidget(bolucu, 1)

        self._bos_harita()

    def _bos_harita(self) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Başlamak için bir CSV dosyası yükleyin\nveya örnek veriyi kullanın.",
                ha="center", va="center", fontsize=12, color="#6b7785",
                transform=ax.transAxes)
        self._musteri_sc = None
        self.canvas.draw_idle()

    # -------------------------------------------------------------- Veri
    def _dosya_sec(self) -> None:
        yol, _ = QFileDialog.getOpenFileName(
            self, "Veri setini seç", str(Path.home()), "CSV dosyaları (*.csv);;Tüm dosyalar (*)"
        )
        if yol:
            self.dosya_yukle(yol)

    def dosya_yukle(self, yol: str) -> None:
        sonuc = csv_oku(yol)
        if not sonuc.gecerli:
            QMessageBox.critical(self, "Veri hatası", "\n".join(sonuc.hatalar))
            return
        if sonuc.uyarilar:
            QMessageBox.warning(self, "Uyarı", "\n".join(sonuc.uyarilar))

        self.df = sonuc.df
        ad = Path(yol).name
        self.lbl_dosya.setText(
            f"✔  <b>{ad}</b> · {len(self.df)} satır · {self.df['ornek'].nunique()} örnek"
        )
        ornekler = ornek_listesi(self.df)
        self.cmb_ornek.blockSignals(True)
        self.cmb_ornek.clear()
        self.cmb_ornek.addItems(ornekler)
        self.cmb_ornek.setCurrentIndex(len(ornekler) - 1)
        self.cmb_ornek.blockSignals(False)
        self.veri_yuklendi.emit(ad)
        self._yenile()

    def temizle(self) -> None:
        self.df = None
        self.aktif = None
        self.cmb_ornek.clear()
        self.lbl_dosya.setText("Henüz veri yüklenmedi.")
        for k in (self.k_dugum, self.k_musteri, self.k_talep, self.k_riskli):
            k.deger("–")
        for t in (self.tbl_dugum, self.tbl_mesafe, self.tbl_kenar):
            t.clear()
            t.setRowCount(0)
            t.setColumnCount(0)
        self.lbl_uyari.hide()
        self._bos_harita()
        self.aktif_ornek_degisti.emit(None)

    # ----------------------------------------------------------- Çizim
    def _yenile(self, *_):
        if self.df is None or not self.cmb_ornek.currentText():
            return
        secili = self.cmb_ornek.currentText()
        tampon = self.spn_tampon.value()

        alt = ornek_sec(self.df, secili)
        tehditler = tehdit_bolgeleri(alt)
        tehdit_listesi = [
            ((t.tehdit_merkez_x, t.tehdit_merkez_y), t.tehdit_yaricap_km + tampon)
            for t in tehditler.itertuples()
        ]
        kenarlar = riskli_kenarlar(
            alt["dugum_id"].tolist(), list(zip(alt["x_km"], alt["y_km"])), tehdit_listesi
        )

        self.aktif = {
            "ad": secili, "dugumler": alt, "tehditler": tehditler,
            "tampon_km": tampon, "kenarlar": kenarlar,
        }

        self._metrikleri_guncelle(alt, tehdit_listesi, kenarlar)
        self._tablolari_guncelle(alt, kenarlar)

        self._ax, self._musteri_sc = harita_ciz(
            self.fig, alt, tehditler,
            kenarlar=kenarlar if self.chk_kenar.isChecked() else None,
            tampon_km=tampon, baslik=f"Görev alanı – {secili}",
        )
        self._alt = alt
        self._bilgi = None
        self.canvas.draw_idle()
        self.aktif_ornek_degisti.emit(self.aktif)

    def _metrikleri_guncelle(self, alt, tehdit_listesi, kenarlar) -> None:
        mus = alt[alt["tip"] == "MUSTERI"]
        self.k_dugum.deger(str(len(alt)))
        self.k_musteri.deger(str(len(mus)))
        self.k_talep.deger(f"{mus['talep_kg'].sum():.2f} kg")
        self.k_riskli.deger(f"{sum(k['tehdit_kesiyor'] for k in kenarlar)} / {len(kenarlar)}")

        icerde = sorted({
            int(r.dugum_id) for r in alt.itertuples()
            for merkez, rr in tehdit_listesi
            if nokta_dairede_mi((r.x_km, r.y_km), merkez, rr)
        })
        if icerde:
            self.lbl_uyari.setText(
                f"⚠  Tehdit bölgesi içinde kalan düğüm(ler): {icerde}. "
                "Bu düğümlere erişim zorunlu olarak riskli olacaktır."
            )
            self.lbl_uyari.show()
        else:
            self.lbl_uyari.hide()

    def _tablolari_guncelle(self, alt, kenarlar) -> None:
        tabloyu_doldur(
            self.tbl_dugum,
            alt[["dugum_id", "tip", "x_km", "y_km", "talep_kg"]].rename(columns={
                "dugum_id": "Düğüm", "tip": "Tip", "x_km": "x (km)",
                "y_km": "y (km)", "talep_kg": "Talep (kg)",
            }),
        )
        ids = alt["dugum_id"].tolist()
        D = mesafe_matrisi(list(zip(alt["x_km"], alt["y_km"])))
        tabloyu_doldur(self.tbl_mesafe, pd.DataFrame(D, columns=ids), satir_basliklari=ids)

        kdf = pd.DataFrame(kenarlar)[["i", "j", "mesafe_km", "tehdit_kesiyor", "tehdit_ici_km"]]
        kdf.columns = ["i", "j", "Mesafe (km)", "Tehdidi kesiyor", "Tehdit içi (km)"]
        tabloyu_doldur(self.tbl_kenar, kdf)

    # --------------------------------------------------- Fare üzeri bilgi
    def _fare_hareketi(self, olay) -> None:
        if self._musteri_sc is None or olay.inaxes is not self._ax:
            if self._bilgi is not None and self._bilgi.get_visible():
                self._bilgi.set_visible(False)
                self.canvas.draw_idle()
            return
        icinde, bilgi = self._musteri_sc.contains(olay)
        if self._bilgi is None:
            self._bilgi = self._ax.annotate(
                "", xy=(0, 0), xytext=(14, 14), textcoords="offset points", zorder=20,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#9aa7b4", alpha=0.95),
                fontsize=9,
            )
            self._bilgi.set_visible(False)
        if icinde:
            idx = bilgi["ind"][0]
            mus = self._alt[self._alt["tip"] == "MUSTERI"].iloc[idx]
            self._bilgi.xy = (mus["x_km"], mus["y_km"])
            self._bilgi.set_text(
                f"Müşteri {int(mus['dugum_id'])}\n"
                f"({mus['x_km']:.1f}, {mus['y_km']:.1f}) km\n"
                f"Talep: {mus['talep_kg']:.2f} kg"
            )
            self._bilgi.set_visible(True)
            self.canvas.draw_idle()
        elif self._bilgi.get_visible():
            self._bilgi.set_visible(False)
            self.canvas.draw_idle()
