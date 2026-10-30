"""Tab 3 / QAOA paneli – tez kodu (~/tez/src) ile İHA rota seçimi QAOA'sı.

Akış:
  Tab1 örneği → klasik optimum (tam sayım) → rota seçimi QUBO'su → (γ, β) optimizasyonu
  (gürültüsüz numpy) → bağlanmış Qiskit devresi → [gürültülü sim] / [IBM QPU, Tab2].
Tüm sonuçlar "Karşılaştırma" sekmesinde klasik / ideal / gürültülü / QPU olarak toplanır.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QSplitter, QTableWidget, QTabWidget,
    QVBoxLayout, QWidget,
)

import pandas as pd

from utils import tez_koprusu as tk
from utils.arka_plan import arka_planda
from utils.grafik import histogram_ciz
from utils.harita import harita_ciz
from utils.ibm_baglanti import QISKIT_VAR
from utils.qt_yardimci import MetrikKarti, tabloyu_doldur

UZUN_SURE_QUBIT = 16   # bunun üstünde numpy optimizasyonu dakikalar sürebilir


class QaoaPaneli(QWidget):
    durum_degisti = Signal()   # devre hazır oldu / geçersizleşti → Tab2 etiketi güncellensin

    def __init__(self, parent=None):
        super().__init__(parent)
        self.aktif: dict | None = None      # Tab1 örneği
        self.sonuc: dict | None = None      # son qaoa_hazirla çıktısı
        self.guncel = False                 # sonuç, ekrandaki ayarlarla aynı mı
        self.devre_qc = None
        self.kiyas: list[dict] = []         # karşılaştırma tablosu satırları
        self.son_olcum_rotalari: dict | None = None
        self._calisiyor = False
        self._arayuz_kur()
        self._tez_durumunu_goster()

    # ================================================================ UI
    def _arayuz_kur(self) -> None:
        ana = QHBoxLayout(self)
        ana.setContentsMargins(0, 0, 0, 0)
        bolucu = QSplitter(Qt.Horizontal)

        # ---------------- Sol: ayarlar
        sol = QWidget()
        sd = QVBoxLayout(sol)
        sd.setContentsMargins(0, 0, 6, 0)

        ayar = QGroupBox("QAOA ayarları")
        f = QFormLayout(ayar)
        self.lbl_ornek = QLabel("— (Tab1'de örnek seçin)")
        self.lbl_ornek.setWordWrap(True)
        f.addRow("Örnek:", self.lbl_ornek)

        self.cmb_seviye = QComboBox()
        for k, v in tk.SEVIYELER.items():
            self.cmb_seviye.addItem(v, k)
        self.cmb_seviye.setCurrentIndex(2)
        f.addRow("Kısıt seviyesi:", self.cmb_seviye)

        self.chk_yasak = QCheckBox("Tehdidi kesen kenarlar yasak")
        self.chk_yasak.setToolTip("İşaretsiz: tehdit içindeki her km için 10× ceza maliyeti.\n"
                                  "İşaretli: tehdit bölgesini kesen kenarlar tamamen yasak.")
        f.addRow("", self.chk_yasak)

        self.cmb_kodlama = QComboBox()
        for k, v in tk.KODLAMALAR.items():
            self.cmb_kodlama.addItem(v, k)
        self.cmb_kodlama.setCurrentIndex(2)
        f.addRow("Kodlama:", self.cmb_kodlama)

        self.spn_M = QSpinBox()
        self.spn_M.setRange(2, 40)
        self.spn_M.setValue(10)
        self.spn_M.setToolTip("Budanmış kodlamada tutulacak aday rota sayısı (= qubit sayısı)")
        f.addRow("M (aday rota):", self.spn_M)

        self.spn_p = QSpinBox()
        self.spn_p.setRange(1, 4)
        self.spn_p.setValue(1)
        f.addRow("QAOA katmanı p:", self.spn_p)

        self.cmb_amac = QComboBox()
        self.cmb_amac.addItem("CVaR", "cvar")
        self.cmb_amac.addItem("Beklenen enerji", "expectation")
        f.addRow("Amaç fonksiyonu:", self.cmb_amac)

        self.spn_alpha = QDoubleSpinBox()
        self.spn_alpha.setRange(0.01, 1.0)
        self.spn_alpha.setSingleStep(0.05)
        self.spn_alpha.setValue(0.10)
        f.addRow("CVaR α:", self.spn_alpha)

        self.btn_hazirla = QPushButton("⚙  QAOA'yı hazırla")
        self.btn_hazirla.setObjectName("birincilButon")
        self.btn_hazirla.setToolTip("Klasik optimum + QUBO + gürültüsüz parametre optimizasyonu")
        self.btn_hazirla.clicked.connect(lambda *_: self._hazirla())
        f.addRow(self.btn_hazirla)

        self.lbl_durum = QLabel("")
        self.lbl_durum.setWordWrap(True)
        f.addRow(self.lbl_durum)
        sd.addWidget(ayar)

        kartlar = QGroupBox("Özet")
        kg = QVBoxLayout(kartlar)
        r1, r2 = QHBoxLayout(), QHBoxLayout()
        self.k_qubit = MetrikKarti("Qubit")
        self.k_etk = MetrikKarti("Etkileşim (RZZ/katman)")
        self.k_klasik = MetrikKarti("Klasik optimum")
        self.k_popt = MetrikKarti("İdeal P(opt)")
        r1.addWidget(self.k_qubit); r1.addWidget(self.k_etk)
        r2.addWidget(self.k_klasik); r2.addWidget(self.k_popt)
        kg.addLayout(r1); kg.addLayout(r2)
        self.lbl_ek = QLabel("")
        self.lbl_ek.setWordWrap(True)
        self.lbl_ek.setStyleSheet("color:#4a5562;")
        kg.addWidget(self.lbl_ek)
        sd.addWidget(kartlar)
        sd.addStretch(1)
        bolucu.addWidget(sol)

        # ---------------- Sağ: sonuç sekmeleri
        self.sekmeler = QTabWidget()

        # Harita
        harita = QWidget()
        hd = QVBoxLayout(harita)
        hs = QHBoxLayout()
        hs.addWidget(QLabel("Haritada göster:"))
        self.cmb_harita = QComboBox()
        self.cmb_harita.addItems(["Klasik optimum", "QAOA en olası geçerli çözüm",
                                  "Son ölçümdeki en iyi geçerli çözüm"])
        self.cmb_harita.currentIndexChanged.connect(lambda *_: self._harita_ciz())
        hs.addWidget(self.cmb_harita)
        hs.addStretch(1)
        hd.addLayout(hs)
        self.fig_harita = Figure(figsize=(6, 5), dpi=100)
        self.cv_harita = FigureCanvasQTAgg(self.fig_harita)
        hd.addWidget(NavigationToolbar2QT(self.cv_harita, self))
        hd.addWidget(self.cv_harita, 1)
        self.txt_klasik = QPlainTextEdit()
        self.txt_klasik.setReadOnly(True)
        self.txt_klasik.setMaximumHeight(90)
        yazi = QFont("Monospace")
        yazi.setStyleHint(QFont.TypeWriter)
        yazi.setPointSize(9)
        self.txt_klasik.setFont(yazi)
        hd.addWidget(self.txt_klasik)
        self.sekmeler.addTab(harita, "Rota haritası")

        # Olasılıklar
        olas = QWidget()
        od = QVBoxLayout(olas)
        self.fig_hist = Figure(figsize=(6, 3), dpi=100)
        self.cv_hist = FigureCanvasQTAgg(self.fig_hist)
        od.addWidget(self.cv_hist, 3)
        self.tbl_durum = QTableWidget()
        od.addWidget(self.tbl_durum, 2)
        self.sekmeler.addTab(olas, "İdeal olasılıklar")

        # p geçmişi
        self.tbl_gecmis = QTableWidget()
        self.sekmeler.addTab(self.tbl_gecmis, "Parametreler (p)")

        # Devre
        devre = QWidget()
        dd = QVBoxLayout(devre)
        self.lbl_devre = QLabel("")
        self.lbl_devre.setWordWrap(True)
        dd.addWidget(self.lbl_devre)
        self.txt_devre = QPlainTextEdit()
        self.txt_devre.setReadOnly(True)
        self.txt_devre.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.txt_devre.setFont(yazi)
        dd.addWidget(self.txt_devre, 1)
        self.sekmeler.addTab(devre, "Devre")

        # Gürültülü simülasyon
        gur = QWidget()
        gd = QVBoxLayout(gur)
        gs = QHBoxLayout()
        gs.addWidget(QLabel("Shots:"))
        self.spn_gshots = QSpinBox()
        self.spn_gshots.setRange(100, 20000)
        self.spn_gshots.setValue(2000)
        gs.addWidget(self.spn_gshots)
        self.btn_gurultu = QPushButton("▶  Gürültülü simülasyon (Heron gürültü modeli)")
        self.btn_gurultu.setEnabled(False)
        self.btn_gurultu.clicked.connect(lambda *_: self._gurultulu())
        gs.addWidget(self.btn_gurultu)
        gs.addStretch(1)
        gd.addLayout(gs)
        self.fig_gur = Figure(figsize=(6, 3), dpi=100)
        self.cv_gur = FigureCanvasQTAgg(self.fig_gur)
        gd.addWidget(self.cv_gur, 1)
        self.sekmeler.addTab(gur, "Gürültülü simülasyon")

        # Karşılaştırma
        kiyas = QWidget()
        kd = QVBoxLayout(kiyas)
        ks = QHBoxLayout()
        ks.addWidget(QLabel("Aynı işlemcide ≥2 tekrar varsa ORTALAMA satırı eklenir. Her sonuç "
                            f"ayrıca otomatik kaydedilir: {tk.kayit_dosyasi() if tk.TEZ_VAR else '-'}"))
        ks.addStretch(1)
        self.btn_csv = QPushButton("💾  CSV olarak kaydet")
        self.btn_csv.clicked.connect(lambda *_: self._csv_kaydet())
        ks.addWidget(self.btn_csv)
        kd.addLayout(ks)
        self.tbl_kiyas = QTableWidget()
        kd.addWidget(self.tbl_kiyas, 1)
        self.sekmeler.addTab(kiyas, "Karşılaştırma")

        bolucu.addWidget(self.sekmeler)
        bolucu.setStretchFactor(0, 1)
        bolucu.setStretchFactor(1, 3)
        ana.addWidget(bolucu)

        for w in (self.cmb_seviye, self.cmb_kodlama, self.cmb_amac):
            w.currentIndexChanged.connect(self._ayar_degisti)
        for w in (self.spn_M, self.spn_p):
            w.valueChanged.connect(self._ayar_degisti)
        self.spn_alpha.valueChanged.connect(self._ayar_degisti)
        self.chk_yasak.toggled.connect(self._ayar_degisti)
        self._ayar_degisti()
        self._bosalt()

    def _tez_durumunu_goster(self) -> None:
        if not tk.TEZ_VAR:
            self.lbl_durum.setText(f"<span style='color:#d62828'>{tk.TEZ_HATA}</span>")
            self.btn_hazirla.setEnabled(False)
        else:
            self.lbl_durum.setText(f"<span style='color:#6b7785'>Tez kodu: {tk.TEZ_DIZINI}</span>")

    def _bosalt(self) -> None:
        for fig, cv in ((self.fig_harita, self.cv_harita), (self.fig_hist, self.cv_hist),
                        (self.fig_gur, self.cv_gur)):
            histogram_ciz(fig, None)
            cv.draw_idle()

    # ============================================================ Ayarlar
    def _ayarlar(self) -> dict:
        return {"seviye": self.cmb_seviye.currentData(), "yasak_bolge": self.chk_yasak.isChecked(),
                "kodlama": self.cmb_kodlama.currentData(), "M": self.spn_M.value(),
                "p": self.spn_p.value(), "amac": self.cmb_amac.currentData(),
                "alpha": self.spn_alpha.value()}

    def _ayar_degisti(self, *_) -> None:
        self.spn_M.setEnabled(self.cmb_kodlama.currentData() == "budanmis")
        self.spn_alpha.setEnabled(self.cmb_amac.currentData() == "cvar")
        self.chk_yasak.setEnabled(self.cmb_seviye.currentData() != "distance")
        self._gecersizlestir("Ayarlar değişti – yeniden hazırlayın.")

    def _gecersizlestir(self, neden: str) -> None:
        if self.sonuc is not None and self.guncel:
            self.lbl_durum.setText(f"<span style='color:#b26b00'>{neden}</span>")
        self.guncel = False
        self.btn_gurultu.setEnabled(False)
        self.durum_degisti.emit()

    def ornek_guncelle(self, aktif: dict | None) -> None:
        self.aktif = aktif
        if aktif is None:
            self.lbl_ornek.setText("— (Tab1'de örnek seçin)")
        else:
            m = aktif["dugumler"]
            self.lbl_ornek.setText(
                f"<b>{aktif['ad']}</b> · {len(m)} düğüm · {len(aktif['tehditler'])} tehdit"
                + (f" · tampon {aktif['tampon_km']:g} km" if aktif["tampon_km"] else ""))
        self._gecersizlestir("Tab1'deki örnek değişti – yeniden hazırlayın.")

    # =========================================================== Hazırlık
    def _hazirla(self) -> None:
        if self._calisiyor:
            return
        if self.aktif is None:
            QMessageBox.information(self, "Örnek yok", "Önce Tab1'de veri yükleyip bir örnek seçin.")
            return
        a = self._ayarlar()
        try:
            boyut = tk.qubo_boyutu(self.aktif, a["seviye"], a["yasak_bolge"], a["kodlama"], a["M"])
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "QUBO kurulamadı", str(e))
            return
        if boyut["qubit"] > tk.NUMPY_QUBIT_SINIRI:
            QMessageBox.warning(self, "Çok büyük",
                                f"QUBO {boyut['qubit']} qubit; simülasyon sınırı {tk.NUMPY_QUBIT_SINIRI}.\n"
                                "Budanmış kodlama seçin veya M'yi küçültün.")
            return
        if boyut["qubit"] > UZUN_SURE_QUBIT:
            c = QMessageBox.question(
                self, "Uzun sürebilir",
                f"QUBO {boyut['qubit']} qubit ({boyut['etkilesim']} etkileşim). Gürültüsüz parametre "
                "optimizasyonu birkaç dakika sürebilir. Devam edilsin mi?")
            if c != QMessageBox.Yes:
                return
        self._calisiyor = True
        self.btn_hazirla.setEnabled(False)
        self.btn_hazirla.setText("Hesaplanıyor…")
        self.lbl_durum.setText(f"<span style='color:#b26b00'>Klasik optimum, QUBO ({boyut['qubit']} "
                               f"qubit) ve p={a['p']} parametre optimizasyonu…</span>")
        arka_planda(self._hazirla_arka, dict(self.aktif), a,
                    bitti=self._hazir, hata=self._hazirlanamadi)

    @staticmethod
    def _hazirla_arka(aktif, a):
        s = tk.qaoa_hazirla(aktif, **a)
        s["devre"] = tk.qaoa_devresi(s) if QISKIT_VAR else None
        s["devre_ozet"] = tk.devre_ozeti(s["devre"]) if s["devre"] is not None else None
        s["ideal_sayim"] = tk.ideal_sayimlar(s, 4000)
        return s

    def _hazir_sifirla(self) -> None:
        self._calisiyor = False
        self.btn_hazirla.setEnabled(tk.TEZ_VAR)
        self.btn_hazirla.setText("⚙  QAOA'yı hazırla")

    def _hazirlanamadi(self, mesaj: str) -> None:
        self._hazir_sifirla()
        self.lbl_durum.setText(f"<span style='color:#d62828'>Hata: {mesaj}</span>")

    def _hazir(self, s: dict) -> None:
        self._hazir_sifirla()
        self.sonuc = s
        self.devre_qc = s["devre"]
        self.guncel = True
        self.son_olcum_rotalari = None
        o, g, a = s["ozet"], s["gecmis"][-1], s["ayarlar"]

        self.lbl_durum.setText(f"<span style='color:#2d6a4f'>Hazır ({datetime.now():%H:%M:%S}). "
                               "Devre IBM'e gönderilebilir.</span>")
        self.k_qubit.deger(str(o["qubit"]))
        self.k_etk.deger(str(o["etkilesim"]))
        self.k_klasik.deger(f"{s['klasik']['cost']:.2f}")
        self.k_popt.deger(f"{g['P_opt']:.4f}")
        ek = (f"Rota değişkeni {o['rota_degiskeni']} / {o['rota_tum']} uygun rota · slack {o['slack']} · "
              f"rastgele P(opt) = {o['P_opt_rastgele']:.5f} → ideal QAOA {g['kazanc_opt']:.1f}× daha iyi · "
              f"P(geçerli) = {g['P_gecerli']:.3f}")
        if not s["optimum_korundu"]:
            ek += (f"<br><span style='color:#d62828'>UYARI: budama gerçek optimumu eledi (QUBO optimumu "
                   f"{s['qubo_opt_maliyet']:.2f} > {s['klasik']['cost']:.2f}). M'yi artırın.</span>")
        self.lbl_ek.setText(ek)
        self.txt_klasik.setPlainText("Klasik optimum (tam sayım):\n" + s["klasik_metin"])

        self._harita_ciz()
        self._olasiliklari_goster()
        self._gecmisi_goster()
        self._devreyi_goster()

        self.kiyas = [
            {"Yöntem": "Klasik (tam sayım)", "Kaynak": "-", "P(opt)": 1.0, "P(geçerli)": 1.0,
             "En iyi maliyet": s["klasik"]["cost"], "2q kapı": "-", "Not": ""},
            {"Yöntem": f"QAOA ideal (p={a['p']})", "Kaynak": "numpy", "P(opt)": g["P_opt"],
             "P(geçerli)": g["P_gecerli"], "En iyi maliyet": s["en_olasi_gecerli"]["maliyet"],
             "2q kapı": o["rzz_kapi_mantiksal"], "Not": "mantıksal RZZ sayısı"},
        ]
        self._kiyasi_goster()
        histogram_ciz(self.fig_gur, None)
        self.cv_gur.draw_idle()
        self.btn_gurultu.setEnabled(QISKIT_VAR)
        self.durum_degisti.emit()

    # =========================================================== Gösterim
    def _harita_ciz(self) -> None:
        s = self.sonuc
        if s is None or self.aktif is None:
            return
        secim = self.cmb_harita.currentIndex()
        inst = s["inst"]
        if secim == 0:
            orders, bas = s["klasik"]["orders"], f"Klasik optimum · maliyet {s['klasik']['cost']:.2f}"
        elif secim == 1:
            e = s["en_olasi_gecerli"]
            orders = e["orders"]
            bas = f"QAOA en olası geçerli · maliyet {e['maliyet']:.2f} · P={e['olasilik']:.4f}"
        else:
            r = getattr(self, "son_olcum_rotalari", None)
            if not r:
                orders, bas = [], "Henüz ölçüm sonucu yok (gürültülü sim. veya QPU)"
            else:
                orders, bas = r["orders"], f"{r['kaynak']} · en iyi geçerli maliyet {r['maliyet']:.2f}"
        harita_ciz(self.fig_harita, self.aktif["dugumler"], self.aktif["tehditler"],
                   rotalar=tk.rotalari_dugum_idsine(inst, orders),
                   tampon_km=self.aktif["tampon_km"], baslik=bas)
        self.cv_harita.draw_idle()

    def _olasiliklari_goster(self) -> None:
        s = self.sonuc
        histogram_ciz(self.fig_hist, s["ideal_sayim"], "İdeal QAOA (örneklenmiş)",
                      beklenen=s["optimal_dizgiler"], gecerli=s["gecerli_dizgiler"])
        self.cv_hist.draw_idle()
        df = pd.DataFrame(s["ust_durumlar"])
        df["gecerli"] = df["gecerli"].map({True: "✔", False: ""})
        df["optimal"] = df["optimal"].map({True: "★", False: ""})
        df["maliyet"] = df["maliyet"].map(lambda v: "" if v is None else f"{v:.2f}")
        df["olasilik"] = df["olasilik"].map(lambda v: f"{v:.4f}")
        df.columns = ["Bit dizisi", "Olasılık", "Geçerli", "Optimum", "Rotalar", "Maliyet"]
        tabloyu_doldur(self.tbl_durum, df)

    def _gecmisi_goster(self) -> None:
        satirlar = []
        for r in self.sonuc["gecmis"]:
            satirlar.append({
                "p": r["p"], "P(opt)": r["P_opt"], "P(geçerli)": r["P_gecerli"],
                "Rastgeleye göre": f"{r['kazanc_opt']:.1f}×",
                "Beklenen enerji": r["beklenen_enerji"],
                "γ": ", ".join(f"{v:.3f}" for v in r["gammas"]),
                "β": ", ".join(f"{v:.3f}" for v in r["betas"]),
                "Değerlendirme": r["fonksiyon_degerlendirme"], "Süre (s)": r["sure_s"],
            })
        tabloyu_doldur(self.tbl_gecmis, pd.DataFrame(satirlar), ondalik=4)

    def _devreyi_goster(self) -> None:
        s = self.sonuc
        if s["devre"] is None:
            self.lbl_devre.setText("Qiskit kurulu olmadığı için devre üretilmedi.")
            self.txt_devre.clear()
            return
        d = s["devre_ozet"]
        self.lbl_devre.setText(
            f"<b>{s['devre'].name}</b> · {d['qubit']} qubit · mantıksal derinlik {d['derinlik']} · "
            f"iki-qubit kapı (RZZ) {d['iki_qubit_kapi']} · kapılar {d['kapi_sayilari']}<br>"
            "<span style='color:#6b7785'>Transpile sonrası fiziksel derinlik ve kapı sayısı, "
            "gönderimden sonra Tab2'deki 'İşlerim' tablosunda görünür.</span>")
        if d["qubit"] <= 12:
            self.txt_devre.setPlainText(str(s["devre"].draw(output="text", fold=-1)))
        else:
            self.txt_devre.setPlainText("Devre metin olarak gösterilemeyecek kadar geniş "
                                        f"({d['qubit']} qubit).")

    def _kiyas_tablosu(self) -> pd.DataFrame:
        satirlar = list(self.kiyas)
        try:
            satirlar += tk.tekrar_ozeti(self.kiyas)
        except Exception as e:  # noqa: BLE001
            print("tekrar özeti hesaplanamadı:", e)
        df = pd.DataFrame(satirlar)
        return df[[c for c in df.columns if not str(c).startswith("_")]]

    def _kiyasi_goster(self) -> None:
        tabloyu_doldur(self.tbl_kiyas, self._kiyas_tablosu(), ondalik=4)
        self.tbl_kiyas.resizeColumnsToContents()

    def _csv_kaydet(self) -> None:
        if not self.kiyas or self.sonuc is None:
            QMessageBox.information(self, "Boş", "Önce QAOA'yı hazırlayın.")
            return
        a = self.sonuc["ayarlar"]
        oneri = (f"kiyas_{self.sonuc['inst'].name.replace('GUI-', '')}_{a['kodlama']}"
                 f"_p{a['p']}_{datetime.now():%Y%m%d_%H%M}.csv")
        yol, _ = QFileDialog.getSaveFileName(self, "Karşılaştırmayı kaydet",
                                             str(Path.home() / oneri), "CSV (*.csv)")
        if not yol:
            return
        df = self._kiyas_tablosu()
        for k, v in a.items():          # ayarları da kaydet (tekrar üretilebilirlik)
            df[f"ayar_{k}"] = v
        df.to_csv(yol, index=False, encoding="utf-8-sig")
        self.lbl_durum.setText(f"<span style='color:#2d6a4f'>Kaydedildi: {yol}</span>")

    # ===================================================== Gürültülü sim.
    def _gurultulu(self) -> None:
        if not self.guncel or self.sonuc is None:
            return
        self.btn_gurultu.setEnabled(False)
        self.btn_gurultu.setText("Simüle ediliyor…")
        arka_planda(tk.gurultulu_simulasyon, self.sonuc, self.spn_gshots.value(),
                    bitti=lambda r, s=self.sonuc: self._gurultu_bitti(r, s),
                    hata=self._gurultu_hatasi)

    def _gurultu_sifirla(self) -> None:
        self.btn_gurultu.setText("▶  Gürültülü simülasyon (Heron gürültü modeli)")
        self.btn_gurultu.setEnabled(self.guncel and QISKIT_VAR)

    def _gurultu_hatasi(self, mesaj: str) -> None:
        self._gurultu_sifirla()
        QMessageBox.critical(self, "Gürültülü simülasyon", mesaj)

    def _gurultu_bitti(self, r: dict, s: dict) -> None:
        self._gurultu_sifirla()
        if s is not self.sonuc:
            return   # bu arada yeniden hazırlanmış
        m = r["metrik"]
        histogram_ciz(self.fig_gur, r["counts"], f"Gürültülü sim. · {r['backend']}",
                      beklenen=s["optimal_dizgiler"], gecerli=s["gecerli_dizgiler"],
                      alt_yazi=tk.degerlendirme_metni(m))
        self.cv_gur.draw_idle()
        self.olcum_sonucu_ekle(f"Gürültülü sim.", r["backend"], m, r["devre"]["iki_qubit_kapi"])

    # ====================================================== Dış arayüz
    def olcum_sonucu_ekle(self, yontem: str, kaynak: str, m: dict, iki_q) -> None:
        """Gürültülü sim. veya QPU sonucu karşılaştırma tablosuna ve haritaya eklenir."""
        self.kiyas.append({
            "Yöntem": yontem, "Kaynak": kaynak, "P(opt)": m["P_opt"], "P(geçerli)": m["P_gecerli"],
            "En iyi maliyet": m.get("en_iyi_maliyet", float("nan")),
            "2q kapı": iki_q if iki_q is not None else "-", "Not": f"{m['shots']} ölçüm",
            "_k": int(round(m["P_opt"] * m["shots"])),
            "_kg": int(round(m["P_gecerli"] * m["shots"])), "_n": int(m["shots"])})
        self._kiyasi_goster()
        try:
            yol = tk.otomatik_kaydet(self.sonuc, yontem, kaynak, m, iki_q)
            self.lbl_durum.setText(f"<span style='color:#2d6a4f'>Sonuç otomatik kaydedildi: {yol}</span>")
        except Exception as e:  # noqa: BLE001
            self.lbl_durum.setText(f"<span style='color:#d62828'>Otomatik kayıt başarısız: {e}</span>")
        if m.get("en_iyi_rotalar") is not None:
            self.son_olcum_rotalari = {"orders": m["en_iyi_rotalar"], "maliyet": m["en_iyi_maliyet"],
                                       "kaynak": f"{yontem} ({kaynak})"}
            if self.cmb_harita.currentIndex() == 2:
                self._harita_ciz()

    def hazir_mi(self) -> bool:
        return self.guncel and self.devre_qc is not None

    def ad(self) -> str:
        if not self.hazir_mi():
            return "QAOA (henüz hazırlanmadı)"
        a = self.sonuc["ayarlar"]
        return (f"QAOA {self.sonuc['inst'].name.replace('GUI-', '')} · {a['kodlama']} · "
                f"p={a['p']} · {self.sonuc['ozet']['qubit']} qubit")

    def devre(self):
        return self.devre_qc if self.hazir_mi() else None

    def bilgi(self) -> dict:
        if not self.hazir_mi():
            return {}
        s = self.sonuc
        return {
            "beklenen": s["optimal_dizgiler"],
            "gecerli": s["gecerli_dizgiler"],
            # Tab2 sonuç gelince çağırır: sayımlar → metrik sözlüğü
            "degerlendir": lambda counts, s=s: tk.sayimlari_degerlendir(s, counts),
            "metin": tk.degerlendirme_metni,
            # Sonuç, hâlâ aynı hazırlık ekrandaysa karşılaştırmaya eklenir
            "geri_bildir": lambda yontem, kaynak, m, iki_q, s=s: (
                self.olcum_sonucu_ekle(yontem, kaynak, m, iki_q) if s is self.sonuc else None),
        }
