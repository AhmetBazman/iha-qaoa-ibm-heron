"""Tab 2 – IBM Quantum: hesap bağlantısı, QPU listesi/yoğunluk, devre gönderme, iş takibi."""

from __future__ import annotations

from datetime import datetime

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from utils import ibm_baglanti as ibm
from utils.arka_plan import arka_planda
from utils.grafik import histogram_ciz

OTOMATIK_YENILEME_SN = 60   # QPU listesi
IS_KONTROL_SN = 10          # gönderilen işlerin durumu

DURUM_RENK = {
    "QUEUED": "#b26b00", "INITIALIZING": "#b26b00", "VALIDATING": "#b26b00",
    "RUNNING": "#1f4e79", "DONE": "#2d6a4f", "ERROR": "#d62828", "CANCELLED": "#6b7785",
}
DURUM_TR = {
    "QUEUED": "Kuyrukta", "INITIALIZING": "Hazırlanıyor", "VALIDATING": "Doğrulanıyor",
    "RUNNING": "Çalışıyor", "DONE": "Tamamlandı", "ERROR": "Hata", "CANCELLED": "İptal",
}


def _hucre(metin, hizala=Qt.AlignCenter, renk: str | None = None) -> QTableWidgetItem:
    h = QTableWidgetItem(str(metin))
    h.setFlags(h.flags() & ~Qt.ItemIsEditable)
    h.setTextAlignment(hizala)
    if renk:
        h.setForeground(QColor(renk))
    return h


class IbmSekmesi(QWidget):
    def __init__(self, devre_sekmesi, parent=None):
        super().__init__(parent)
        self.devre_sekmesi = devre_sekmesi   # Tab3: aktif_devre(), aktif_devre_adi()
        self.servis = None
        self.backendler: list[ibm.BackendBilgi] = []
        self.isler: list[dict] = []
        self._kontrol_ediliyor: set[str] = set()
        self._gonderiliyor = False

        self._arayuz_kur()

        self.zm_backend = QTimer(self)
        self.zm_backend.timeout.connect(self._backendleri_yenile)
        self.zm_is = QTimer(self)
        self.zm_is.timeout.connect(self._isleri_kontrol_et)
        self.zm_is.start(IS_KONTROL_SN * 1000)

        if not ibm.QISKIT_VAR:
            self._log(f"Qiskit kurulu değil: {ibm.QISKIT_HATA}\n"
                      "Terminalde: pip install qiskit qiskit-ibm-runtime")
            self.btn_baglan.setEnabled(False)
            self.btn_kayitli.setEnabled(False)

    # ================================================================ UI
    def _arayuz_kur(self) -> None:
        ana = QVBoxLayout(self)
        ana.setContentsMargins(12, 12, 12, 12)

        # ---- Hesap ----
        hesap = QGroupBox("IBM Quantum hesabı")
        hf = QHBoxLayout(hesap)
        self.txt_token = QLineEdit()
        self.txt_token.setEchoMode(QLineEdit.Password)
        self.txt_token.setPlaceholderText("API anahtarı (quantum.cloud.ibm.com → API key)")
        self.txt_instance = QLineEdit()
        self.txt_instance.setPlaceholderText("Instance CRN / ad (isteğe bağlı)")
        self.chk_kaydet = QCheckBox("Bu bilgisayara kaydet")
        self.btn_baglan = QPushButton("Bağlan")
        self.btn_baglan.setObjectName("birincilButon")
        self.btn_baglan.clicked.connect(lambda *_: self._baglan(token=True))
        self.btn_kayitli = QPushButton("Kayıtlı hesapla bağlan")
        self.btn_kayitli.clicked.connect(lambda *_: self._baglan(token=False))
        self.btn_kayitli.setEnabled(ibm.QISKIT_VAR and ibm.kayitli_hesap_var())
        self.lbl_baglanti = QLabel("● Bağlı değil")
        self.lbl_baglanti.setStyleSheet("color:#d62828; font-weight:bold;")
        hf.addWidget(self.txt_token, 3)
        hf.addWidget(self.txt_instance, 2)
        hf.addWidget(self.chk_kaydet)
        hf.addWidget(self.btn_baglan)
        hf.addWidget(self.btn_kayitli)
        hf.addWidget(self.lbl_baglanti)
        ana.addWidget(hesap)

        bolucu = QSplitter(Qt.Horizontal)

        # ---- Sol: QPU listesi ----
        sol = QGroupBox("Kuantum işlemciler (anlık)")
        sd = QVBoxLayout(sol)
        ustsatir = QHBoxLayout()
        self.btn_yenile = QPushButton("⟳  Yenile")
        self.btn_yenile.setEnabled(False)
        self.btn_yenile.clicked.connect(lambda *_: self._backendleri_yenile())
        self.chk_oto = QCheckBox(f"Her {OTOMATIK_YENILEME_SN} sn'de yenile")
        self.chk_oto.setChecked(True)
        self.chk_oto.toggled.connect(self._oto_ayarla)
        self.lbl_guncelleme = QLabel("")
        self.lbl_guncelleme.setStyleSheet("color:#6b7785;")
        ustsatir.addWidget(self.btn_yenile)
        ustsatir.addWidget(self.chk_oto)
        ustsatir.addStretch(1)
        ustsatir.addWidget(self.lbl_guncelleme)
        sd.addLayout(ustsatir)

        self.tbl_qpu = QTableWidget(0, 5)
        self.tbl_qpu.setHorizontalHeaderLabels(["İşlemci", "Qubit", "Tip", "Durum", "Kuyruk (bekleyen iş)"])
        self.tbl_qpu.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_qpu.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_qpu.verticalHeader().setVisible(False)
        self.tbl_qpu.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_qpu.itemSelectionChanged.connect(self._secim_degisti)
        sd.addWidget(self.tbl_qpu, 1)
        bolucu.addWidget(sol)

        # ---- Sağ: gönderim + işler + sonuç ----
        sag = QWidget()
        sgd = QVBoxLayout(sag)
        sgd.setContentsMargins(0, 0, 0, 0)

        gonder = QGroupBox("Devre gönder")
        gf = QFormLayout(gonder)
        self.lbl_secili = QLabel("— (soldan bir işlemci seçin)")
        self.lbl_devre = QLabel("—")
        self.spn_shots = QSpinBox()
        self.spn_shots.setRange(1, 100_000)
        self.spn_shots.setValue(1024)
        self.cmb_opt = QComboBox()
        self.cmb_opt.addItems(["0", "1", "2", "3"])
        self.cmb_opt.setCurrentIndex(3)   # tez deneyleriyle aynı (optimization_level=3)
        self.btn_gonder = QPushButton("🚀  Devreyi gönder")
        self.btn_gonder.setObjectName("birincilButon")
        self.btn_gonder.setEnabled(False)
        self.btn_gonder.clicked.connect(lambda *_: self._gonder())
        gf.addRow("Seçili işlemci:", self.lbl_secili)
        gf.addRow("Devre (Tab3):", self.lbl_devre)
        gf.addRow("Shots:", self.spn_shots)
        gf.addRow("Transpile seviyesi:", self.cmb_opt)
        gf.addRow(self.btn_gonder)
        getir = QHBoxLayout()
        self.txt_is_id = QLineEdit()
        self.txt_is_id.setPlaceholderText("Önceki bir işin ID'si")
        self.btn_getir = QPushButton("İşi getir")
        self.btn_getir.setEnabled(False)
        self.btn_getir.clicked.connect(lambda *_: self._is_getir())
        getir.addWidget(self.txt_is_id, 1)
        getir.addWidget(self.btn_getir)
        gf.addRow(getir)
        sgd.addWidget(gonder)

        isler = QGroupBox("İşlerim")
        idz = QVBoxLayout(isler)
        self.tbl_is = QTableWidget(0, 6)
        self.tbl_is.setHorizontalHeaderLabels(
            ["Zaman", "İşlemci", "Durum", "Derinlik", "2-qubit kapı", "İş ID"])
        self.tbl_is.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_is.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_is.verticalHeader().setVisible(False)
        self.tbl_is.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tbl_is.itemSelectionChanged.connect(self._is_secildi)
        idz.addWidget(self.tbl_is)
        sgd.addWidget(isler, 1)

        sonuc = QGroupBox("Sonuç")
        snd = QVBoxLayout(sonuc)
        self.fig = Figure(figsize=(5, 3), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        snd.addWidget(self.canvas)
        sgd.addWidget(sonuc, 2)

        bolucu.addWidget(sag)
        bolucu.setStretchFactor(0, 3)
        bolucu.setStretchFactor(1, 2)
        ana.addWidget(bolucu, 1)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(110)
        ana.addWidget(self.txt_log)

        histogram_ciz(self.fig, None)
        self.devre_guncelle(self.devre_sekmesi.aktif_devre_adi())

    def _log(self, mesaj: str) -> None:
        self.txt_log.appendPlainText(f"[{datetime.now():%H:%M:%S}] {mesaj}")

    # ============================================================ Hesap
    def _baglan(self, token: bool) -> None:
        anahtar = self.txt_token.text().strip() if token else None
        if token and not anahtar:
            QMessageBox.warning(self, "API anahtarı", "Lütfen IBM Quantum API anahtarınızı girin.")
            return
        self.btn_baglan.setEnabled(False)
        self.btn_kayitli.setEnabled(False)
        self.lbl_baglanti.setText("● Bağlanıyor…")
        self.lbl_baglanti.setStyleSheet("color:#b26b00; font-weight:bold;")
        self._log("IBM Quantum Platform'a bağlanılıyor…")
        arka_planda(ibm.baglan, anahtar, self.txt_instance.text(), self.chk_kaydet.isChecked(),
                    bitti=self._baglandi, hata=self._baglanamadi)

    def _baglandi(self, servis) -> None:
        self.servis = servis
        self.txt_token.clear()
        self.lbl_baglanti.setText("● Bağlı")
        self.lbl_baglanti.setStyleSheet("color:#2d6a4f; font-weight:bold;")
        self.btn_baglan.setEnabled(True)
        self.btn_kayitli.setEnabled(ibm.kayitli_hesap_var())
        self.btn_yenile.setEnabled(True)
        self.btn_getir.setEnabled(True)
        self._log("Bağlantı başarılı." + (" Hesap kaydedildi." if self.chk_kaydet.isChecked() else ""))
        self._backendleri_yenile()
        self._oto_ayarla(self.chk_oto.isChecked())

    def _baglanamadi(self, mesaj: str) -> None:
        self.lbl_baglanti.setText("● Bağlı değil")
        self.lbl_baglanti.setStyleSheet("color:#d62828; font-weight:bold;")
        self.btn_baglan.setEnabled(True)
        self.btn_kayitli.setEnabled(ibm.kayitli_hesap_var())
        self._log(f"Bağlantı hatası: {mesaj}")
        QMessageBox.critical(self, "Bağlantı hatası", mesaj)

    # ========================================================= QPU listesi
    def _oto_ayarla(self, acik: bool) -> None:
        if acik and self.servis is not None:
            self.zm_backend.start(OTOMATIK_YENILEME_SN * 1000)
        else:
            self.zm_backend.stop()

    def _backendleri_yenile(self) -> None:
        if self.servis is None or not self.btn_yenile.isEnabled():
            return
        self.btn_yenile.setEnabled(False)
        self.btn_yenile.setText("⟳  Yenileniyor…")
        arka_planda(ibm.backend_listesi, self.servis,
                    bitti=self._backendler_geldi, hata=self._backend_hatasi)

    def _backend_yenile_sifirla(self) -> None:
        self.btn_yenile.setEnabled(True)
        self.btn_yenile.setText("⟳  Yenile")

    def _backend_hatasi(self, mesaj: str) -> None:
        self._backend_yenile_sifirla()
        self._log(f"İşlemci listesi alınamadı: {mesaj}")

    def _backendler_geldi(self, liste: list) -> None:
        self._backend_yenile_sifirla()
        onceki = self._secili_backend()
        self.backendler = liste
        en_fazla = max([b.bekleyen_is for b in liste if b.bekleyen_is >= 0] + [1])

        self.tbl_qpu.blockSignals(True)
        self.tbl_qpu.setRowCount(len(liste))
        secilecek = None
        for i, b in enumerate(liste):
            self.tbl_qpu.setItem(i, 0, _hucre(b.ad, Qt.AlignLeft | Qt.AlignVCenter))
            self.tbl_qpu.setItem(i, 1, _hucre(b.qubit))
            self.tbl_qpu.setItem(i, 2, _hucre(b.islemci or "-"))
            if b.calisiyor:
                self.tbl_qpu.setItem(i, 3, _hucre("● Çevrimiçi", renk="#2d6a4f"))
            else:
                d = _hucre("● Kapalı", renk="#d62828")
                d.setToolTip(b.durum_mesaji)
                self.tbl_qpu.setItem(i, 3, d)
            self.tbl_qpu.setCellWidget(i, 4, self._yogunluk_cubugu(b.bekleyen_is, en_fazla))
            if b.ad == onceki:
                secilecek = i
        self.tbl_qpu.resizeColumnsToContents()
        self.tbl_qpu.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_qpu.blockSignals(False)

        if secilecek is None and liste:
            secilecek = 0  # en az yoğun çevrimiçi işlemci (liste sıralı)
        if secilecek is not None:
            self.tbl_qpu.selectRow(secilecek)
        self._secim_degisti()  # kuyruk sayısı değişmiş olabilir
        self.lbl_guncelleme.setText(f"Son güncelleme: {datetime.now():%H:%M:%S}")

    @staticmethod
    def _yogunluk_cubugu(bekleyen: int, en_fazla: int) -> QProgressBar:
        cubuk = QProgressBar()
        cubuk.setRange(0, max(en_fazla, 1))
        if bekleyen < 0:
            cubuk.setValue(0)
            cubuk.setFormat("bilinmiyor")
            renk = "#9aa7b4"
        else:
            cubuk.setValue(bekleyen)
            cubuk.setFormat(f"{bekleyen} iş")
            oran = bekleyen / max(en_fazla, 1)
            renk = "#2a9d8f" if oran < 0.34 else "#f4a261" if oran < 0.67 else "#e76f51"
        cubuk.setTextVisible(True)
        cubuk.setStyleSheet(
            "QProgressBar{border:1px solid #dde3ea;border-radius:4px;background:#f7f9fb;"
            "text-align:center;height:16px;}"
            f"QProgressBar::chunk{{background:{renk};border-radius:3px;}}"
        )
        return cubuk

    def _secili_backend(self) -> str | None:
        satirlar = self.tbl_qpu.selectionModel().selectedRows() if self.tbl_qpu.selectionModel() else []
        if not satirlar:
            return None
        hucre = self.tbl_qpu.item(satirlar[0].row(), 0)
        return hucre.text() if hucre else None

    def _secim_degisti(self) -> None:
        ad = self._secili_backend()
        b = next((x for x in self.backendler if x.ad == ad), None)
        if b is None:
            self.lbl_secili.setText("— (soldan bir işlemci seçin)")
            self.btn_gonder.setEnabled(False)
            return
        ek = "" if b.calisiyor else "  (şu an kapalı)"
        self.lbl_secili.setText(f"<b>{b.ad}</b> · {b.qubit} qubit · kuyrukta {b.bekleyen_is} iş{ek}")
        self.btn_gonder.setEnabled(b.calisiyor and ibm.QISKIT_VAR and not self._gonderiliyor)

    # ============================================================ Gönderim
    def devre_guncelle(self, ad: str) -> None:
        """Tab3'te devre değişince çağrılır."""
        self.lbl_devre.setText(f"<b>{ad}</b>" if ad else "—")

    def _gonder(self) -> None:
        backend = self._secili_backend()
        if not backend or self.servis is None:
            return
        devre = self.devre_sekmesi.aktif_devre()
        ad = self.devre_sekmesi.aktif_devre_adi()
        bilgi = self.devre_sekmesi.aktif_devre_bilgisi()
        if devre is None:
            QMessageBox.information(self, "Devre hazır değil",
                                    "Tab3'te QAOA'yı güncel ayarlarla hazırlayın "
                                    "(veya Bell devresini seçin).")
            return
        shots = self.spn_shots.value()
        cevap = QMessageBox.question(
            self, "Gönderimi onayla",
            f"'{ad}' devresi {backend} işlemcisine {shots} shot ile gönderilecek.\n"
            "Bu işlem IBM Quantum kullanım sürenizden düşer. Devam edilsin mi?",
        )
        if cevap != QMessageBox.Yes:
            return
        self._gonderiliyor = True
        self.btn_gonder.setEnabled(False)
        self.btn_gonder.setText("Gönderiliyor (transpile)…")
        self._log(f"{ad} → {backend} transpile ediliyor ve gönderiliyor…")
        arka_planda(ibm.devre_gonder, self.servis, backend, devre, shots,
                    int(self.cmb_opt.currentText()),
                    bitti=lambda k, ad=ad, bilgi=bilgi: self._gonderildi(k, ad, bilgi),
                    hata=self._gonderilemedi)

    def _gonder_sifirla(self) -> None:
        self._gonderiliyor = False
        self.btn_gonder.setText("🚀  Devreyi gönder")
        self._secim_degisti()

    def _gonderildi(self, kayit: dict, ad: str, bilgi: dict) -> None:
        self._gonder_sifirla()
        # Gönderim anındaki devre bilgisi saklanır (Tab3 sonradan değişse bile)
        kayit["devre_adi"] = ad
        kayit["beklenen"] = bilgi.get("beklenen")
        kayit["gecerli"] = bilgi.get("gecerli")
        kayit["degerlendir"] = bilgi.get("degerlendir")
        kayit["metin"] = bilgi.get("metin")
        kayit["geri_bildir"] = bilgi.get("geri_bildir")
        self.isler.insert(0, kayit)
        self._log(
            f"Gönderildi · İş ID: {kayit['id']} · fiziksel qubitler {kayit['fiziksel_qubitler']} · "
            f"derinlik {kayit['derinlik']} · 2-qubit kapı {kayit['iki_qubit_kapi']}"
        )
        self._is_tablosunu_ciz()
        self.tbl_is.selectRow(0)

    def _gonderilemedi(self, mesaj: str) -> None:
        self._gonder_sifirla()
        self._log(f"Gönderim hatası: {mesaj}")
        QMessageBox.critical(self, "Gönderim hatası", mesaj)

    def _is_getir(self) -> None:
        is_id = self.txt_is_id.text().strip()
        if not is_id or self.servis is None:
            return
        if any(i["id"] == is_id for i in self.isler):
            self._log("Bu iş zaten listede.")
            return
        self._log(f"İş getiriliyor: {is_id}")
        arka_planda(ibm.is_getir, self.servis, is_id,
                    bitti=self._is_geldi, hata=lambda m: self._log(f"İş getirilemedi: {m}"))

    def _is_geldi(self, kayit: dict) -> None:
        kayit["devre_adi"] = "?"
        kayit["beklenen"] = None
        self.isler.insert(0, kayit)
        self.txt_is_id.clear()
        self._is_tablosunu_ciz()
        self.tbl_is.selectRow(0)
        self._isleri_kontrol_et()

    # ============================================================ İş takibi
    def _is_tablosunu_ciz(self) -> None:
        secili = self._secili_is()
        self.tbl_is.blockSignals(True)
        self.tbl_is.setRowCount(len(self.isler))
        for i, k in enumerate(self.isler):
            durum = k["durum"]
            self.tbl_is.setItem(i, 0, _hucre(k["zaman"]))
            self.tbl_is.setItem(i, 1, _hucre(k["backend"]))
            self.tbl_is.setItem(i, 2, _hucre(DURUM_TR.get(durum, durum),
                                             renk=DURUM_RENK.get(durum)))
            self.tbl_is.setItem(i, 3, _hucre(k.get("derinlik") if k.get("derinlik") is not None else "-"))
            self.tbl_is.setItem(i, 4, _hucre(k.get("iki_qubit_kapi") if k.get("iki_qubit_kapi") is not None else "-"))
            self.tbl_is.setItem(i, 5, _hucre(k["id"], Qt.AlignLeft | Qt.AlignVCenter))
        self.tbl_is.resizeColumnsToContents()
        self.tbl_is.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tbl_is.blockSignals(False)
        if secili:
            for i, k in enumerate(self.isler):
                if k is secili:
                    self.tbl_is.selectRow(i)

    def _secili_is(self) -> dict | None:
        satirlar = self.tbl_is.selectionModel().selectedRows() if self.tbl_is.selectionModel() else []
        if not satirlar or satirlar[0].row() >= len(self.isler):
            return None
        return self.isler[satirlar[0].row()]

    def _isleri_kontrol_et(self) -> None:
        for k in self.isler:
            if k["durum"] in ibm.SON_DURUMLAR or k["id"] in self._kontrol_ediliyor:
                continue
            self._kontrol_ediliyor.add(k["id"])
            arka_planda(self._durum_ve_sonuc, k,
                        bitti=self._is_guncellendi,
                        hata=lambda m, k=k: self._is_kontrol_hatasi(k, m))

    @staticmethod
    def _durum_ve_sonuc(kayit: dict) -> dict:
        """Arka planda: durumu sorgula, bittiyse sonucu al."""
        durum = ibm.is_durumu(kayit["job"])
        sayimlar = None
        if durum == "DONE":
            sayimlar = ibm.is_sonucu(kayit["job"], kayit.get("kayit_adlari"))
        return {"kayit": kayit, "durum": durum, "sayimlar": sayimlar}

    def _is_guncellendi(self, g: dict) -> None:
        k = g["kayit"]
        self._kontrol_ediliyor.discard(k["id"])
        if g["durum"] != k["durum"]:
            self._log(f"İş {k['id'][:12]}… durumu: {DURUM_TR.get(g['durum'], g['durum'])}")
        k["durum"] = g["durum"]
        if g["sayimlar"] is not None:
            k["sayimlar"] = g["sayimlar"]
            self._sonucu_degerlendir(k)
        self._is_tablosunu_ciz()
        if self._secili_is() is k:
            self._is_secildi()

    def _sonucu_degerlendir(self, k: dict) -> None:
        sayim = k["sayimlar"]
        if k.get("degerlendir") is None:          # Bell vb.: ham sayımları yaz
            ozet = dict(sorted(sayim.items())) if len(sayim) <= 16 else f"{len(sayim)} farklı dizi"
            self._log(f"Sonuç geldi ({k['backend']}): {ozet}")
            return
        try:
            m = k["degerlendir"](sayim)
        except Exception as e:  # noqa: BLE001
            self._log(f"Sonuç geldi ama değerlendirilemedi: {e}")
            return
        m["is_id"] = k["id"]
        k["metrik"] = m
        k["metrik_metni"] = k["metin"](m)
        self._log(f"Sonuç geldi ({k['backend']}): {k['metrik_metni']}")
        if k.get("geri_bildir"):
            k["geri_bildir"](f"QPU", f"{k['backend']} · {k['id'][:8]}", m, k.get("iki_qubit_kapi"))

    def _is_kontrol_hatasi(self, k: dict, mesaj: str) -> None:
        self._kontrol_ediliyor.discard(k["id"])
        self._log(f"İş {k['id'][:12]}… sorgulanamadı: {mesaj}")

    def _is_secildi(self) -> None:
        k = self._secili_is()
        if k is None:
            return
        if k.get("sayimlar"):
            histogram_ciz(self.fig, k["sayimlar"], f"{k['devre_adi']} · {k['backend']}",
                          k.get("beklenen"), gecerli=k.get("gecerli"),
                          alt_yazi=k.get("metrik_metni", ""))
        else:
            histogram_ciz(self.fig, None)
        self.canvas.draw_idle()
