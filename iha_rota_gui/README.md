# İHA Kuantum Rota Optimizasyonu – GUI

## Klasör yapısı

```
iha_rota_gui/
├── main.py                    # Masaüstü uygulaması (PySide6), ana pencere ve 3 sekme
├── requirements.txt
├── data/
│   └── ornek_veri.csv         # 4d / 5d / 6d örnekleri (MDRP-P n21-k2 alt kümesi)
├── tabs/
│   ├── tab1_veri.py           # Veri yükleme + görev alanı haritası
│   ├── tab2_ibm.py            # IBM Quantum: bağlantı, QPU yoğunluğu, gönderim, iş takibi
│   ├── tab3_devre.py          # Kuantum devreleri sekmesi (QAOA / Bell seçimi)
│   ├── tab3_qaoa.py           # QAOA paneli: tez kodu ile rota seçimi QAOA'sı
│   └── tab3_bell.py           # Bell paneli: bağlantı testi
└── utils/
    ├── veri_yukleme.py        # CSV okuma ve doğrulama
    ├── geometri.py            # Mesafe matrisi, kenar-tehdit kesişimi
    ├── harita.py              # Matplotlib harita çizimi (rota çizimi hazır)
    ├── devreler.py            # Devre kütüphanesi (yeni devreler buraya)
    ├── ibm_baglanti.py        # qiskit-ibm-runtime işlemleri (Qt'den bağımsız)
    ├── tez_koprusu.py         # GUI ↔ ~/tez/src köprüsü (klasik, QUBO, QAOA, değerlendirme)
    ├── arka_plan.py           # Ağ çağrıları için arka plan iş parçacığı
    ├── grafik.py              # Ölçüm histogramı
    └── qt_yardimci.py         # Tablo doldurma, metrik kartı
```

## Tez koduyla bağlantı

GUI, QAOA için tezin kendi kodunu (`src/qubo.py`, `src/qaoa.py`, `src/qaoa_qiskit.py` …)
kullanır. Klasör şu sırayla aranır:

1. `TEZ_DIZINI` ortam değişkeni
2. GUI klasörünün üst klasörü → GUI'yi `~/tez/iha_rota_gui` olarak koyun
3. `~/tez`

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Ubuntu'da "Could not load the Qt platform plugin xcb" hatası çıkarsa:

```bash
sudo apt install libxcb-cursor0
```

## IBM Quantum

API anahtarını https://quantum.cloud.ibm.com adresinden alın. "Bu bilgisayara kaydet"
işaretlenirse anahtar `~/.qiskit/qiskit-ibm.json` dosyasına yazılır ve sonraki açılışta
"Kayıtlı hesapla bağlan" ile anahtarsız bağlanılır.

## Sonuçların kaydı

* Her QPU / gürültülü simülasyon sonucu geldiği anda `~/tez/results/gui_olcumler.csv`
  dosyasına satır olarak eklenir (program kapansa da kaybolmaz).
* Geçmiş işleri IBM'den yeniden indirmek için:
  `python araclar/ibm_sonuclari_indir.py --tarih 2026-10-24 --optimum 0010000010`

## CSV biçimi

| sütun | açıklama |
|---|---|
| ornek | Problem örneği adı (ör. 4d, 5d, 6d) |
| dugum_id | Düğüm numarası |
| tip | DEPO veya MUSTERI (her örnekte tam 1 depo) |
| x_km, y_km | Düzlemsel koordinat (km) |
| talep_kg | Müşteri talebi |
| tehdit_merkez_x, tehdit_merkez_y, tehdit_yaricap_km | Dairesel statik tehdit bölgesi |

Virgül veya noktalı virgül ayraç ve ondalık virgül kabul edilir.
