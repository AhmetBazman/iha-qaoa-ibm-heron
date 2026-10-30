# IBM Heron İşlemcilerinde QAOA ile Enerji ve Tehdit Duyarlı İki İHA'lı Rota Optimizasyonu

Makalenin kodu, verisi ve donanım kayıtları:

> A. Bazman, P. Özkan Bakbak, V. G. Böcekçi, M. Peker, B. A. Koşar, "IBM Heron İşlemcilerinde QAOA ile Enerji ve Tehdit Duyarlı İki İHA'lı Rota Optimizasyonu: Kodlama Seçimi, Devre Boyutu ve Ayrıştırma," Marmara Üniversitesi, 2026 (hazırlık aşamasında).

Taşıma kapasitesi, yüke bağlı enerji tüketimi ve statik tehdit bölgesi içeren iki İHA'lı teslimat problemi, rota seçimi (küme bölümleme) QUBO'su olarak yazılır ve IBM Heron işlemcilerinde (ibm_marrakesh, ibm_fez) QAOA ile çözülür. Depo, makaledeki tüm tablo ve şekilleri üreten betikleri, gerçek donanım koşularının iş kimliklerini ve ham ölçüm sayımlarını içerir.

## Klasör yapısı

```
src/            Kod tabanı: örnekler, klasik kesin çözücüler (tam sayım, MILP), QUBO kodlamaları,
                QAOA (durum vektörü ve Qiskit), ayrıştırma, IBM bağlantısı, istatistik
experiments/    Deneyler e01–e14, e18 (python -m experiments.eNN_... ile çalışır)
eNN_*.py        Kök dizindeki sonraki analizler (e13–e22; python eNN_....py ile çalışır)
tests/          Birim testleri (pytest)
data/           MDRP-P örnekleri ve parametreleri, Darlan yasak bölge şablonu
results/        Tüm çıktı CSV/PNG dosyaları; qpu_logs/ ve qpu_2026_10_24/ altında ham sayımlar (JSON)
iha_rota_gui/   PySide6 grafik arayüzü (derinlik taraması ve 30 Ekim tekrarı bununla gönderildi);
                qpu_2026_10_24/ ve qpu_2026_10_30/ altında ham sayımlar
```

## Kurulum

Python 3.10+ önerilir.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest tests
```

Makaledeki sonuçlar Qiskit 2.6.1, qiskit-ibm-runtime 0.51.0 ve qiskit-aer 0.17.2 ile elde edilmiştir.

## Deneyler ve makaledeki karşılıkları

| Betik | Konu | Makale |
|---|---|---|
| `experiments/e01_baseline.py` | Klasik kesin çözüm, Şekil 1 | II, Şekil 1 |
| `experiments/e02_qubo_route_selection.py` | Rota seçimi QUBO'su, ceza ağırlıkları | III |
| `experiments/e03_qaoa_ideal.py`, `e04_qaoa_qiskit.py` | Gürültüsüz QAOA, gürültülü simülasyon | IV, V-C |
| `experiments/e05_qpu_batch.py` | Tekrarlı QPU koşuları (yoğun kodlama, kesirli RZZ) | Tablo III, V-C |
| `experiments/e06_sparse_mitigation.py` | Seyrek kodlama, DD + Pauli twirling | Tablo III, V-C |
| `experiments/e07_pruned.py` | Budanmış kodlama | Tablo III, V-C |
| `experiments/e09_encodings.py` | Konum/kenar/rota seçimi kodlamalarının boyutu | Tablo II |
| `experiments/e10_generalize.py` | Doğrudan yaklaşımın genellenmesi | V-E |
| `experiments/e11_decompose.py` | İki aşamalı ayrıştırma, aşama 1 QPU'da | V-F, Tablo IV |
| `e13_sa.py`, `e14_sa.py` | Benzetimli tavlama karşılaştırması | V-G, Tablo V |
| `e16_kapi_uyumu.py` | Devre boyutu – başarı kaybı uyumu | V-B, Şekil 2 |
| `e17_heterojenlik.py` | Koşular arası aşırı yayılım (φ) | IV, Tablo III, V-D, V-E |
| `e18_kesin_cozum.py` (`experiments/`) | Kesin klasik çözüm süreleri | II, V-F |
| `e20_lambda.py` | Aşama-1 yük dengesi ağırlığı λ taraması | III-D |
| `e21_sekil3_tekrar.py` | ibm_fez derinlik taraması ve 30 Ekim tekrarı | V-D, Şekil 3 |
| `e22_sekil3.py` | Şekil 3'ün son çizimi (e21 ile aynı veri) | Şekil 3 |

QPU gönderen betikler varsayılan olarak yalnızca plan yazdırır; gerçek gönderim için `--submit` ve onay gerekir. IBM Quantum hesabı `qiskit_ibm_runtime.QiskitRuntimeService.save_account(...)` ile yerel olarak kaydedilmelidir; depoda kimlik bilgisi bulunmaz. `e11_decompose.py --submit` ayrıca kota denetimi için depoda yer almayan `tools/kota.py` dosyasını bekler; özet ve simülasyon kipleri (`--summarize`, `--sim-only`) onsuz çalışır.

## Donanım kayıtları

Her IBM işinin kimliği ilgili CSV'de (`job_id` veya `is_id` sütunu), ham ölçüm sayımları (bit dizisi → adet) JSON dosyalarındadır:

- `results/qpu_logs/` — e04–e07, e10, e11 (ibm_marrakesh, 17–21 Ekim 2026)
- `results/qpu_2026_10_24/`, `iha_rota_gui/qpu_2026_10_24/` — ibm_fez derinlik taraması (24 Ekim 2026)
- `iha_rota_gui/qpu_2026_10_30/qpu_indirilen/` — ibm_fez p = 1, 2 tekrarı, 3 × 4000 ölçüm (30 Ekim 2026); özet `results/gui_olcumler.csv`

Kayıtlar IBM'den yeniden indirilebilir: `python iha_rota_gui/araclar/ibm_sonuclari_indir.py --tarih 2026-10-30 --optimum 0010000010`.

## Grafik arayüz

```
cd iha_rota_gui
pip install -r requirements.txt
python main.py
```

Arayüz kod tabanını (`src/`) bir üst klasörden bulur. IBM API anahtarı arayüzde girilir ve dosyaya yazılmaz.

## Üçüncü taraf veriler

- **MDRP-P** (`data/mdrp/`): S. Ercan Cömert ve S. Kır, "MDRP-P benchmark dataset for multi-objective drone routing problems," Mendeley Data, V1, 2026, https://doi.org/10.17632/ygxgwrfmvp.1
- **Darlan yasak bölge şablonu** (`data/darlan/`): D. Darlan, O. S. Ajani, A. Paul ve R. Mallipeddi, "A multi-objective benchmark for UAV path planning with baseline results," Swarm Evol. Comput., vol. 96, 101968, 2025.

Bu veriler kendi lisanslarına tabidir; MIT lisansı yalnızca bu depodaki kodu kapsar.

## Lisans

Kod MIT lisansıyla dağıtılır (bkz. `LICENSE`).
