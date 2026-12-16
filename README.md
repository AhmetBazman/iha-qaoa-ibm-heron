# Energy- and Threat-Aware Two-UAV Route Optimization with QAOA on IBM Heron Processors

Code, data and hardware records for the manuscript:

> A. Bazman, B. A. Koşar, M. Peker, V. G. Böcekçi, P. Özkan Bakbak, "Energy- and Threat-Aware Two-UAV Route Optimization with QAOA on IBM Heron Processors: Encoding Choice, Circuit Size, and Decomposition," Marmara University, 2026 (submitted).

A two-UAV delivery problem with payload capacity, load-dependent energy consumption and a static threat zone is written as a route-selection (set-partitioning) QUBO and solved with QAOA on IBM Heron processors (ibm_marrakesh, ibm_fez). The repository contains the scripts that produce the reported values, tables and figures, the IBM job IDs (CSV files) and the raw measurement counts (JSON logs).

The scripts, their comments and the rest of this README are in Turkish. Scripts for the figures and analyses of the English manuscript:

| Script | Output | Manuscript |
|---|---|---|
| `e34_sekil1_qip.py` | `results/e34_sekil1_qip.png` | Fig. 1 |
| `e35_sekil2_qip.py` | `results/e35_sekil2_qip.png` | Fig. 2 |
| `e36_sekil3_qip.py` | `results/e36_sekil3_qip.png` | Fig. 3 |
| `e37_sekil4_qip.py` | `results/e37_sekil4_qip.png` | Fig. 4 |
| `e16_kapi_uyumu.py`, `e29_kapi_uyumu.py` | `results/e16_kapi_uyumu.csv`, `results/e29_kapi_uyumu.csv` | Sect. 5.2, Table 4, baseline-subtracted ratios in Sect. 5.6 |
| `e17_heterojenlik.py`, `e38_t_referans.py` | `results/e17_heterojenlik.csv`, `results/e38_t_referans.csv` | Sect. 4, Sect. 5.5 |
| `e23_duyarlilik.py` | `results/e23_duyarlilik.csv` | Sensitivity to speed and battery capacity (Sect. 2) |
| `e13_sa.py`, `e14_sa.py` | `results/e13_sa.csv`, `results/e14_sa.csv` | Sect. 5.7, Table 7 |
| `e20_lambda.py` | `results/e20_lambda.csv` | Sect. 3.4, Sect. 5.6 |

Raw counts: `results/qpu_logs/` (ibm_marrakesh, 17–21 October 2026), `results/qpu_2026_10_24/` and `iha_rota_gui/qpu_2026_10_24/` (ibm_fez depth sweep, 24 October 2026), `iha_rota_gui/qpu_2026_10_30/qpu_indirilen/` (ibm_fez repetition, 30 October 2026).

---

Aşağıdaki bölümler Türkçedir; bölüm, tablo ve şekil numaraları makalenin önceki Türkçe taslağına göredir.

## Klasör yapısı

```
src/            Kod tabanı: örnekler, klasik kesin çözücüler (tam sayım, MILP), QUBO kodlamaları,
                QAOA (durum vektörü ve Qiskit), ayrıştırma, IBM bağlantısı, istatistik
experiments/    Deneyler e01–e14, e18 (python -m experiments.eNN_... ile çalışır)
eNN_*.py        Kök dizindeki sonraki analizler (e13–e38; python eNN_....py ile çalışır)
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
| `e23_duyarlilik.py` | Hız × batarya kapasitesi duyarlılık analizi | II |
| `e24_sekil3.py` – `e28_sekil4_en.py` | Ara taslakların şekilleri (Türkçe/İngilizce); `e25` depoda bulunmayan taslak dosyalarını bekler | – |
| `e29_kapi_uyumu.py` | M = 16 grubu hariç uyum, taban düşülmüş korunma oranları | V-B, V-F |
| `e30`–`e33`, `e34`–`e37` `_qip.py` | Dergi biçimindeki şekiller (son hâlleri e34–e37) | Şekil 1–4 |
| `e38_t_referans.py` | Aşırı yayılım düzeltmesinde t(1) referansı | V-E |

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
