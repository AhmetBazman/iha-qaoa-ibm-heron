"""e36_sekil3_qip.py: e32_sekil3_qip.py kopyası. Tek fark: şekil içi yazılardaki tek harfli değişkenler mathtext ile italik (P(opt) içindeki P, p, φ); 'opt' ve birimler düz. Veri, hesaplar, renkler, boyut, Arial, 600 dpi ve CSV içeriği aynı; çıktı adları results/e36_sekil3_qip.csv ve .png. Aşağıdaki açıklama e32_sekil3_qip.py dosyasından aynen alınmıştır (içindeki çıktı adları yeni adlara çevrilmiştir).

Deney 32: Şekil 3'ün (derinlik taraması) dergi biçimli sürümü (e27'nin devamı).

e27'ye göre değişen (Springer "Quantum Information Processing" şekil kuralları): yazı tipi serif
yerine sans-serif (Arial), çözünürlük 150 yerine 600 dpi, çıktı adları results/e36_sekil3_qip.csv ve
results/e36_sekil3_qip.png. e27'deki "1000 piksel genişliğe beyaz pay ekleme" adımı kaldırıldı (yeni
belgede resim çerçevesi kısıtı yok). Şeklin içinde başlık yoktur. Veri, hesaplar, renkler, etiket
metinleri ve çizilen değerler e27 ile aynıdır; CSV içeriği e27 CSV'siyle aynıdır. e27 çıktılarının
üzerine yazılmaz.

e27 açıklaması: Şekil 3'ün İngilizce sürümü (e24'ün devamı).

e24'e göre değişen: yalnız şeklin etiket metinleri İngilizce ve ondalık ayırıcı nokta; çıktı
adları results/e27_sekil3_en.csv ve results/e27_sekil3_en.png. Veri, hesaplar, renkler, boyut
(1000 × 598 piksel) ve çizimin geri kalanı e24 ile aynıdır; CSV içeriği e24 CSV'siyle aynıdır.
e24 çıktılarının üzerine yazılmaz. Türkçe görsel Matplotlib 3.6.3 (sistem Python 3.10) ile
üretilmişti; bu betik de aynı ortamda çalıştırılır.

    "İdeal (gürültüsüz)"  → "Ideal (noiseless)"
    "Düzgün rastgele"     → "Uniform random"
    "ibm_fez, Tarama A (3 × 1024; %95 GA, φ-düzeltmeli)" → "ibm_fez, Sweep A (3 × 1024; 95% CI, φ-adjusted)"
    "ibm_fez, Tarama B (3 × 4000; %95 GA, φ-düzeltmeli)" → "ibm_fez, Sweep B (3 × 4000; 95% CI, φ-adjusted)"
    "p=1 / 123 kapı"      → "p=1 / 123 gates"

e24 açıklaması: Şekil 3, lejant adları "Tarama A" / "Tarama B" (e22'nin devamı).

e22'ye göre değişen: yalnız lejant metni — makale metninde tarihler yerine kullanılan adlarla
uyumlu olsun diye "ibm_fez, 24 Ekim" → "ibm_fez, Tarama A" ve "ibm_fez, 30 Ekim tekrarı" →
"ibm_fez, Tarama B". Veri, hesaplar ve çizimin geri kalanı e22 ile aynıdır. Çıktılar e22'nin
dosyalarının üzerine yazılmaz (results/e24_sekil3.csv, results/e24_sekil3.png).

e22 açıklaması: lejant ideal eğriyle çakışmasın diye y ekseni 0,07'ye uzatıldı ve lejant iki
sütunlu, eğrinin üstüne alındı.

e21 açıklaması:

e19'a göre değişen: 24 Ekim taraması (p ∈ {1, 2, 3} × 3 koşu × 1024 ölçüm) şekilde aynen kalır;
6 gün sonra aynı yapılandırmayla yapılan p ∈ {1, 2} × 3 koşu × 4000 ölçüm tekrarı ayrı işaretle
(boş kare) eklenir. İki tarih birleştirilmez; her biri kendi içinde e17 yöntemiyle
(φ = max(1, χ²/(r − 1)), isabet ve ölçüm φ'ye bölünüp yuvarlanarak Wilson) özetlenir.
Tekrar için p = 1 / p = 2 karşılaştırması (Fisher, koşu düzeyinde Welch) ve tek koşuların
gürültüsüz değere göre iki taraflı binom testi de raporlanır.

Veri (yalnızca mevcut CSV'ler; QPU'ya gönderim yok):
  * qpu_6d_budanmis_M10_p123.csv — 24 Ekim taraması (ibm_fez)
  * gui_olcumler.csv — 30 Ekim tekrarı (grafik arayüz kaydı; ibm_fez, 6d, budanmış M=10, 4000 ölçüm)

Çıktılar: results/e27_sekil3_en.csv ve makalenin İngilizce sürümünün Fig. 3'ü
(results/e27_sekil3_en.png).

Çalıştırma:  python e36_sekil3_qip.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from scipy import stats

from e17_heterojenlik import adjusted_wilson, heterogeneity
from src.stats import wilson

RESULTS = Path(__file__).resolve().parent / "results"
TARAMA, TEKRAR = "2026-10-24", "2026-10-30"
DPI = 600  # dergi kuralı: en az 600 dpi


# --------------------------------------------------------------------------
def _new():
    return defaultdict(lambda: {"kosular": [], "kapi": [], "ideal": None})


def load_sweep():
    """24 Ekim taraması: p → {"kosular": [(isabet, ölçüm)], "kapi": [...], "ideal": P_ideal}."""
    sweep = _new()
    with open(RESULTS / "qpu_6d_budanmis_M10_p123.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = sweep[int(r["p"])]
            d["kosular"].append((int(r["optimum_sayisi"]), int(r["shots"])))
            d["kapi"].append(int(r["iki_qubit_kapi"]))
            d["ideal"] = float(r["P_opt_ideal"])
    return dict(sorted(sweep.items()))


def load_repeat():
    """30 Ekim tekrarı (grafik arayüz kaydı), aynı yapılandırmayla süzülerek."""
    rep = _new()
    with open(RESULTS / "gui_olcumler.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not (r["zaman"].startswith(TEKRAR) and r["yontem"] == "QPU" and "ibm_fez" in r["kaynak"]
                    and r["ornek"] == "6d" and r["kodlama"] == "budanmis" and r["M"] == "10"
                    and r["amac"] == "cvar" and r["alpha"] == "0.1" and r["shots"] == "4000"):
                continue
            d = rep[int(r["p"])]
            d["kosular"].append((int(r["optimum_sayisi"]), int(r["shots"])))
            d["kapi"].append(int(r["iki_qubit_kapi"]))
            d["ideal"] = float(r["P_opt_ideal"])
    return dict(sorted(rep.items()))


def summarize(sweep, tarih):
    rows = []
    for p, d in sweep.items():
        ks, ns = zip(*d["kosular"])
        k, n = sum(ks), sum(ns)
        chi2, df, pval, phi = heterogeneity(ks, ns)
        lo, hi = wilson(k, n)
        alo, ahi = adjusted_wilson(k, n, phi)
        rows.append({"tarih": tarih, "p": p, "kosu": len(ks), "shots": ns[0],
                     "ort_iki_qubit_kapi": round(sum(d["kapi"]) / len(d["kapi"]), 1),
                     "toplam_optimum": k, "toplam_shots": n, "P_opt_birlesik": round(k / n, 5),
                     "P_opt_ideal": d["ideal"], "korunma": round(k / n / d["ideal"], 3),
                     "chi2": round(chi2, 2), "sd": df, "p_degeri": f"{pval:.3g}",
                     "phi": round(phi, 2), "GA95_alt": round(lo, 5), "GA95_ust": round(hi, 5),
                     "GA95_phi_alt": round(alo, 5), "GA95_phi_ust": round(ahi, 5),
                     "kosu_isabet": " / ".join(str(a) for a, _ in d["kosular"]),
                     "kosu_P_opt": " / ".join(f"{a / b:.5f}" for a, b in d["kosular"])})
    return rows


def compare(rep):
    """Tekrarda p = 1 / p = 2 farkı ve tek koşuların gürültüsüz değere göre testi."""
    (k1, n1), (k2, n2) = ([sum(v) for v in zip(*rep[p]["kosular"])] for p in (1, 2))
    fisher = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    welch = stats.ttest_ind(*([a / b for a, b in rep[p]["kosular"]] for p in (1, 2)), equal_var=False).pvalue
    print(f"\nTekrar ({TEKRAR}): p=1 {k1}/{n1} ↔ p=2 {k2}/{n2}; Fisher p-değeri {fisher:.3g}, Welch {welch:.3g}")
    for p, d in rep.items():
        for k, n in d["kosular"]:
            if k / n > d["ideal"]:
                bt = stats.binomtest(k, n, d["ideal"]).pvalue
                print(f"  p={p} koşusu {k}/{n} = {k / n:.5f} > ideal {d['ideal']:.5f}; iki taraflı binom p-değeri {bt:.3g}")
    return fisher, welch


# --------------------------------------------------------------------------
def plot(sweep, rows, rep, rep_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 13, "axes.formatter.use_locale": False})
    fig, ax = plt.subplots(figsize=(6.9, 4.2), dpi=DPI)
    ps = [r["p"] for r in rows]
    x = list(range(len(ps)))
    ax.plot(x, [r["P_opt_ideal"] for r in rows], "-o", c="#ee6a2c", lw=2.2, ms=9, zorder=3,
            label="Ideal (noiseless)")
    ax.axhline(1 / 1024, ls="--", c="0.55", lw=1.5, zorder=1, label="Uniform random")
    for xi, p in zip(x, ps):
        runs = [k / n for k, n in sweep[p]["kosular"]]
        offs = [-0.1, 0.1, 0.2][:len(runs)]  # birleşik işaretçinin arkasında koşu kalmasın
        ax.scatter([xi + o for o in offs], runs, s=28, c="#2a72d5", alpha=0.4, lw=0, zorder=2)
    y = [r["P_opt_birlesik"] for r in rows]
    err = [[r["P_opt_birlesik"] - r["GA95_phi_alt"] for r in rows],
           [r["GA95_phi_ust"] - r["P_opt_birlesik"] for r in rows]]
    ax.errorbar(x, y, yerr=err, fmt="-o", c="#2a72d5", lw=2.2, ms=9, capsize=5, capthick=2, elinewidth=2,
                zorder=4, label="ibm_fez, Sweep A (3 × 1024; 95% CI, $\\varphi$-adjusted)")
    # Tarama B (30 Ekim tekrarı): birleşmez, sola kaydırılmış boş kare
    xr = [ps.index(r["p"]) - 0.32 for r in rep_rows]
    for xi, r in zip(xr, rep_rows):
        runs = [k / n for k, n in rep[r["p"]]["kosular"]]
        ax.scatter([xi - 0.12, xi + 0.1, xi + 0.16][:len(runs)], runs, s=22, marker="s", facecolors="none",
                   edgecolors="#173f7a", alpha=0.5, lw=1.0, zorder=2)
    ax.errorbar(xr, [r["P_opt_birlesik"] for r in rep_rows],
                yerr=[[r["P_opt_birlesik"] - r["GA95_phi_alt"] for r in rep_rows],
                      [r["GA95_phi_ust"] - r["P_opt_birlesik"] for r in rep_rows]],
                fmt="s", c="#173f7a", mfc="white", mew=2, ms=8, capsize=4, capthick=1.6, elinewidth=1.6,
                zorder=5, label="ibm_fez, Sweep B (3 × 4000; 95% CI, $\\varphi$-adjusted)")
    ax.set_xticks(x, [f"$p$={r['p']}\n{r['ort_iki_qubit_kapi']:.0f} gates" for r in rows])
    ax.set_xlim(-0.55, len(x) - 0.7)
    ax.set_ylim(0, 0.07)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if v else "0"))
    ax.set_ylabel("$P$(opt)")
    ax.grid(color="0.9"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9, handletextpad=0.4, ncol=2, columnspacing=0.8)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    # e27'deki beyaz pay ekleme adımı kaldırıldı (bkz. modül açıklaması).


# --------------------------------------------------------------------------
def main():
    sweep, rep = load_sweep(), load_repeat()
    assert sorted(rep) == [1, 2] and all(len(d["kosular"]) == 3 for d in rep.values()), rep.keys()
    for p in rep:  # aynı devre parametreleri: gürültüsüz değerler eşleşmeli
        assert abs(rep[p]["ideal"] - sweep[p]["ideal"]) < 5e-4, (p, rep[p]["ideal"], sweep[p]["ideal"])
    rows, rep_rows = summarize(sweep, TARAMA), summarize(rep, TEKRAR)
    out = RESULTS / "e36_sekil3_qip.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + rep_rows)
    print(f"{'tarih':>10} {'p':>2} {'kapı':>6} {'k/N':>10} {'P(opt)':>8} {'kor.':>5} {'φ':>6}  "
          f"{'Wilson %95':>16}  {'φ-düzeltmeli':>16}")
    for r in rows + rep_rows:
        print(f"{r['tarih']:>10} {r['p']:>2} {r['ort_iki_qubit_kapi']:>6} {r['toplam_optimum']:>4}/{r['toplam_shots']:<5} "
              f"{r['P_opt_birlesik']:>8.5f} {r['korunma']:>5} {r['phi']:>6}  {r['GA95_alt']:.5f}–{r['GA95_ust']:.5f}  "
              f"{r['GA95_phi_alt']:.5f}–{r['GA95_phi_ust']:.5f}")
    compare(rep)
    fig = RESULTS / "e36_sekil3_qip.png"
    plot(sweep, rows, rep, rep_rows, fig)
    print(f"\n{out}\n{fig}")


if __name__ == "__main__":
    main()
