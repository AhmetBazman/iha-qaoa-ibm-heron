"""Deney 19: Şekil 3 (ibm_fez derinlik taraması), aşırı yayılım düzeltmeli aralıklarla.

e17'nin devamı: v4'te Şekil 3'teki birleşik Wilson aralıkları φ ile düzeltilmemişti
(üreten betik bulunamadı). Bu betik şekli aynı düzenle yeniden üretir; birleşik donanım
P(opt) aralıkları Tablo III ile aynı yöntemle (e17 `heterogeneity` + `adjusted_wilson`:
φ = max(1, χ²/(r − 1)), isabet ve ölçüm φ'ye bölünerek Wilson) hesaplanır.

Veri (yalnızca mevcut CSV; QPU'ya gönderim yok):
  * qpu_6d_budanmis_M10_p123.csv — 6 düğüm, budanmış M=10, ibm_fez, p ∈ {1, 2, 3} × 3 koşu × 1024 ölçüm

Çıktılar: results/e19_sekil3.csv ve makalenin Şekil 3'ü (results/sekil3_derinlik_taramasi.png).

Çalıştırma:  python e19_sekil3.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from e17_heterojenlik import adjusted_wilson, heterogeneity
from src.stats import wilson

RESULTS = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------------
def load_sweep():
    """p → {"kosular": [(isabet, ölçüm)], "kapi": [iki-qubit kapı], "ideal": P_ideal}."""
    sweep = defaultdict(lambda: {"kosular": [], "kapi": [], "ideal": None})
    with open(RESULTS / "qpu_6d_budanmis_M10_p123.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = sweep[int(r["p"])]
            d["kosular"].append((int(r["optimum_sayisi"]), int(r["shots"])))
            d["kapi"].append(int(r["iki_qubit_kapi"]))
            d["ideal"] = float(r["P_opt_ideal"])
    return dict(sorted(sweep.items()))


def summarize(sweep):
    rows = []
    for p, d in sweep.items():
        ks, ns = zip(*d["kosular"])
        k, n = sum(ks), sum(ns)
        chi2, df, pval, phi = heterogeneity(ks, ns)
        lo, hi = wilson(k, n)
        alo, ahi = adjusted_wilson(k, n, phi)
        rows.append({"p": p, "kosu": len(ks), "ort_iki_qubit_kapi": round(sum(d["kapi"]) / len(d["kapi"]), 1),
                     "toplam_optimum": k, "toplam_shots": n, "P_opt_birlesik": round(k / n, 5),
                     "P_opt_ideal": d["ideal"], "chi2": round(chi2, 2), "sd": df, "p_degeri": f"{pval:.3g}",
                     "phi": round(phi, 2), "GA95_alt": round(lo, 5), "GA95_ust": round(hi, 5),
                     "GA95_phi_alt": round(alo, 5), "GA95_phi_ust": round(ahi, 5),
                     "kosu_P_opt": " / ".join(f"{a / b:.5f}" for a, b in d["kosular"])})
    return rows


# --------------------------------------------------------------------------
def plot(sweep, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "serif", "font.size": 13, "axes.formatter.use_locale": False})
    fig, ax = plt.subplots(figsize=(6.9, 4.2), dpi=150)
    ps = [r["p"] for r in rows]
    x = list(range(len(ps)))
    ax.plot(x, [r["P_opt_ideal"] for r in rows], "-o", c="#ee6a2c", lw=2.2, ms=9, zorder=3,
            label="İdeal (gürültüsüz)")
    ax.axhline(1 / 1024, ls="--", c="0.55", lw=1.5, zorder=1, label="Düzgün rastgele")
    for xi, p in zip(x, ps):
        runs = [k / n for k, n in sweep[p]["kosular"]]
        offs = [-0.1, 0.1, 0.2][:len(runs)]  # birleşik işaretçinin arkasında koşu kalmasın
        ax.scatter([xi + o for o in offs], runs, s=28, c="#2a72d5", alpha=0.4, lw=0, zorder=2)
    y = [r["P_opt_birlesik"] for r in rows]
    err = [[r["P_opt_birlesik"] - r["GA95_phi_alt"] for r in rows],
           [r["GA95_phi_ust"] - r["P_opt_birlesik"] for r in rows]]
    ax.errorbar(x, y, yerr=err, fmt="-o", c="#2a72d5", lw=2.2, ms=9, capsize=5, capthick=2, elinewidth=2,
                zorder=4, label="ibm_fez, birleşik (%95 GA, φ-düzeltmeli)")
    ax.set_xticks(x, [f"p={r['p']}\n{r['ort_iki_qubit_kapi']:.0f} kapı" for r in rows])
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.set_ylim(0, 0.055)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",") if v else "0"))
    ax.set_ylabel("P(opt)")
    ax.grid(color="0.9"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=11.5, handletextpad=0.5)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    sweep = load_sweep()
    rows = summarize(sweep)
    out = RESULTS / "e19_sekil3.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'p':>2} {'kapı':>6} {'k/N':>9} {'P(opt)':>8} {'φ':>5}  {'Wilson %95':>16}  {'φ-düzeltmeli':>16}")
    for r in rows:
        print(f"{r['p']:>2} {r['ort_iki_qubit_kapi']:>6} {r['toplam_optimum']:>4}/{r['toplam_shots']:<4} "
              f"{r['P_opt_birlesik']:>8.5f} {r['phi']:>5}  {r['GA95_alt']:.5f}–{r['GA95_ust']:.5f}  "
              f"{r['GA95_phi_alt']:.5f}–{r['GA95_phi_ust']:.5f}")
    fig = RESULTS / "sekil3_derinlik_taramasi.png"
    plot(sweep, rows, fig)
    print(f"\n{out}\n{fig}")


if __name__ == "__main__":
    main()
