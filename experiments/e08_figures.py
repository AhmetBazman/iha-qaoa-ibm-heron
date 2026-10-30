"""Deney 8: Tüm QPU sonuçlarından tez/makale şekilleri ve ana tablo (kota harcamaz).

Girdi : results/e05_ozet.csv, e06_ozet.csv, e07_ozet.csv
        (önce ilgili deneylerde --summarize çalıştırılmış olmalı)
Çıktı : results/sekil1_kapi_butcesi.png   — QPU/ideal oranı ↔ iki-qubit kapı sayısı
        results/sekil2_basari_gelisimi.png — kodlama tercihlerinin tek ölçüm başarısına etkisi
        results/ana_tablo.csv              — tüm yapılandırmalar tek tabloda

Çalıştırma:  python -m experiments.e08_figures  [--results KLASÖR]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

# Sabit renk sırası (kategorik): yoğun, seyrek, budanmış
ENC_COLORS = {"yoğun": "#2a78d6", "seyrek": "#eb6834", "budanmış": "#1baf7a"}
GRAY, INK, MUTED, GRID = "#9a9993", "#2b2b2a", "#6f6e69", "#e3e2dc"
N_LABEL = {"4d": "4 düğüm", "5d": "5 düğüm", "6d": "6 düğüm"}


def _f(x):
    return float(x)


def load_rows(res: Path) -> list[dict]:
    rows = []
    p = res / "e05_ozet.csv"
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf8")):
            P, k = _f(r["P_opt_ort"]), _f(r["rastgeleye_kazanc"])
            rows.append({"deney": "e05", "ornek": r["ornek"], "p": int(r["p"]), "kodlama": "yoğun",
                         "kapi": "standart" if r["kapi"] == "standard" else "fractional",
                         "azaltma": "yok", "iki_qubit": _f(r["iki_qubit_kapi_ort"]), "P": P,
                         "lo": _f(r["P_opt_GA_alt"]), "hi": _f(r["P_opt_GA_ust"]),
                         "ideal": _f(r["P_opt_ideal"]), "rastgele": P / k if k else float("nan")})
    p = res / "e06_ozet.csv"
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf8")):
            P, k = _f(r["P_opt_ort"]), _f(r["rastgeleye_kazanc"])
            rows.append({"deney": "e06", "ornek": r["ornek"], "p": int(r["p"]),
                         "kodlama": "yoğun" if r["kodlama"] == "yogun" else "seyrek",
                         "kapi": "standart",
                         "azaltma": "DD+twirling" if r["hata_azaltma"] == "dd_twirl" else "yok",
                         "iki_qubit": _f(r["iki_qubit_kapi_ort"]), "P": P,
                         "lo": _f(r["P_opt_GA_alt"]), "hi": _f(r["P_opt_GA_ust"]),
                         "ideal": _f(r["P_opt_ideal"]), "rastgele": P / k if k else float("nan")})
    p = res / "e07_ozet.csv"
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf8")):
            P, k = _f(r["P_opt_ort"]), _f(r["rastgeleye_kazanc"])
            rows.append({"deney": "e07", "ornek": r["ornek"], "p": int(r["p"]), "kodlama": "budanmış",
                         "kapi": "standart", "azaltma": "yok", "iki_qubit": _f(r["iki_qubit_kapi_ort"]),
                         "P": P, "lo": _f(r["GA_alt"]), "hi": _f(r["GA_ust"]),
                         "ideal": _f(r["P_opt_ideal"]), "rastgele": P / k if k else float("nan")})
    for r in rows:
        r["oran"] = r["P"] / r["ideal"] if r["ideal"] else float("nan")
        r["kazanc"] = r["P"] / r["rastgele"] if r["rastgele"] else float("nan")
    return rows


def _style(ax):
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def figure1(rows, out: Path):
    """Kapı bütçesi: QPU'nun idealden koruduğu pay ↔ iki-qubit kapı sayısı."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    base = [r for r in rows if r["kapi"] == "standart" and r["azaltma"] == "yok"]
    other = [r for r in rows if r not in base]
    for r in other:
        ax.scatter(r["iki_qubit"], r["oran"], s=46, facecolor="white", edgecolor=GRAY, lw=1.4, zorder=2)
    for enc, col in ENC_COLORS.items():
        pts = [r for r in base if r["kodlama"] == enc]
        if not pts:
            continue
        for r in pts:
            ax.errorbar(r["iki_qubit"], r["oran"],
                        yerr=[[r["oran"] - r["lo"] / r["ideal"]], [r["hi"] / r["ideal"] - r["oran"]]],
                        fmt="none", ecolor=col, elinewidth=1.2, alpha=0.6, zorder=2)
        ax.scatter([r["iki_qubit"] for r in pts], [r["oran"] for r in pts], s=58, color=col,
                   edgecolor="white", lw=1.5, zorder=3, label=f"{enc} kodlama")
    ax.scatter([], [], s=46, facecolor="white", edgecolor=GRAY, lw=1.4,
               label="doğal RZZ veya DD+twirling")
    import numpy as np
    g = np.array([r["iki_qubit"] for r in base]); y = np.array([r["oran"] for r in base])
    ok = y > 0
    if ok.sum() >= 3:                       # oran ≈ a·exp(−g/g0), log-uzayda en küçük kareler
        b1, b0 = np.polyfit(g[ok], np.log(y[ok]), 1)
        g0 = -1 / b1
        xs = np.linspace(0, 700, 200)
        ax.plot(xs, np.exp(b0 + b1 * xs), color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1,
                label=f"üstel uyum (yarılanma ≈ {g0 * np.log(2):.0f} kapı)")
    ax.set_xlim(0, 700); ax.set_ylim(0, 1.1)
    ax.set_xlabel("İki-qubit kapı sayısı (transpile sonrası, ibm_marrakesh)", color=INK, fontsize=10)
    ax.set_ylabel("QPU P(opt) / ideal P(opt)", color=INK, fontsize=10)
    ax.set_title("İki-qubit kapı arttıkça QPU, ideal başarının daha azını koruyor",
                 loc="left", fontsize=11.5, color=INK, pad=12)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def best_per(rows, ornek, enc):
    c = [r for r in rows if r["ornek"] == ornek and r["kodlama"] == enc
         and r["kapi"] == "standart" and r["azaltma"] == "yok"]
    if enc == "yoğun" and any(r["deney"] == "e06" for r in c):
        c = [r for r in c if r["deney"] == "e06"]      # seyrek ile aynı oturum
    return max(c, key=lambda r: r["P"]) if c else None


def _pct(x):
    return "%" + f"{100 * x:.2f}".replace(".", ",")


def figure2(rows, out: Path):
    """Kodlama tercihleri tek ölçüm başarısını nasıl değiştirdi (gerçek QPU)."""
    insts = [o for o in ("4d", "5d", "6d") if any(r["ornek"] == o for r in rows)]
    encs = list(ENC_COLORS)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    width = 0.24
    for gi, o in enumerate(insts):
        rnd = [r["rastgele"] for r in rows if r["ornek"] == o and r["rastgele"] == r["rastgele"]]
        best_r = None
        for ei, enc in enumerate(encs):
            r = best_per(rows, o, enc)
            if r is None:
                continue
            x = gi + (ei - 1) * width
            col = ENC_COLORS[enc]
            ax.errorbar(x, r["P"], yerr=[[r["P"] - max(r["lo"], 1e-6)], [r["hi"] - r["P"]]],
                        fmt="none", ecolor=col, elinewidth=1.4, capsize=0, zorder=2)
            ax.scatter(x, r["P"], s=70, color=col, edgecolor="white", lw=1.5, zorder=3,
                       label=f"{enc} kodlama" if gi == 0 or not ax.get_legend_handles_labels()[1].count(f"{enc} kodlama") else None)
            if r["rastgele"] == r["rastgele"]:
                ax.hlines(r["rastgele"], x - 0.09, x + 0.09, colors=GRAY, lw=2, zorder=2)
            ax.annotate(f"{_pct(r['P'])}\np={r['p']}", (x, r["hi"]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
            best_r = r if best_r is None or r["P"] > best_r["P"] else best_r
    ax.plot([], [], color=GRAY, lw=2, label="aynı kodlamada rastgele tahmin")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 0.15)
    ax.set_xticks(range(len(insts)))
    ax.set_xticklabels([N_LABEL[o] for o in insts], fontsize=10, color=INK)
    ax.set_ylabel("Tek ölçümde doğru rota olasılığı (log)", color=INK, fontsize=10)
    ax.set_title("Kodlama tercihleri 5 düğümde gerçek QPU başarısını ≈13 kat artırdı",
                 loc="left", fontsize=11.5, color=INK, pad=12)
    _style(ax)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        if ll and ll not in seen:
            seen[ll] = hh
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=8.5, loc="lower right", ncol=1)
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)


def write_table(rows, out: Path):
    cols = ["deney", "ornek", "p", "kodlama", "kapi", "azaltma", "iki_qubit", "P", "lo", "hi",
            "ideal", "oran", "rastgele", "kazanc"]
    rows = sorted(rows, key=lambda r: (r["ornek"], r["kodlama"], r["kapi"], r["azaltma"], r["p"], r["deney"]))
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    res = Path(args.results)
    rows = load_rows(res)
    if not rows:
        raise SystemExit("Özet dosyası bulunamadı: önce e05/e06/e07 --summarize çalıştırın.")
    figure1(rows, res / "sekil1_kapi_butcesi.png")
    figure2(rows, res / "sekil2_basari_gelisimi.png")
    write_table(rows, res / "ana_tablo.csv")
    print(f"{len(rows)} yapılandırma. Yazıldı: sekil1_kapi_butcesi.png, "
          f"sekil2_basari_gelisimi.png, ana_tablo.csv ({res})")


if __name__ == "__main__":
    main()
