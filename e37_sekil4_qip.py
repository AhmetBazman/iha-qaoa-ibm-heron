"""e37_sekil4_qip.py: e33_sekil4_qip.py kopyası. Tek fark: şekil içi yazılardaki tek harfli değişkenler mathtext ile italik (T); 'opt' ve birimler düz. Veri, hesaplar, renkler, boyut, Arial, 600 dpi ve CSV içeriği aynı; çıktı adları results/e37_sekil4_qip.csv ve .png. Aşağıdaki açıklama e33_sekil4_qip.py dosyasından aynen alınmıştır (içindeki çıktı adları yeni adlara çevrilmiştir).

Deney 33: Şekil 4'ün (ayrıştırma, aşama 1: T = 10 ile optimum bulunma) dergi biçimli sürümü (e28'in devamı).

e28'e göre değişen (Springer "Quantum Information Processing" şekil kuralları): yazı tipi serif
yerine sans-serif (Arial), çözünürlük 300 yerine 600 dpi (2070 × 1200 piksel; fiziksel boyut ve
yerleşim oranları aynı), çıktı adları results/e37_sekil4_qip.csv ve results/e37_sekil4_qip.png;
--dil tr denetim çıktısı results/e33_sekil4_tr_kontrol.png. Şeklin içinde başlık yoktur. Veri (çubuk
yükseklikleri), renkler, etiket metinleri ve düzen e28 ile aynıdır. e28 çıktılarının üzerine
yazılmaz.

e28 açıklaması: Şekil 4'ün İngilizce sürümü.

Makalenin Şekil 4'ünü (docx içindeki word/media/image4.png, 1035 × 600 piksel, 300 dpi) üreten özgün
betik depoda yoktur (görsel Matplotlib 3.11.2 ile başka bir ortamda üretilmiş). Bu betik şekli
results/e11_ozet.csv verisinden yeniden çizer; yalnız etiket metinleri İngilizcedir:

    "Vekil sıralama"            → "Surrogate ranking"
    "Rastgele"                  → "Random"
    "T=10 ile optimum bulunma (%)" → "Optimum found with T=10 (%)"
    "6 düğüm\n(4 qubit)"        → "6 nodes\n(4 qubits)"

Veri (çubuk yükseklikleri), boyut (1035 × 600 piksel), renkler ve düzen Türkçe görselle aynıdır.
Eksen konumu Türkçe görselden ölçülen sabit değerlerle verilir; böylece yerleşim etiket uzunluğuna
bağlı olarak kaymaz. Karşılaştırma için --dil tr seçeneği aynı çizimi Türkçe etiketlerle üretir
(results/e28_sekil4_tr_kontrol.png); bu çıktı makalede kullanılmaz.

Veri (yalnızca mevcut CSV; QPU'ya gönderim yok):
  * e11_ozet.csv — sütunlar qpu_T10, vekil_T10, rastgele_T10 (oran; şekilde yüzde)

Çıktılar: results/e28_sekil4_en.csv (çizilen değerler) ve results/e28_sekil4_en.png.

Çalıştırma:  python e37_sekil4_qip.py [--dil en|tr]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
OLCEK = 2                                       # 300 → 600 dpi
W, H, DPI = 1035 * OLCEK, 600 * OLCEK, 300 * OLCEK  # e28: 1035 × 600 piksel, 300 dpi
# Türkçe görselden ölçülen eksen kutusu (piksel): sol, sağ, üst, alt
AX_L, AX_R, AX_T, AX_B = (v * OLCEK for v in (145.5, 1027.5, 69.5, 489.5))

LABELS = {
    "en": {"qpu": "QPU", "vekil": "Surrogate ranking", "rastgele": "Random",
           "y": "Optimum found with $T$=10 (%)", "x": "{n} nodes\n({q} qubits)"},
    "tr": {"qpu": "QPU", "vekil": "Vekil sıralama", "rastgele": "Rastgele",
           "y": "T=10 ile optimum bulunma (%)", "x": "{n} düğüm\n({q} qubit)"},
}
COLORS = {"qpu": "#2a78d6", "vekil": "#eb6834", "rastgele": "#9a9993"}
INK, SPINE, GRID = "#2b2b2a", "#b9b8b2", "#e9e9e4"


def load():
    rows = []
    with open(RESULTS / "e11_ozet.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            rows.append({"dugum": int(r["dugum"]), "qubit": int(r["dugum"]) - 2,
                         "qpu": 100 * float(r["qpu_T10"]), "vekil": 100 * float(r["vekil_T10"]),
                         "rastgele": 100 * float(r["rastgele_T10"])})
    return rows


def plot(rows, lab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 7, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([AX_L / W, 1 - AX_B / H, (AX_R - AX_L) / W, (AX_B - AX_T) / H])
    bw, step = 0.23, 0.258
    for j, key in enumerate(("qpu", "vekil", "rastgele")):
        xs = [i + (j - 1) * step for i in range(len(rows))]
        # Türkçe görselde çubuklar tam sayıya yuvarlanmış yüzdelerle çizilmiştir (piksel ölçümü:
        # 62, 16, 4); aynı yükseklikler korunur. Yuvarlanmamış değerler CSV'de durur.
        ys = [float(f"{r[key]:.0f}") for r in rows]
        ax.bar(xs, ys, width=bw, color=COLORS[key], lw=0, zorder=3, label=lab[key])
        for x, y in zip(xs, ys):
            # 62,5 → "62", 15,625 → "16", 3,90625 → "4" (Türkçe görseldeki etiketlerle aynı)
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 1.9), textcoords="offset points",
                        ha="center", va="baseline", fontsize=6.7, color="black", zorder=4)
    ax.set_xticks(range(len(rows)), [lab["x"].format(n=r["dugum"], q=r["qubit"]) for r in rows])
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(lab["y"], fontsize=7.9, color="black", labelpad=4.2)
    ax.tick_params(colors=INK, labelsize=7.1, width=1.0, length=3.2, pad=4.0)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE); ax.spines[s].set_linewidth(1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.034), ncol=3, frameon=False, fontsize=6.2,
              handlelength=2.0, handletextpad=0.8, columnspacing=1.0, borderaxespad=0.0)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    from PIL import Image
    im = Image.open(path)
    assert im.size == (W, H), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dil", choices=("en", "tr"), default="en")
    a = ap.parse_args()
    rows = load()
    if a.dil == "en":
        out = RESULTS / "e37_sekil4_qip.csv"
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=["nodes", "qubits", "qpu_T10_pct", "surrogate_T10_pct",
                                              "random_T10_pct"])
            w.writeheader()
            for r in rows:
                w.writerow({"nodes": r["dugum"], "qubits": r["qubit"], "qpu_T10_pct": r["qpu"],
                            "surrogate_T10_pct": r["vekil"], "random_T10_pct": r["rastgele"]})
        fig = RESULTS / "e37_sekil4_qip.png"
    else:
        fig = RESULTS / "e33_sekil4_tr_kontrol.png"
    plot(rows, LABELS[a.dil], fig)
    for r in rows:
        print(f"{r['dugum']:>3} düğüm: QPU {r['qpu']:.1f}  vekil {r['vekil']:.1f}  rastgele {r['rastgele']:.2f}")
    print(fig)


if __name__ == "__main__":
    main()
