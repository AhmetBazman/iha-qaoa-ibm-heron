"""Deney 34: Şekil 1'in (6 düğümlü örnek; yalnız mesafe / tam model) dergi biçimli sürümü (e30'un devamı).

e30'a göre değişen (danışman/hakem 2. tur, madde B4):
  * "8" ve "20" düğüm etiketleri rota çizgisinin üstüne biniyordu; bu iki etiket düğümün altına alındı
    (diğer etiketler e30'daki gibi sağ üstte),
  * iki İHA'nın rotaları yalnız renkle ayrılıyordu; artık çizgi stiliyle de ayrılıyor (1. İHA düz,
    2. İHA kesikli çizgi), böylece ayrım renkten bağımsız okunur. Tek müşterili rota (gidiş-dönüş aynı
    doğru) kesiklerin üst üste binmemesi için bir kez çizilir.
Çizilen veriler (koordinatlar, talepler, tehdit bölgesi, en iyi rotalar, uzunluklar) e30 ile aynıdır.

Aşağıdaki açıklama e30'dan aynen devralınmıştır:

Amaç: Springer "Quantum Information Processing" şekil kuralları — şeklin içinde başlık yok, yazılar
sans-serif (Arial), en az 600 dpi, paneller küçük harfle (a, b) etiketli.

e25'e göre değişen: e25 görseli yeniden çizmiyor, eski taslaktaki hazır PNG'yi (1035 × 555 piksel,
300 dpi, serif yazı, şeklin içinde "(a) Distance only (148.8 km)" / "(b) Full model (158.5 km)"
başlıkları) aynen çıkarıyordu; o görseli üreten betik depoda yoktur. Bu betik şekli aynı veriden
yeniden çizer:

  * örnek: MDRP-P n21-k2, depo + müşteriler {4, 8, 17, 18, 20} (experiments.common.named_instance("6d");
    tehdit bölgesi Darlan terrainStruct_c_70_40_nofly, örneğin sınır kutusuna ölçekli),
  * rotalar: src.classical.brute_force ile "distance" ve "energy" (tehdit cezası + enerji) seviyeleri
    (e01_baseline'daki 1. ve 4. senaryo),
  * panel başlıkları şeklin içinden kaldırıldı; yalnız kalın "a" ve "b" etiketleri var. Başlıklardaki
    bilgi (yalnız mesafe: 148,8 km; tam model: 158,5 km) şekil altyazısına taşınır,
  * yazı tipi Arial, 600 dpi.

Çizilen değerler (düğüm koordinatları, talepler, tehdit bölgesi, en iyi rotalar) değişmez; betik rota
uzunluklarının 148,8 ve 158,5 km, tam modelde tehdit bölgesi içindeki uzunluğun 10,6 km olduğunu
doğrular. e25 çıktılarının üzerine yazılmaz.

Çıktılar: results/e34_sekil1_qip.csv (çizilen rotalar ve uzunluklar) ve results/e34_sekil1_qip.png.

Çalıştırma (proje kökünden, .venv):  python e34_sekil1_qip.py
"""
from __future__ import annotations

import csv
from pathlib import Path

from experiments.common import LEVEL_CFG, named_instance
from src.classical import brute_force, check_solution

RESULTS = Path(__file__).resolve().parent / "results"
DPI = 600
ROUTE_COLORS = ["#2a78d6", "#1baf7a"]          # e25 görselindeki rota renkleri (mavi, yeşil)
ZONE_EDGE, ZONE_FACE = "#eb6834", "#f8dcd2"    # e25 görselindeki tehdit bölgesi renkleri
INK, FRAME = "#2b2b2a", "#e0e0db"
PANELS = [("a", "distance"), ("b", "energy")]
ROUTE_STYLES = ["-", (0, (4, 2))]              # 1. İHA: düz çizgi; 2. İHA: kesikli çizgi
# Etiket kaydırmaları (punto; x, y, yatay hizalama). Varsayılan sağ üst; 8 ve 20 rota çizgisine
# bindiği için düğümün altına alındı.
LABEL_OFFSET = {"8": (0, -14, "center"), "20": (0, -15, "center")}
LABEL_DEFAULT = (5, 5, "left")


def solve():
    inst = named_instance("6d")
    out = []
    for etiket, seviye in PANELS:
        cfg = LEVEL_CFG[seviye]
        bf = brute_force(inst, cfg)
        assert bf["status"] == "optimal", (seviye, bf["status"])
        chk = check_solution(inst, bf["orders"], cfg)
        out.append({"panel": etiket, "seviye": seviye, "orders": bf["orders"], "maliyet": bf["cost"],
                    "uzunluk_km": chk["length"], "tehdit_km": sum(r.threat for r in chk["routes"])})
    return inst, out


def plot(inst, sols, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 9,
                         "hatch.linewidth": 1.2})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.05), dpi=DPI)
    dmax = float(inst.demand.max())
    for ax, s in zip(axes, sols):
        for z in inst.threats:
            ax.add_patch(Circle((z.cx, z.cy), z.r, facecolor=ZONE_FACE, edgecolor=ZONE_EDGE, hatch="//",
                                lw=1.2, zorder=1))
        for k, order in enumerate(s["orders"]):
            xy = inst.coords[[0, *order, 0]]
            if len(order) == 1:
                # tek müşterili rota gidiş-dönüşte aynı doğruyu izler; iki kez çizilirse kesikler üst üste
                # binip düz çizgi gibi görünür, bu yüzden doğru bir kez çizilir
                xy = xy[:2]
            ax.plot(xy[:, 0], xy[:, 1], linestyle=ROUTE_STYLES[k % 2], lw=2.0, color=ROUTE_COLORS[k % 2],
                    zorder=2, solid_capstyle="round", dash_capstyle="butt")
        # işaretçi alanı ∝ talep (altyazı: "marker size ∝ demand")
        sizes = [25 + 75 * float(inst.demand[i]) / dmax for i in range(1, inst.n)]
        ax.scatter(*inst.coords[1:].T, s=sizes, color="white", edgecolor=INK, lw=1.2, zorder=3)
        ax.scatter(*inst.coords[0], s=90, marker="s", color=INK, zorder=3)
        for i in range(1, inst.n):
            x, y = inst.coords[i]
            dx, dy, ha = LABEL_OFFSET.get(str(inst.label(i)), LABEL_DEFAULT)
            ax.annotate(inst.label(i), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9,
                        color="black", zorder=4, ha=ha)
        ax.text(0.0, 1.03, s["panel"], transform=ax.transAxes, fontsize=10, fontweight="bold",
                ha="left", va="bottom", color="black")
        ax.set_aspect("equal")
        ax.margins(0.12)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FRAME); sp.set_linewidth(1.0)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.92, wspace=0.04)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    inst, sols = solve()
    # e25 görselindeki başlıklarla ve makale metnindeki sayılarla tutarlılık
    assert f"{sols[0]['uzunluk_km']:.1f}" == "148.8", sols[0]["uzunluk_km"]
    assert f"{sols[1]['uzunluk_km']:.1f}" == "158.5", sols[1]["uzunluk_km"]
    assert f"{sols[1]['tehdit_km']:.1f}" == "10.6", sols[1]["tehdit_km"]
    out = RESULTS / "e34_sekil1_qip.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "seviye", "rotalar", "maliyet", "uzunluk_km", "tehdit_km"])
        w.writeheader()
        for s in sols:
            w.writerow({"panel": s["panel"], "seviye": s["seviye"],
                        "rotalar": " | ".join("D-" + "-".join(inst.label(c) for c in o) + "-D"
                                              for o in s["orders"]),
                        "maliyet": round(s["maliyet"], 3), "uzunluk_km": round(s["uzunluk_km"], 3),
                        "tehdit_km": round(s["tehdit_km"], 3)})
    fig = RESULTS / "e34_sekil1_qip.png"
    plot(inst, sols, fig)
    for s in sols:
        print(s["panel"], s["seviye"], s["orders"], f"uzunluk {s['uzunluk_km']:.3f} km",
              f"tehdit {s['tehdit_km']:.3f} km", f"maliyet {s['maliyet']:.3f}")
    print(out)
    print(fig)


if __name__ == "__main__":
    main()
