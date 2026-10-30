"""Matplotlib tabanlı görev alanı haritası (Qt penceresine gömülür).

Koordinatlar km cinsinden düzlemsel (x, y) değerlerdir; coğrafi enlem/boylam
değildir. Harita eşit eksen ölçekli bir 2B görev alanı olarak çizilir.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

RENK = {
    "depo": "#1f4e79",
    "tehdit": "#d62828",
    "kenar_guvenli": (0.47, 0.51, 0.55, 0.35),
    "kenar_riskli": (0.84, 0.16, 0.16, 0.85),
    "arka": "#f7f9fb",
    "izgara": "#dde3ea",
    "rota": ["#e76f51", "#6a4c93", "#f4a261", "#264653"],
}


def harita_ciz(
    fig: Figure,
    alt_df: pd.DataFrame,
    tehditler: pd.DataFrame,
    kenarlar: Sequence[dict] | None = None,
    rotalar: Sequence[Sequence[int]] | None = None,
    tampon_km: float = 0.0,
    baslik: str = "",
):
    """Figürü temizler ve haritayı baştan çizer.

    Dönüş: (ax, musteri_scatter) – fare üzeri bilgi kutusu için kullanılır.
    """
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_facecolor(RENK["arka"])
    konum = {int(r.dugum_id): (r.x_km, r.y_km) for r in alt_df.itertuples()}
    efsane = []

    # --- Tehdit bölgeleri ---
    for k, t in enumerate(tehditler.itertuples()):
        cx, cy, r = t.tehdit_merkez_x, t.tehdit_merkez_y, t.tehdit_yaricap_km
        if tampon_km > 0:
            ax.add_patch(Circle((cx, cy), r + tampon_km, facecolor=(0.84, 0.16, 0.16, 0.06),
                                edgecolor=(0.84, 0.16, 0.16, 0.6), linestyle="--",
                                linewidth=1, zorder=1))
        for oran, alfa in [(1.0, 0.12), (0.66, 0.14), (0.33, 0.18)]:
            ax.add_patch(Circle((cx, cy), r * oran, facecolor=(0.84, 0.16, 0.16, alfa),
                                edgecolor=RENK["tehdit"] if oran == 1.0 else "none",
                                linewidth=2, zorder=2))
        ax.plot(cx, cy, marker="x", color=RENK["tehdit"], markersize=10,
                markeredgewidth=2.5, zorder=3)
        ax.annotate(f"T{k + 1}\nr={r:.2f} km", (cx, cy), xytext=(0, -12),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=9, color=RENK["tehdit"], zorder=3)
    if len(tehditler):
        efsane.append(Line2D([], [], marker="o", linestyle="", markersize=12,
                             markerfacecolor=(0.84, 0.16, 0.16, 0.3),
                             markeredgecolor=RENK["tehdit"], label="Tehdit bölgesi"))
    if tampon_km > 0:
        efsane.append(Line2D([], [], color=RENK["tehdit"], linestyle="--",
                             label=f"Güvenlik tamponu (+{tampon_km:g} km)"))

    # --- Aday kenarlar ---
    if kenarlar:
        guvenli_var = riskli_var = False
        for k in kenarlar:
            (x1, y1), (x2, y2) = konum[k["i"]], konum[k["j"]]
            if k["tehdit_kesiyor"]:
                ax.plot([x1, x2], [y1, y2], color=RENK["kenar_riskli"], linewidth=1.8,
                        linestyle=":", zorder=4)
                riskli_var = True
            else:
                ax.plot([x1, x2], [y1, y2], color=RENK["kenar_guvenli"], linewidth=1.0,
                        zorder=4)
                guvenli_var = True
        if guvenli_var:
            efsane.append(Line2D([], [], color=RENK["kenar_guvenli"], label="Aday kenar (güvenli)"))
        if riskli_var:
            efsane.append(Line2D([], [], color=RENK["kenar_riskli"], linestyle=":",
                                 linewidth=2, label="Tehdidi kesen kenar"))

    # --- Rotalar (Tab2 için hazır) ---
    if rotalar:
        for k, rota in enumerate(rotalar):
            renk = RENK["rota"][k % len(RENK["rota"])]
            xs = [konum[d][0] for d in rota]
            ys = [konum[d][1] for d in rota]
            ax.plot(xs, ys, color=renk, linewidth=2.8, zorder=5)
            for a, b in zip(rota[:-1], rota[1:]):
                ax.annotate("", xy=konum[b], xytext=konum[a], zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color=renk, lw=0,
                                            shrinkA=12, shrinkB=12, mutation_scale=16))
            efsane.append(Line2D([], [], color=renk, linewidth=2.8, label=f"İHA-{k + 1} rotası"))

    # --- Düğümler ---
    depo = alt_df[alt_df["tip"] == "DEPO"]
    mus = alt_df[alt_df["tip"] == "MUSTERI"]

    ax.scatter(depo["x_km"], depo["y_km"], marker="*", s=600, color=RENK["depo"],
               edgecolors="white", linewidths=1.5, zorder=7)
    for r in depo.itertuples():
        ax.annotate(f"Depo {r.dugum_id}", (r.x_km, r.y_km), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=10,
                    fontweight="bold", color=RENK["depo"], zorder=8)
    efsane.append(Line2D([], [], marker="*", linestyle="", markersize=14,
                         color=RENK["depo"], label="Depo"))

    sc = None
    if not mus.empty:
        tmax = max(mus["talep_kg"].max(), 1e-9)
        boyut = 180 + 520 * (mus["talep_kg"] / tmax)
        sc = ax.scatter(mus["x_km"], mus["y_km"], s=boyut, c=mus["talep_kg"],
                        cmap="Greens", vmin=0, vmax=tmax * 1.15,
                        edgecolors="#1b4332", linewidths=1.2, zorder=7)
        for r in mus.itertuples():
            ax.annotate(str(r.dugum_id), (r.x_km, r.y_km), ha="center", va="center",
                        fontsize=9, fontweight="bold", color="#0b2618", zorder=8)
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Talep (kg)")
        efsane.append(Line2D([], [], marker="o", linestyle="", markersize=10,
                             markerfacecolor="#74c476", markeredgecolor="#1b4332",
                             label="Müşteri (boyut ∝ talep)"))

    # --- Eksenler ---
    xs = list(alt_df["x_km"])
    ys = list(alt_df["y_km"])
    for t in tehditler.itertuples():
        r = t.tehdit_yaricap_km + tampon_km
        xs += [t.tehdit_merkez_x - r, t.tehdit_merkez_x + r]
        ys += [t.tehdit_merkez_y - r, t.tehdit_merkez_y + r]
    pay = 0.08 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    ax.set_xlim(min(xs) - pay, max(xs) + pay)
    ax.set_ylim(min(ys) - pay, max(ys) + pay)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=RENK["izgara"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    for s in ax.spines.values():
        s.set_color("#c5ced8")
    if baslik:
        ax.set_title(baslik, loc="left", fontsize=12, fontweight="bold")
    ax.legend(handles=efsane, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=min(len(efsane), 4), fontsize=8, frameon=False)

    fig.tight_layout()
    return ax, sc
