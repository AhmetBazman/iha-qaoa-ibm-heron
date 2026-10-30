"""Deney 15: "iki-qubit kapı bütçesi" kuralının (Denklem 7, Şekil 2) yeniden uyumu.

Soru: Donanım/ideal başarı oranı R = P_hw(opt) / P_ideal(opt), transpile sonrası
iki-qubit kapı sayısı g ile R ≈ a · 2^(−g/g½) biçiminde nasıl azalıyor; a ve g½
hangi noktalara, hangi uyum yöntemine ne kadar duyarlı?

Veri (yalnızca mevcut CSV'ler; QPU'ya gönderim yok):
  * ana_tablo.csv  — rota seçimi koşuları (e05–e07), standart kapı, hata bastırma yok
  * e11_ozet.csv   — ayrıştırma aşama 1 (ibm_marrakesh)
  * qpu_6d_ozet_p123.csv — derinlik taraması (ibm_fez)
Kesirli RZZ ve DD+twirling noktaları (Şekil 2'deki gri halkalar) uyuma girmez.

Çıktılar: results/e15_kapi_uyumu.csv ve makalenin Şekil 2'si (results/sekil2_kapi_kurali.png;
gri halkalar yalnız gösterilir, uyuma girmez; gölgeli bant bootstrap %95 eğri bandıdır).

Çalıştırma:  python e15_kapi_uyumu.py [--boot 2000] [--seed 1]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

RESULTS = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------------
def load_points():
    """(grup, g, R, isabet, ölçüm, P_ideal) listesi."""
    pts = []
    with open(RESULTS / "ana_tablo.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["kapi"] != "standart" or r["azaltma"] != "yok":
                continue
            shots = 3 * 4000
            pts.append((f"rota-{r['kodlama']}", float(r["iki_qubit"]), float(r["oran"]),
                        round(float(r["P"]) * shots), shots, float(r["ideal"])))
    with open(RESULTS / "e11_ozet.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            shots = int(r["kosu"]) * 4000
            p, pid = float(r["P_opt_qpu"]), float(r["P_opt_ideal"])
            pts.append(("asama1", float(r["iki_qubit_kapi"]), p / pid, round(p * shots), shots, pid))
    with open(RESULTS / "qpu_6d_ozet_p123.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pts.append(("fez", float(r["ort_iki_qubit_kapi"]), float(r["ideal_orani"]),
                        int(r["toplam_optimum"]), int(r["toplam_shots"]), float(r["P_opt_ideal"])))
    return pts


def load_grey():
    """Uyuma girmeyen noktalar: kesirli RZZ veya DD+twirling (g, R)."""
    out = []
    with open(RESULTS / "ana_tablo.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["kapi"] != "standart" or r["azaltma"] != "yok":
                out.append((float(r["iki_qubit"]), float(r["oran"])))
    return np.array(out)


def draw_figure(g, R, grp, a, h, boot_ah, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "serif", "font.size": 13, "axes.formatter.use_locale": False})
    fig, ax = plt.subplots(figsize=(6.9, 5.1), dpi=150)
    x = np.linspace(0, 700, 300)
    curves = np.array([model(x, ab, hb) for ab, hb in boot_ah])
    lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color="0.85", lw=0, zorder=1)
    grey = load_grey()
    style = [("rota-yoğun", "Rota seçimi, yoğun", "#2a72d5", "o"),
             ("rota-seyrek", "Rota seçimi, seyrek", "#ee6a2c", "o"),
             ("rota-budanmış", "Rota seçimi, budanmış", "#1aaa7a", "o"),
             ("asama1", "Ayrıştırma, aşama 1", "#d9508a", "o"),
             ("fez", "Derinlik taraması (ibm_fez)", "#222222", "D")]
    for key, lab, col, mk in style:
        m = grp == key
        ax.scatter(g[m], R[m], s=60, c=col, marker=mk, edgecolors="white", lw=0.8, zorder=3, label=lab)
    ax.scatter(grey[:, 0], grey[:, 1], s=60, facecolors="none", edgecolors="0.6", lw=1.6, zorder=2,
               label="Kesirli RZZ / DD+twirling (uyum dışı)")
    tr = lambda v: f"{v:.2f}".replace(".", ",")
    ax.plot(x, model(x, a, h), "--", c="0.15", lw=1.8, zorder=2,
            label=f"Üstel uyum ${tr(a).replace(',', '{,}')}\cdot 2^{{-g/{round(h, -1):.0f}}}$ (%95 bant)")
    ax.set_xlim(0, 700); ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlabel("Derleme sonrası iki-qubit kapı sayısı g")
    ax.set_ylabel("Donanım / ideal P(opt)")
    ax.grid(color="0.9"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, frameon=False, fontsize=10.5,
              handletextpad=0.3, columnspacing=1.0)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def model(g, a, h):
    return a * 2.0 ** (-g / h)


def fit(g, R, sigma=None, free_a=True):
    if free_a:
        (a, h), _ = curve_fit(model, g, R, p0=(0.9, 200), sigma=sigma, maxfev=20000)
    else:
        (h,), _ = curve_fit(lambda x, h: model(x, 1.0, h), g, R, p0=(200,), sigma=sigma, maxfev=20000)
        a = 1.0
    pred = model(g, a, h)
    r2 = 1 - np.sum((R - pred) ** 2) / np.sum((R - R.mean()) ** 2)
    return a, h, r2


def sigma_ratio(k, n, pid):
    """Binom standart hatasından oran belirsizliği (k = 0 için 1 isabet varsayılır)."""
    p = np.maximum(k, 1) / n
    return np.sqrt(p * (1 - p) / n) / pid


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a_ = ap.parse_args()
    rng = np.random.default_rng(a_.seed)

    pts = load_points()
    grp = np.array([p[0] for p in pts])
    g, R = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    k, n, pid = (np.array([p[i] for p in pts], float) for i in (3, 4, 5))
    sig = sigma_ratio(k, n, pid)
    print(f"{len(pts)} nokta: " + ", ".join(f"{u}={np.sum(grp == u)}" for u in np.unique(grp)))

    rows = []
    variants = [("tüm noktalar, ağırlıksız", np.ones(len(g), bool), None, True),
                ("tüm noktalar, a = 1", np.ones(len(g), bool), None, False),
                ("tüm noktalar, binom ağırlıklı", np.ones(len(g), bool), sig, True),
                ("ibm_fez hariç, ağırlıksız", grp != "fez", None, True),
                ("yalnız rota seçimi, ağırlıksız", np.char.startswith(grp, "rota"), None, True)]
    print(f"\n{'uyum':<34}{'a':>7}{'g½':>8}{'R²':>7}   g½ %95 GA (bootstrap)")
    boot_main = None
    for name, m, s, free in variants:
        a, h, r2 = fit(g[m], R[m], None if s is None else s[m], free)
        idx = np.flatnonzero(m)
        ab = []
        for _ in range(a_.boot):
            b = rng.choice(idx, len(idx))
            try:
                ab.append(fit(g[b], R[b], None if s is None else s[b], free)[:2])
            except RuntimeError:
                pass
        boot_main = boot_main if boot_main is not None else ab      # ilk varyant = makaledeki uyum
        lo, hi = np.percentile([x[1] for x in ab], [2.5, 97.5])
        print(f"{name:<34}{a:>7.3f}{h:>8.1f}{r2:>7.3f}   [{lo:.0f}, {hi:.0f}]")
        rows.append({"uyum": name, "nokta": int(m.sum()), "a": round(a, 4), "g_yarim": round(h, 1),
                     "R2": round(r2, 3), "g_yarim_GA_alt": round(lo, 1), "g_yarim_GA_ust": round(hi, 1)})

    # e08_figures.py'deki özgün yöntem: log(R) üzerinde doğrusal en küçük kareler
    b1, b0 = np.polyfit(g, np.log(R), 1)
    print(f"{'tüm noktalar, log-uzay (e08 yöntemi)':<34}{np.exp(b0):>7.3f}{np.log(2) / -b1:>8.1f}")
    rows.append({"uyum": "tüm noktalar, log-uzay (e08 yöntemi)", "nokta": len(g), "a": round(np.exp(b0), 4),
                 "g_yarim": round(np.log(2) / -b1, 1)})

    # ibm_fez noktaları, marrakesh verisiyle kurulan kuralla ne kadar öngörülüyor?
    a, h, _ = fit(g[grp != "fez"], R[grp != "fez"])
    print(f"\nibm_fez hariç uyum (a = {a:.2f}, g½ = {h:.0f}) ile derinlik taraması öngörüsü:")
    for gi, Ri in zip(g[grp == "fez"], R[grp == "fez"]):
        print(f"  g = {gi:5.0f}: ölçülen {Ri:.3f}, öngörülen {model(gi, a, h):.3f}, oran {Ri / model(gi, a, h):.2f}")

    # artıklar: grup başına ortalama log(ölçülen/öngörülen)
    a, h, _ = fit(g, R)
    print(f"\nTüm noktalar uyumunda (a = {a:.2f}, g½ = {h:.0f}) grup başına ortalama ölçülen/öngörülen:")
    for u in np.unique(grp):
        m = grp == u
        print(f"  {u:<16}{np.exp(np.mean(np.log(np.maximum(R[m], 1e-3) / model(g[m], a, h)))):.2f}  ({m.sum()} nokta)")

    with open(RESULTS / "e15_kapi_uyumu.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    draw_figure(g, R, grp, a, h, boot_main, RESULTS / "sekil2_kapi_kurali.png")
    print("\nSonuç: results/e15_kapi_uyumu.csv, results/sekil2_kapi_kurali.png")


if __name__ == "__main__":
    main()
