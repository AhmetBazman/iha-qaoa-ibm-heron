"""Deney 29: kapı bütçesi kuralı (e16'nın devamı) + log R modellerinin M = 16 grubuna duyarlılığı
ve aşama 1 için düzgün örnekleme tabanı düşülmüş korunma oranları.

e16'ya göre değişen (makale v10, madde A3 ve A2):
  * log R ~ kapı / ~ qubit / ~ kapı + qubit modellerinin R² değerleri iki nokta kümesi için
    yazılır: (a) tüm 31 nokta, (b) 16 qubitli M = 16 genelleme grubu hariç 27 nokta.
  * Ayrıştırma aşama 1 (e11_ozet.csv) için taban düşülmüş oran (P_hw − u)/(P_ideal − u),
    u = düzgün örnekleme olasılığı (1/16, 1/64, 1/256), ve u/P_ideal yazılır.
  * Şekil çizilmez; hiçbir e16 çıktısı (e16_kapi_uyumu.csv, sekil2_kapi_kurali.png) yazılmaz.
    Çıktı yalnızca results/e29_kapi_uyumu.csv dosyasıdır.

Aşağıdaki açıklama e16'dan aynen alınmıştır (kapı bütçesi kuralı, e10 genelleme koşuları dahil):

e15'e göre değişen (hakem 2. tur, K1): aynı dahil etme ölçütlerini (ibm_marrakesh, standart
CZ, hata bastırmasız) karşılayan e10 genelleme koşuları da uyuma girer — örnek başına iki
koşu birleştirilir, ideal P(opt) = 0 olan (budamanın optimumu elediği) örnekler çıkarılır.
İki değişkenli (kapı + qubit) log-doğrusal model de raporlanır. Log uzayındaki tüm
hesaplar (log-uzay uyumu, grup oranları, log R modelleri) sıfır isabetli koşular için
süreklilik düzeltmesi R = (k + 0,5) / N / P_ideal kullanır.

Soru: Donanım/ideal başarı oranı R = P_hw(opt) / P_ideal(opt), transpile sonrası
iki-qubit kapı sayısı g ile R ≈ a · 2^(−g/g½) biçiminde nasıl azalıyor; a ve g½
hangi noktalara, hangi uyum yöntemine ne kadar duyarlı?

Veri (yalnızca mevcut CSV'ler; QPU'ya gönderim yok):
  * ana_tablo.csv  — rota seçimi koşuları (e05–e07), standart kapı, hata bastırma yok
  * e11_ozet.csv   — ayrıştırma aşama 1 (ibm_marrakesh)
  * qpu_6d_ozet_p123.csv — derinlik taraması (ibm_fez)
  * e10_qpu.csv    — doğrudan budanmış genelleme koşuları (ibm_marrakesh)
Kesirli RZZ ve DD+twirling noktaları (Şekil 2'deki gri halkalar) uyuma girmez.

Çıktı: results/e29_kapi_uyumu.csv (şekil üretilmez; draw_figure e16 ile aynı kalmıştır ama çağrılmaz).

Çalıştırma:  python e29_kapi_uyumu.py [--boot 2000] [--seed 1]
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
    # ana_tablo.csv qubit sütunu taşımaz; Tablo I'deki tam kısıt seviyesi değerleri
    qb = {("4d", "yoğun"): 8, ("4d", "seyrek"): 7, ("5d", "yoğun"): 14, ("5d", "seyrek"): 13,
          ("5d", "budanmış"): 8, ("6d", "budanmış"): 10}
    with open(RESULTS / "ana_tablo.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["kapi"] != "standart" or r["azaltma"] != "yok":
                continue
            shots = 3 * 4000
            pts.append((f"rota-{r['kodlama']}", float(r["iki_qubit"]), float(r["oran"]),
                        round(float(r["P"]) * shots), shots, float(r["ideal"]), qb[(r["ornek"], r["kodlama"])]))
    with open(RESULTS / "e11_ozet.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            shots = int(r["kosu"]) * 4000
            p, pid = float(r["P_opt_qpu"]), float(r["P_opt_ideal"])
            pts.append(("asama1", float(r["iki_qubit_kapi"]), p / pid, round(p * shots), shots, pid,
                        int(r["dugum"]) - 2))
    with open(RESULTS / "qpu_6d_ozet_p123.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pts.append(("fez", float(r["ort_iki_qubit_kapi"]), float(r["ideal_orani"]),
                        int(r["toplam_optimum"]), int(r["toplam_shots"]), float(r["P_opt_ideal"]), 10))
    agg = {}
    with open(RESULTS / "e10_qpu.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            a = agg.setdefault((r["ornek"], r["M"]), [0, 0, [], float(r["P_opt_ideal"]), int(r["qubit"])])
            a[0] += round(float(r["P_opt"]) * int(r["shots"])); a[1] += int(r["shots"])
            a[2].append(float(r["iki_qubit_kapi"]))
    for (_, M), (k, n, gs, pid, nq) in agg.items():
        if pid > 0:                                  # budama optimumu elemediyse
            pts.append((f"genelleme-M{M}", float(np.mean(gs)), k / n / pid, k, n, pid, nq))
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
             ("genelleme-M10", "Genelleme, budanmış M=10", "#7b3fb5", "s"),
             ("genelleme-M16", "Genelleme, budanmış M=16", "#e0a100", "s"),
             ("fez", "Derinlik taraması (ibm_fez)", "#222222", "D")]
    for key, lab, col, mk in style:
        m = grp == key
        ax.scatter(g[m], R[m], s=60, c=col, marker=mk, edgecolors="white", lw=0.8, zorder=3, label=lab)
    ax.scatter(grey[:, 0], grey[:, 1], s=60, facecolors="none", edgecolors="0.6", lw=1.6, zorder=2,
               label="Kesirli RZZ / DD+twirling (uyum dışı)")
    tr = lambda v: f"{v:.2f}".replace(".", ",")
    ax.plot(x, model(x, a, h), "--", c="0.15", lw=1.8, zorder=2,
            label=f"Üstel uyum ${tr(a).replace(',', '{,}')}\cdot 2^{{-g/{round(h, -1):.0f}}}$ (%95 güven bandı)")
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
    Rcc = (k + 0.5) / n / pid             # log uzayı için süreklilik düzeltmesi (sıfır isabet)
    print(f"{len(pts)} nokta: " + ", ".join(f"{u}={np.sum(grp == u)}" for u in np.unique(grp)))

    rows = []
    variants = [("tüm noktalar, ağırlıksız", np.ones(len(g), bool), None, True),
                ("tüm noktalar, a = 1", np.ones(len(g), bool), None, False),
                ("tüm noktalar, binom ağırlıklı", np.ones(len(g), bool), sig, True),
                ("ibm_fez hariç, ağırlıksız", grp != "fez", None, True),
                ("yalnız rota seçimi, ağırlıksız", np.char.startswith(grp, "rota"), None, True),
                ("e10 hariç (e15 ile aynı), ağırlıksız", ~np.char.startswith(grp, "genelleme"), None, True)]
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
    b1, b0 = np.polyfit(g, np.log(Rcc), 1)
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
        print(f"  {u:<16}{np.exp(np.mean(np.log(Rcc[m] / model(g[m], a, h)))):.2f}  ({m.sum()} nokta)")

    # iki değişkenli model: log R = c + b_g·g + b_n·n  (n = qubit sayısı)
    nq = np.array([p[6] for p in pts], float)
    y = np.log(Rcc)
    print(f"\nlog R üzerinde doğrusal modeller ({len(g)} nokta):")
    for name, X in [("yalnız kapı", np.c_[np.ones_like(g), g]), ("yalnız qubit", np.c_[np.ones_like(g), nq]),
                    ("kapı + qubit", np.c_[np.ones_like(g), g, nq])]:
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2)
        extra = ""
        if X.shape[1] == 3:
            extra = f"  (g½ = {np.log(2) / -b[1]:.0f} kapı, qubit başına ×{np.exp(b[2]):.2f})"
        elif name == "yalnız qubit":
            extra = f"  (qubit başına ×{np.exp(b[1]):.2f})"
        print(f"  {name:<14} R² = {r2:.2f}{extra}")
        rows.append({"uyum": f"log R ~ {name}", "nokta": len(g), "R2": round(r2, 3)})
    print(f"  kapı–qubit korelasyonu r = {np.corrcoef(g, nq)[0, 1]:.2f}")

    # --- e29 eki 1: log R modellerinin M = 16 genelleme grubuna duyarlılığı -------------------
    print()
    print("log R modelleri, nokta kümesine göre R² (kapı / qubit / kapı + qubit):")
    for etiket, m in [("tüm noktalar", np.ones(len(g), bool)), ("M = 16 grubu hariç", grp != "genelleme-M16")]:
        r2s = []
        for X in (np.c_[np.ones(m.sum()), g[m]], np.c_[np.ones(m.sum()), nq[m]], np.c_[np.ones(m.sum()), g[m], nq[m]]):
            b = np.linalg.lstsq(X, y[m], rcond=None)[0]
            r2s.append(1 - np.sum((y[m] - X @ b) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))
        print(f"  {etiket:<20}{int(m.sum()):>3} nokta: kapı {r2s[0]:.2f}, qubit {r2s[1]:.2f}, kapı + qubit {r2s[2]:.2f}")
        for ad, r2 in zip(("yalnız kapı", "yalnız qubit", "kapı + qubit"), r2s):
            rows.append({"uyum": f"log R ~ {ad} [{etiket}]", "nokta": int(m.sum()), "R2": round(r2, 3)})

    # --- e29 eki 2: aşama 1, düzgün örnekleme tabanı düşülmüş korunma oranı -------------------
    print()
    print("Aşama 1 (e11_ozet.csv): ham ve taban düşülmüş korunma oranı")
    with open(RESULTS / "e11_ozet.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            p, pid, u = float(r["P_opt_qpu"]), float(r["P_opt_ideal"]), float(r["P_opt_rastgele"])
            ham, taban, pay = p / pid, (p - u) / (pid - u), u / pid
            print(f"  {r['dugum']:>2} düğüm: ham {ham:.3f}, taban düşülmüş {taban:.3f}, düzgün/ideal {pay:.3f}")
            rows.append({"uyum": f"aşama 1, {r['dugum']} düğüm", "nokta": int(r["kosu"]), "oran_ham": round(ham, 3),
                         "oran_taban_dusulmus": round(taban, 3), "duzgun_bolu_ideal": round(pay, 3)})

    with open(RESULTS / "e29_kapi_uyumu.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); wr.writeheader(); wr.writerows(rows)
    print()
    print("Sonuç: results/e29_kapi_uyumu.csv")


if __name__ == "__main__":
    main()
