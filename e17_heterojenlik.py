"""Deney 17: koşular arası heterojenlik ve aşırı yayılım düzeltmeli belirsizlik.

Soru (hakem 2. tur, K3): aynı devrenin tekrar koşuları tek bir binom dağılımından mı
geliyor? Gelmiyorsa birleşik Wilson aralıkları ve binom testleri iyimserdir.

Yöntem (yalnızca mevcut CSV'ler; QPU'ya gönderim yok):
  * Her yapılandırma için koşular arası Pearson χ² homojenlik testi (sd = r − 1).
  * Aşırı yayılım katsayısı φ = max(1, χ² / (r − 1)) (quasi-binom). Düzeltilmiş %95 aralık:
    isabet ve ölçüm sayısı φ'ye bölünerek (etkin örneklem N/φ) Wilson aralığı.
  * e10 genelleme örnekleri: her koşu için ayrı tek taraflı binom testi (düzgün örneklemeye
    karşı) ve φ-düzeltmeli birleşik test (quasi-binom z).
  * Derinlik taraması (ibm_fez): koşu düzeyinde Welch t-testi (p = 1/2, p = 2/3).

Çalıştırma:  python e17_heterojenlik.py
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from src.stats import wilson

RESULTS = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------------
def heterogeneity(ks, ns):
    """Koşular arası χ² homojenlik testi → (χ², sd, p-değeri, φ)."""
    ks, ns = np.asarray(ks, float), np.asarray(ns, float)
    p = ks.sum() / ns.sum()
    if len(ks) < 2 or p in (0.0, 1.0):
        return 0.0, len(ks) - 1, 1.0, 1.0
    exp = ns * p
    chi2 = float(np.sum((ks - exp) ** 2 / (exp * (1 - p))))
    df = len(ks) - 1
    return chi2, df, float(stats.chi2.sf(chi2, df)), max(1.0, chi2 / df)


def adjusted_wilson(k, n, phi):
    return wilson(round(k / phi), max(1, round(n / phi)))


def load_runs():
    """Yapılandırma anahtarı → [(isabet, ölçüm)], standart kapı ve hata bastırmasız koşular."""
    runs = defaultdict(list)
    with open(RESULTS / "e05_qpu_batch.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["kapi"] == "standard":
                runs[("e05", r["ornek"], "yoğun", r["p"])].append((int(r["k_opt"]), int(r["shots"])))
    with open(RESULTS / "e06_qpu.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["hata_azaltma"] == "yok":
                runs[("e06", r["ornek"], r["kodlama"], r["p"])].append((int(r["k_opt"]), int(r["shots"])))
    with open(RESULTS / "e07_qpu.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            runs[("e07", r["ornek"], f"budanmış M={r['M']}", r["p"])].append((int(r["k_opt"]), int(r["shots"])))
    with open(RESULTS / "qpu_6d_budanmis_M10_p123.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            runs[("fez", "6d", "budanmış M=10", r["p"])].append((int(r["optimum_sayisi"]), int(r["shots"])))
    return runs


# --------------------------------------------------------------------------
def part_configs(rows):
    runs = load_runs()
    print(f"{'deney':<5}{'örnek':<5}{'kodlama':<15}{'p':>2}{'koşu':>5}{'isabet':>8}{'χ²':>7}{'p-değeri':>10}"
          f"{'φ':>6}   {'Wilson GA (%)':<16}{'φ-düzeltmeli GA (%)'}")
    for key in sorted(runs):
        ks, ns = zip(*runs[key])
        k, n = sum(ks), sum(ns)
        chi2, df, pv, phi = heterogeneity(ks, ns)
        lo, hi = wilson(k, n)
        alo, ahi = adjusted_wilson(k, n, phi)
        print(f"{key[0]:<5}{key[1]:<5}{key[2]:<15}{key[3]:>2}{len(ks):>5}{k:>8}{chi2:>7.1f}{pv:>10.3g}{phi:>6.1f}"
              f"   {100 * lo:.2f}–{100 * hi:.2f}{'':<5}{100 * alo:.2f}–{100 * ahi:.2f}")
        rows.append({"bolum": "yapilandirma", "deney": key[0], "ornek": key[1], "kodlama": key[2], "p": key[3],
                     "kosu": len(ks), "isabet": k, "olcum": n, "kosu_isabetleri": " ".join(map(str, ks)),
                     "chi2": round(chi2, 2), "sd": df, "p_degeri": f"{pv:.3g}", "phi": round(phi, 2),
                     "GA_alt": round(lo, 5), "GA_ust": round(hi, 5), "GA_alt_phi": round(alo, 5),
                     "GA_ust_phi": round(ahi, 5)})
    return runs


def part_e10(rows):
    inst = defaultdict(list)
    with open(RESULTS / "e10_qpu.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            inst[(r["dugum"], r["M"], r["ornek"])].append(
                (round(float(r["P_opt"]) * int(r["shots"])), int(r["shots"]), float(r["P_opt_rastgele"]),
                 float(r["P_opt_ideal"])))
    print(f"\ne10 genelleme: koşu başına tek taraflı binom testi (düzgün örneklemeye karşı) ve φ-düzeltmeli birleşik test")
    print(f"{'düğüm':>5}{'M':>4}  {'örnek':<22}{'koşu isabetleri':>16}{'beklenen/koşu':>14}"
          f"{'koşu p-değerleri':>24}{'φ':>6}{'düzeltilmiş p':>15}")
    for (dug, M, name), rs in sorted(inst.items()):
        ks = [r[0] for r in rs]; ns = [r[1] for r in rs]; p0 = rs[0][2]
        if rs[0][3] == 0:
            continue                                   # budama optimumu eledi
        pvals = [stats.binomtest(k, n, p0, alternative="greater").pvalue for k, n in zip(ks, ns)]
        chi2, df, _, phi = heterogeneity(ks, ns)
        k, n = sum(ks), sum(ns)
        z = (k / n - p0) / math.sqrt(phi * p0 * (1 - p0) / n)
        p_adj = float(stats.norm.sf(z))
        print(f"{dug:>5}{M:>4}  {name:<22}{' '.join(map(str, ks)):>16}{n / len(ns) * p0:>14.1f}"
              f"{', '.join(f'{p:.2g}' for p in pvals):>24}{phi:>6.1f}{p_adj:>15.2g}")
        rows.append({"bolum": "e10", "ornek": name, "kodlama": f"budanmış M={M}", "p": 1, "kosu": len(ks),
                     "isabet": k, "olcum": n, "kosu_isabetleri": " ".join(map(str, ks)),
                     "kosu_p_degerleri": " ".join(f"{p:.3g}" for p in pvals), "phi": round(phi, 2),
                     "p_degeri": f"{p_adj:.3g}", "dugum": dug})


def part_depth(rows, runs):
    per = {p: [k / n for k, n in runs[("fez", "6d", "budanmış M=10", str(p))]] for p in (1, 2, 3)}
    print("\nDerinlik taraması (ibm_fez), koşu düzeyinde Welch t-testi:")
    for a, b in ((1, 2), (2, 3), (1, 3)):
        t, pv = stats.ttest_ind(per[a], per[b], equal_var=False)
        print(f"  p = {a} ({100 * np.mean(per[a]):.2f}%) – p = {b} ({100 * np.mean(per[b]):.2f}%): "
              f"t = {t:.2f}, p-değeri = {pv:.2f}")
        rows.append({"bolum": "derinlik", "ornek": "6d", "kodlama": "budanmış M=10", "p": f"{a}-{b}",
                     "p_degeri": f"{pv:.3g}"})


def main():
    rows = []
    runs = part_configs(rows)
    part_e10(rows)
    part_depth(rows, runs)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS / "e17_heterojenlik.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("\nSonuç: results/e17_heterojenlik.csv")


if __name__ == "__main__":
    main()
