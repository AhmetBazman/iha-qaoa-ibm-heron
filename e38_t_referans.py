"""e38: 5 düğümlü genelleme örneklerinde (e10, budanmış M = 10, p = 1) "düzgün örneklemeden iyi mi"
testinin referans dağılımına duyarlılığı (hakem 7. tur, Z2).

e17_heterojenlik.py (satır 103–107) örnek düzeyinde şu testi kullanır:
    z = (k/n − p0) / sqrt(φ · p0 · (1 − p0) / n),   p = norm.sf(z)        (tek yanlı, normal referans)
Burada φ = max(1, χ²/(r − 1)) yalnız r = 2 koşudan (1 serbestlik derecesi) kestirilir. Bu betik aynı z
değerlerini r − 1 = 1 serbestlik dereceli t dağılımıyla da değerlendirir ve iki p-değerini, beş örnek
düzeyi test için Bonferroni (×5) düzeltmeleriyle birlikte yazar. Ayrıca koşu düzeyinde (aşırı yayılım
düzeltmesi gerektirmeyen) kesin tek yanlı binom testlerini (10 koşu) raporlar.

e17 düzenlenmez; heterogeneity() oradan içe aktarılır. Yeni QPU koşusu yoktur.

Girdi : results/e10_qpu.csv
Çıktı : results/e38_t_referans.csv
Çalıştırma:  python e38_t_referans.py
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats

from e17_heterojenlik import heterogeneity

RESULTS = Path(__file__).resolve().parent / "results"
DUGUM, M_BUDAMA = "5", "10"


def main():
    inst = defaultdict(list)
    with open(RESULTS / "e10_qpu.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["dugum"] == DUGUM and r["M"] == M_BUDAMA:
                inst[r["ornek"]].append((round(float(r["P_opt"]) * int(r["shots"])), int(r["shots"]),
                                         float(r["P_opt_rastgele"]), float(r["P_opt_ideal"])))
    rows, n_test = [], len(inst)
    for name, rs in sorted(inst.items()):
        ks = [r[0] for r in rs]; ns = [r[1] for r in rs]; p0 = rs[0][2]
        assert rs[0][3] > 0                      # 5 düğümde budama optimumu her örnekte korudu
        chi2, df, _, phi = heterogeneity(ks, ns)
        k, n = sum(ks), sum(ns)
        z = (k / n - p0) / math.sqrt(phi * p0 * (1 - p0) / n)
        p_norm = float(stats.norm.sf(z))
        p_t = float(stats.t.sf(z, df))
        run_p = [stats.binomtest(kk, nn, p0, alternative="greater").pvalue for kk, nn in zip(ks, ns)]
        rows.append({"ornek": name, "kosu_isabetleri": " ".join(map(str, ks)), "isabet": k, "olcum": n,
                     "beklenen": round(n * p0, 2), "phi": round(phi, 2), "sd": df, "z": round(z, 3),
                     "p_normal": f"{p_norm:.3g}", "p_normal_bonferroni": f"{min(1, n_test * p_norm):.3g}",
                     "p_t": f"{p_t:.3g}", "p_t_bonferroni": f"{min(1, n_test * p_t):.3g}",
                     "kosu_binom_p": " ".join(f"{p:.3g}" for p in run_p),
                     "kosu_anlamli_0.05": sum(p < 0.05 for p in run_p)})
    with open(RESULTS / "e38_t_referans.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'örnek':<22}{'koşular':>10}{'φ':>7}{'sd':>3}{'z':>8}{'p normal':>11}{'×5':>10}{'p t(1)':>9}{'×5':>8}   koşu binom p")
    for r in rows:
        print(f"{r['ornek']:<22}{r['kosu_isabetleri']:>10}{r['phi']:>7}{r['sd']:>3}{r['z']:>8}{r['p_normal']:>11}"
              f"{r['p_normal_bonferroni']:>10}{r['p_t']:>9}{r['p_t_bonferroni']:>8}   {r['kosu_binom_p']}")
    tot = sum(r["kosu_anlamli_0.05"] for r in rows)
    print(f"\nKoşu düzeyi (kesin tek yanlı binom): {tot} / {sum(len(v) for v in inst.values())} koşu p < 0.05")
    print(f"Örnek düzeyi p < 0.05: normal referans {sum(float(r['p_normal']) < 0.05 for r in rows)}/{n_test}, "
          f"t({rows[0]['sd']}) referans {sum(float(r['p_t']) < 0.05 for r in rows)}/{n_test}")
    print("Sonuç: results/e38_t_referans.csv")


if __name__ == "__main__":
    main()
