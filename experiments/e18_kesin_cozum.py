"""Deney 18: ayrıştırma örneklerinde kesin klasik çözüm süreleri (hakem 2. tur, K2).

Soru: e14'te ölçülen aşama-1 tam sayım süresi (10 düğümde ≈79 s) önbelleksiz bir
uygulamadan gelir. Aynı örneklerin kesin optimumu projenin kendi kesin çözücüleriyle
ne kadar sürede bulunur?

  * brute_force  — enumerate_routes + küme bölümleme tam sayımı (src/classical.py)
  * solve_milp   — tek ürünlü yük akışlı MILP (SciPy/HiGHS)
  * all_splits   — aşama-1'in tüm 2^(|C|−1) ataması, aşama 2 kesin (e14 ile aynı)

Örnekler e11/e13/e14 ile aynıdır (draw, tohum 7, boyut başına 5 örnek).

Çalıştırma:  python -m experiments.e18_kesin_cozum
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from src.classical import brute_force, solve_milp
from src.decompose import all_splits, build_assignment

from .common import LEVEL_CFG

RESULTS = Path(__file__).resolve().parent.parent / "results"


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0


def main(sizes=(6, 8, 10), count=5, seed=7, lam=5.0):
    from .e11_decompose import draw
    cfg = LEVEL_CFG["energy"]
    rows = []
    print(f"{'düğüm':>5}  {'örnek':<26}{'brute_force':>12}{'MILP':>9}{'tam sayım':>11}  aynı optimum")
    for n_nodes in sizes:
        for inst, opt in draw(n_nodes, count, seed, "energy"):
            bf, t_bf = timed(brute_force, inst, cfg)
            ml, t_ml = timed(solve_milp, inst, cfg, time_limit=120)
            q = build_assignment(inst, cfg, lam=lam, proxy="route")
            sp, t_all = timed(all_splits, inst, q, cfg)
            c_all = min(v["cost"] for v in sp.values())
            same = all(abs(c - opt) < 1e-6 for c in (bf["cost"], ml["cost"], c_all))
            print(f"{n_nodes:>5}  {inst.name:<26}{t_bf:>10.2f} s{t_ml:>7.2f} s{t_all:>9.2f} s  {same}", flush=True)
            rows.append({"dugum": n_nodes, "ornek": inst.name, "optimum": round(opt, 4),
                         "brute_force_s": round(t_bf, 3), "milp_s": round(t_ml, 3), "tam_sayim_s": round(t_all, 3),
                         "aday_rota": bf["n_routes"], "ayni_optimum": int(same)})
    print("\nÖzet (örnek başına ortalama [min–maks], s):")
    for n_nodes in sizes:
        r = [x for x in rows if x["dugum"] == n_nodes]
        cell = lambda k: f"{np.mean([x[k] for x in r]):.2f} [{min(x[k] for x in r):.2f}–{max(x[k] for x in r):.2f}]"
        print(f"  {n_nodes:>2} düğüm: brute_force {cell('brute_force_s')}, MILP {cell('milp_s')}, "
              f"tam sayım {cell('tam_sayim_s')}")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "e18_kesin_cozum.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("\nSonuç: results/e18_kesin_cozum.csv")


if __name__ == "__main__":
    main()
