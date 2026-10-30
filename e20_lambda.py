"""Deney 20: aşama-1 vekilinde yük dengesi ağırlığı λ'nın seçimi (λ = 5 gerekçesi).

Soru: Aşama 1 QUBO'sunda (6) λ, enerji-duyarlı tasarruf vekili ile yük dengesi terimini
dengeler. Vekil enerjisine göre en düşük T atamadan biri kesin optimumu (aşama 2 sonrası)
içeriyor mu, ve bu oran λ'ya ne kadar duyarlı?

Yöntem (yalnızca klasik; QPU'ya gönderim yok):
  * Örnekler e11/e13/e14/e18 ile aynıdır (draw, tohum 7, boyut başına 5 örnek).
  * Her örnekte tüm 2^(|C|−1) atamanın aşama-2 maliyeti bir kez hesaplanır (all_splits;
    λ'dan bağımsızdır). Her λ için QUBO yeniden kurulur, atamalar vekil enerjisine göre
    sıralanır (e11 `rank_success` ile aynı) ve T ∈ {1, 3, 5, 10} için optimumun ilk T
    içinde olup olmadığı ile en iyi adayın göreli maliyet farkı kaydedilir.
  * Ayrıca optimum atamanın vekil enerjisine göre sırası (1 = en düşük enerji) raporlanır.

Çıktı: results/e20_lambda.csv (örnek × λ satırları) ve konsol özeti (boyut × λ ortalaması).

Çalıştırma:  python e20_lambda.py [--lams 0 0.5 1 2 5 10 20 50]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from experiments.common import LEVEL_CFG
from experiments.e11_decompose import TS, draw, rank_success
from src.decompose import all_splits, build_assignment
from src.qaoa import prepare

RESULTS = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------------
def run(sizes, count, seed, lams, level="energy"):
    cfg = LEVEL_CFG[level]
    rows = []
    for n_nodes in sizes:
        for inst, opt in draw(n_nodes, count, seed, level):
            t0 = time.perf_counter()
            q0 = build_assignment(inst, cfg, lam=lams[0], proxy="route")
            sp = all_splits(inst, q0, cfg)
            costs = np.array([sp[k]["cost"] for k in range(1 << q0.n)])
            is_opt = np.isclose(costs, opt, atol=1e-6)
            print(f"  {inst.name}: {1 << q0.n} atama, {time.perf_counter() - t0:.1f} s", flush=True)
            for lam in lams:
                q = build_assignment(inst, cfg, lam=lam, proxy="route")
                E = prepare(q, None).energies
                order = list(np.argsort(E, kind="stable"))
                rank = 1 + min(order.index(k) for k in np.flatnonzero(is_opt))
                row = {"ornek": inst.name, "dugum": n_nodes, "qubit": q.n, "lam": lam,
                       "opt_sirasi": rank, "uygun_oran": round(float(np.isfinite(costs).mean()), 4)}
                for T in TS:
                    ok, gap = rank_success(order, costs, opt, T)
                    row[f"vekil_T{T}"] = int(ok)
                    row[f"fark_T{T}"] = round(float(gap), 5) if np.isfinite(gap) else ""
                rows.append(row)
    return rows


def summary(rows, sizes, lams):
    print(f"\n{'düğüm':>5} {'λ':>5}  " + "".join(f"{'T=' + str(T):>7}" for T in TS) + f"  {'ort. sıra':>9}  {'medyan':>6}")
    for n in sizes:
        for lam in lams:
            rs = [r for r in rows if r["dugum"] == n and r["lam"] == lam]
            hit = "".join(f"{np.mean([r[f'vekil_T{T}'] for r in rs]):>7.0%}" for T in TS)
            ranks = [r["opt_sirasi"] for r in rs]
            print(f"{n:>5} {lam:>5g}  {hit}  {np.mean(ranks):>9.1f}  {np.median(ranks):>6.0f}")
        print()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[6, 8, 10])
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lams", nargs="+", type=float, default=[0, 0.5, 1, 2, 5, 10, 20, 50])
    args = ap.parse_args()
    rows = run(args.sizes, args.count, args.seed, args.lams)
    out = RESULTS / "e20_lambda.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary(rows, args.sizes, args.lams)
    print(out)


if __name__ == "__main__":
    main()
