"""Deney 3: İdeal (gürültüsüz) QAOA, rota seçimi QUBO'su üzerinde.

Çalıştırma:
    python -m experiments.e03_qaoa_ideal            # 4 ve 5 düğüm (~1-2 dk)
    python -m experiments.e03_qaoa_ideal --big      # + 6 düğüm, 21 qubit (uzun sürer)

Ölçülenler: P(opt), P(geçerli), rastgele örneklemeye göre kazanç, p'ye göre değişim,
beklenen değer ile CVaR amaç fonksiyonlarının karşılaştırması.
Bulunan parametreler results/e03_params.json dosyasına yazılır; e04 (Qiskit /
gürültülü simülasyon / QPU) bu parametreleri kullanır.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

from src.qaoa import optimize, prepare
from src.qubo import build_route_selection

from .common import LEVEL_CFG, named_instance, random_instances

RESULTS = Path(__file__).resolve().parent.parent / "results"
OBJECTIVES = [("expectation", None), ("cvar", 0.1)]


def run_one(inst, level, p_max, objectives=OBJECTIVES, grid=24):
    cfg = LEVEL_CFG[level]
    q = build_route_selection(inst, cfg)
    prob = prepare(q, inst)
    rows = []
    for obj, alpha in objectives:
        for r in optimize(prob, p_max=p_max, objective=obj, alpha=alpha or 0.1, grid=grid):
            r.update({"ornek": inst.name, "seviye": level, "qubit": q.n,
                      "ceza_A": q.meta["penalty"]})
            rows.append(r)
    return rows


def show(rows):
    for r in rows:
        print(f"  {r['ornek']:<14}{r['seviye']:<10}{r['qubit']:>4}q  {r['amac']:<12}p={r['p']}  "
              f"P(opt)={r['P_opt']:.4f}  P(geçerli)={r['P_gecerli']:.3f}  "
              f"rastgele×{r['kazanc_opt']:7.1f}  4000 atışta opt: "
              f"{'var' if r['ornekte_opt_bulundu'] else 'YOK'}  [{r['sure_s']:.1f} s]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true", help="6 düğümlü (21 qubit) örneği de çalıştır")
    ap.add_argument("--pmax", type=int, default=3)
    args = ap.parse_args()

    all_rows = []
    print("A) Adlandırılmış örnekler (n21-k2 alt kümeleri)")
    for key in ["4d", "5d"] + (["6d"] if args.big else []):
        inst = named_instance(key)
        for level in ("distance", "energy"):
            rows = run_one(inst, level, args.pmax if key != "6d" else min(args.pmax, 2),
                           grid=24 if key != "6d" else 12)
            show(rows); all_rows += rows

    print("\nB) Rastgele 4 düğümlü örnekler (5 adet, tam kısıt seviyesi, CVaR)")
    agg = {}
    for inst in random_instances(3, 5):
        rows = run_one(inst, "energy", args.pmax, objectives=[("cvar", 0.1)])
        all_rows += rows
        for r in rows:
            agg.setdefault(r["p"], []).append(r)
    for p, rs in sorted(agg.items()):
        po = [r["P_opt"] for r in rs]; ga = [r["kazanc_opt"] for r in rs]
        print(f"  p={p}: P(opt) ort {mean(po):.4f} ± {pstdev(po):.4f}, "
              f"rastgeleye göre kazanç ort {mean(ga):.1f}, qubit {[r['qubit'] for r in rs]}")

    RESULTS.mkdir(exist_ok=True)
    keys = [k for k in all_rows[0] if k not in ("gammas", "betas")]
    with open(RESULTS / "e03_qaoa_ideal.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(all_rows)
    params = {f"{r['ornek']}|{r['seviye']}|{r['amac']}|p{r['p']}":
              {"gammas": r["gammas"], "betas": r["betas"], "P_opt_ideal": r["P_opt"],
               "qubit": r["qubit"]} for r in all_rows}
    (RESULTS / "e03_params.json").write_text(json.dumps(params, indent=1), encoding="utf8")
    print("\nKaydedildi: results/e03_qaoa_ideal.csv, results/e03_params.json")


if __name__ == "__main__":
    main()
