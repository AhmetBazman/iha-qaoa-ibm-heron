"""Deney 2: Rota seçimi (küme bölümleme) QUBO'sunun doğrulanması.

Çalıştırma:  python -m experiments.e02_qubo_route_selection

A) 6 düğümlü örnek, her kısıt seviyesinde: qubit / etkileşim sayısı, QUBO'nun
   kesin minimumu = klasik optimum mu? Rastgele örneklemenin geçerli çözüm olasılığı.
B) Ceza katsayısı taraması: A küçükse taban durumu geçersiz; A büyüdükçe maliyet
   farkları Hamiltonyen ölçeğine göre küçülür (QAOA için zorlaşır).
C) Ölçekleme: 4/5/6 düğümlü rastgele alt örneklerde qubit sayısı ve doğrulama.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from statistics import mean

import numpy as np

from src.classical import Config, brute_force
from src.instances import (load_darlan_zone, load_mdrp, random_subinstances,
                           scale_zone_to_instance, subinstance, with_threats)
from src.qubo import (build_route_selection, decode_route_selection, exhaustive,
                      feasible_count, feasible_energies, solve_qubo_exact, to_ising)

RESULTS = Path(__file__).resolve().parent.parent / "results"
LEVELS = [
    ("1) Yalnız mesafe", Config("distance")),
    ("2) Mesafe + tehdit (ceza)", Config("threat")),
    ("3) Mesafe + enerji (tehditsiz)", Config("energy", threat_weight=0.0)),
    ("4) Mesafe + tehdit + enerji (ceza)", Config("energy")),
]


def with_zone(inst):
    z, b = load_darlan_zone()
    return with_threats(inst, [scale_zone_to_instance(z, b, inst)])


def write_csv(rows, name):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"  → results/{name}\n")


def part_a(inst):
    print("A) 6 düğümlü örnek: kısıt seviyesine göre QUBO büyüklüğü ve doğrulama")
    print(f"  {'senaryo':<36}{'qubit':>6}{'rota':>6}{'slack':>6}{'etkileşim':>10}"
          f"{'geçerli dizi':>13}{'P(rastgele)':>13}  QUBO opt = klasik opt?")
    rows = []
    for name, cfg in LEVELS:
        q = build_route_selection(inst, cfg)
        sol = solve_qubo_exact(q)
        dec = decode_route_selection(inst, q, sol["x"], cfg)
        bf = brute_force(inst, cfg)
        ok = dec["feasible"] and abs(dec["cost"] - bf["cost"]) < 1e-6
        nf = feasible_count(inst, q)
        p = nf / 2 ** q.n
        print(f"  {name:<36}{q.n:>6}{q.meta['n_route_vars']:>6}{q.meta['n_slack']:>6}"
              f"{q.n_couplings:>10}{nf:>13}{p:>13.2e}  {'EVET' if ok else 'HAYIR'} "
              f"({dec['cost']:.2f} / {bf['cost']:.2f})")
        rows.append({"senaryo": name, "qubit": q.n, "rota_degiskeni": q.meta["n_route_vars"],
                     "slack": q.meta["n_slack"], "etkilesim": q.n_couplings,
                     "gecerli_dizi": nf, "P_rastgele_gecerli": p,
                     "ceza_A": q.meta["penalty"], "qubo_maliyet": round(dec["cost"], 4),
                     "klasik_maliyet": round(bf["cost"], 4), "dogrulandi": ok})
    write_csv(rows, "e02_a_levels.csv")


def part_b(inst):
    cfg = Config("energy")
    print("B) Ceza katsayısı taraması (senaryo 4, tam sayım ile tüm spektrum)")
    print(f"  {'A':>6}{'taban geçerli?':>16}{'taban optimal?':>16}"
          f"{'Δ(1.-2. geçerli)':>18}{'Σ|Q|':>10}{'göreli aralık':>15}")
    bf = brute_force(inst, cfg)
    rows = []
    for A in [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
        q = build_route_selection(inst, cfg, penalty=A)
        ex = exhaustive(q, keep=1)
        ground = decode_route_selection(inst, q, ex["states"][0], cfg)
        feas_e = feasible_energies(inst, q)          # A'dan bağımsız
        gap = feas_e[1] - feas_e[0] if len(feas_e) > 1 else float("nan")
        norm = float(np.abs(q.Q).sum())
        rel = gap / norm
        opt = ground["feasible"] and abs(ground["cost"] - bf["cost"]) < 1e-6
        print(f"  {A:>6}{('evet' if ground['feasible'] else 'HAYIR'):>16}"
              f"{('evet' if opt else 'HAYIR'):>16}{gap:>18.4f}{norm:>10.1f}{rel:>15.2e}")
        rows.append({"A": A, "taban_gecerli": ground["feasible"], "taban_optimal": opt,
                     "taban_ihlaller": "; ".join(ground["problems"]),
                     "gecerli_aralik": gap, "sum_abs_Q": norm, "goreli_aralik": rel})
    print(f"  Teorik güvenli sınır: A > K = {inst.n_vehicles} (normalize maliyet ≤ K)")
    write_csv(rows, "e02_b_penalty.csv")


def part_c():
    print("C) Ölçekleme: 4/5/6 düğüm, her boyutta 5 rastgele alt örnek (tohum 2026)")
    full = load_mdrp("MDRP-P-n21-k2")
    rows = []
    for n_c in (3, 4, 5):
        for level, cfg in [("mesafe", Config("distance")), ("tam (ceza)", Config("energy"))]:
            qs, cs, ok = [], [], 0
            insts = [with_zone(i) for i in random_subinstances(full, n_c, 5, seed=2026)]
            t0 = time.perf_counter()
            for inst in insts:
                q = build_route_selection(inst, cfg)
                bf = brute_force(inst, cfg)
                sol = solve_qubo_exact(q)
                dec = decode_route_selection(inst, q, sol["x"], cfg)
                if bf["status"] == "optimal":
                    ok += dec["feasible"] and abs(dec["cost"] - bf["cost"]) < 1e-6
                else:
                    ok += not dec["feasible"]
                qs.append(q.n); cs.append(q.n_couplings)
            dt = time.perf_counter() - t0
            print(f"  {n_c + 1} düğüm, {level:<11}: qubit ort {mean(qs):5.1f} "
                  f"(min {min(qs)}, maks {max(qs)}), etkileşim ort {mean(cs):6.1f}, "
                  f"doğrulanan {ok}/5  [{dt:.1f} s]")
            rows.append({"dugum": n_c + 1, "seviye": level, "qubit_ort": mean(qs),
                         "qubit_min": min(qs), "qubit_maks": max(qs),
                         "etkilesim_ort": mean(cs), "dogrulanan": f"{ok}/5"})
    write_csv(rows, "e02_c_scaling.csv")


def main():
    full = load_mdrp("MDRP-P-n21-k2")
    inst = with_zone(subinstance(full, [4, 8, 17, 18, 20], "n21-k2 / 6 düğüm"))
    print(inst.summary(), "\n")
    part_a(inst)
    part_b(inst)
    part_c()
    q = build_route_selection(inst, Config("energy"))
    isg = to_ising(q)
    print(f"Ising (senaryo 4): {len(isg.h)} qubit, {np.count_nonzero(isg.J)} ZZ terimi, "
          f"{np.count_nonzero(isg.h)} Z terimi, sabit {isg.offset:.3f}")


if __name__ == "__main__":
    main()
