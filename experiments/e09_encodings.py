"""Deney 9: Üç QUBO kodlamasının karşılaştırması (yalnız klasik + simülasyon, kota harcamaz).

Kodlamalar: rota seçimi (seyrek), konum tabanlı, kenar tabanlı (MTZ).
Örnekler   : 4d, 5d, 6d × seviye {distance, threat, energy}

Her hücre için:
  * qubit ve etkileşim (ZZ) sayısı,
  * QUBO'nun kesin minimumu (MILP, süre sınırlı) klasik optimum mu?
      DOĞRU            : taban durum = klasik optimum
      ENERJİ İHLALİ    : taban durum enerji kısıtını çiğniyor (kodlama enerjiyi taşıyamıyor)
      KANITLANAMADI    : süre sınırında kesin minimum bulunamadı
  * 4 düğümde ideal QAOA (p=1,2; CVaR) — rota ve konum kodlaması için.

Çalıştırma:  python -m experiments.e09_encodings [--time-limit 120] [--skip-qaoa]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.classical import brute_force
from src.qaoa import optimize, prepare
from src.qubo import build_route_selection, decode_route_selection, solve_qubo_exact
from src.qubo_alt import build_edge, build_position, decode_edge, decode_position

from .common import LEVEL_CFG, named_instance

RESULTS = Path(__file__).resolve().parent.parent / "results"
ENCODERS = {
    "rota_secimi": (lambda i, c: build_route_selection(i, c, count_constraint=False),
                    decode_route_selection),
    "konum": (build_position, decode_position),
    "kenar": (build_edge, decode_edge),
}
MAX_EXACT_QUBITS = 130


def verdict(dec, bf_cost, status):
    if dec["feasible"] and abs(dec["cost"] - bf_cost) < 1e-6:
        return "DOĞRU"
    if not str(status).startswith("Optimization terminated"):
        return "KANITLANAMADI"
    if any("enerji" in p for p in dec["problems"]):
        return "ENERJİ İHLALİ"
    return "YANLIŞ: " + "; ".join(dec["problems"])[:60]


def size_table(time_limit):
    rows = []
    print(f"{'örnek':<6}{'seviye':<10}{'kodlama':<13}{'qubit':>6}{'etkileşim':>11}  sonuç")
    for key in ("4d", "5d", "6d"):
        inst = named_instance(key)
        for lvl in ("distance", "threat", "energy"):
            cfg = LEVEL_CFG[lvl]
            bf = brute_force(inst, cfg)["cost"]
            for enc, (build, dec) in ENCODERS.items():
                q = build(inst, cfg)
                if q.n > MAX_EXACT_QUBITS:
                    v, dt = "atlandı (çok büyük)", 0.0
                else:
                    t0 = time.perf_counter()
                    s = solve_qubo_exact(q, time_limit=time_limit)
                    dt = time.perf_counter() - t0
                    v = verdict(dec(inst, q, s["x"], cfg), bf, s["status"])
                print(f"{key:<6}{lvl:<10}{enc:<13}{q.n:>6}{q.n_couplings:>11}  {v}", flush=True)
                rows.append({"ornek": key, "seviye": lvl, "kodlama": enc, "qubit": q.n,
                             "etkilesim": q.n_couplings, "sonuc": v, "sure_s": round(dt, 1)})
    return rows


def qaoa_4d():
    """4 düğüm: rota seçimi (7 qubit) ile konum (18 qubit) ideal QAOA karşılaştırması."""
    inst = named_instance("4d")
    rows = []
    for lvl in ("distance", "threat"):
        cfg = LEVEL_CFG[lvl]
        bf = brute_force(inst, cfg)["cost"]
        for enc in ("rota_secimi", "konum"):
            build, dec = ENCODERS[enc]
            q = build(inst, cfg)
            if enc == "rota_secimi":
                pr = prepare(q, inst)
            else:                      # geçerli/optimal maskesi: en düşük enerjili durumlar çözülür
                pr = prepare(q, None)
                feas = np.zeros(len(pr.energies), bool); opt = feas.copy()
                for k in np.argsort(pr.energies)[:4000]:
                    d = dec(inst, q, [(int(k) >> i) & 1 for i in range(q.n)], cfg)
                    if d["feasible"]:
                        feas[k] = True; opt[k] = abs(d["cost"] - bf) < 1e-6
                pr.feasible, pr.optimal = feas, opt
            for r in optimize(pr, p_max=2, objective="cvar", alpha=0.1, grid=16):
                print(f"  4d {lvl:<9}{enc:<13}{q.n:>3} qubit  p={r['p']}  P(opt)={r['P_opt']:.4f}  "
                      f"P(geçerli)={r['P_gecerli']:.4f}  rastgele={r['P_opt_rastgele']:.1e}", flush=True)
                rows.append({"seviye": lvl, "kodlama": enc, "qubit": q.n, "p": r["p"],
                             "P_opt": r["P_opt"], "P_gecerli": r["P_gecerli"],
                             "P_opt_rastgele": r["P_opt_rastgele"]})
    return rows


def write(rows, name):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"→ results/{name}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--skip-qaoa", action="store_true")
    args = ap.parse_args()
    print("A) Boyut ve doğruluk\n")
    write(size_table(args.time_limit), "e09_kodlama_boyut.csv")
    if not args.skip_qaoa:
        print("B) 4 düğümde ideal QAOA\n")
        write(qaoa_4d(), "e09_kodlama_qaoa.csv")


if __name__ == "__main__":
    main()
