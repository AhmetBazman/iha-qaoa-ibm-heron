"""Deney 14: SA karşılaştırmasının (e13) çok tohumlu tekrarı ve tam sayım temel çizgisi.

e13'e göre değişenler (danışman/hakem yorumları):
  * Her yapılandırma birden çok tohumla (--seeds) çalıştırılır; P(opt) tohumlar
    arası ortalama ± standart sapma ve birleşik %95 Wilson aralığıyla raporlanır.
  * Aşama 1'de T=10 kuralının gerçekte kaç FARKLI atamayı değerlendirdiği
    kaydedilir (SA birkaç duruma çöktüğünde T=10'dan az aday kalır).
  * Aşama 1 için klasik tam sayım temel çizgisi: 2^(|C|−1) atamanın tamamı aşama 2'de
    kesin değerlendirilir; optimum tanım gereği bulunur, süresi ölçülür.

A) Doğrudan rota seçimi QUBO'ları (e05–e07, e10, e12 ile aynı kodlamalar).
B) İki aşamalı ayrıştırmanın aşama-1 atama QUBO'ları (e11 ile aynı örnekler),
   T=10 aday kuralı ve tam sayım dahil.

Çalıştırma:  python -m experiments.e14_sa [--reads 4000] [--seeds 1 2 3 4 5]
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.decompose import all_splits, build_assignment
from src.qubo import QUBO, build_route_selection
from src.stats import mean_std, wilson

from .common import LEVEL_CFG, named_instance

RESULTS = Path(__file__).resolve().parent.parent / "results"
SWEEPS = (1, 10, 100, 1000)


# --------------------------------------------------------------------------
def anneal(q: QUBO, reads: int, sweeps: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Vektörel tek-bit Metropolis SA; `reads` bağımsız zincir.
    Sıcaklık: geometrik β programı, sınırlar QUBO'nun bit çevirme enerjilerinden
    (D-Wave neal ile aynı mantık: sıcakta en büyük çevirme %50, soğukta en küçük %1)."""
    Q = q.Q
    n = Q.shape[0]
    d = np.diag(Q).copy()
    S = Q + Q.T
    np.fill_diagonal(S, 0.0)
    max_flip = np.abs(d) + np.abs(S).sum(1)
    nz = np.abs(np.concatenate([d[d != 0], S[S != 0]]))
    min_flip = max(nz.min(), 1e-9)
    b0, b1 = np.log(2) / max_flip.max(), np.log(100) / min_flip
    betas = np.geomspace(b0, b1, sweeps) if sweeps > 1 else np.array([b1])
    t0 = time.perf_counter()
    X = rng.integers(0, 2, size=(reads, n)).astype(float)
    F = d + X @ S                       # yerel alan: ΔE(i) = (1−2x_i)·F_i
    for beta in betas:
        for i in range(n):
            dE = (1 - 2 * X[:, i]) * F[:, i]
            acc = (dE <= 0) | (rng.random(reads) < np.exp(-beta * np.clip(dE, 0, None)))
            if acc.any():
                s = (1 - 2 * X[acc, i])           # +1 (0→1) veya −1 (1→0)
                X[acc, i] += s
                F[acc] += s[:, None] * S[i]
    return X.astype(np.int8), time.perf_counter() - t0


def ground_energy(q: QUBO) -> float:
    n, best = q.n, np.inf
    chunk = 1 << min(n, 16)
    for start in range(0, 1 << n, chunk):
        k = np.arange(start, min(start + chunk, 1 << n))
        X = ((k[:, None] >> np.arange(n)) & 1).astype(float)
        best = min(best, float(q.energies(X).min()))
    return best


def summarize(ps: list[float], reads: int) -> tuple[float, float, float, float]:
    """Tohumlar arası ortalama ± ss ve birleşik isabet sayısından Wilson %95 GA."""
    m, s = mean_std(ps)
    lo, hi = wilson(round(sum(ps) * reads), reads * len(ps))
    return m, s, lo, hi


# --------------------------------------------------------------------------
DIRECT = [("4d", "dense", None), ("4d", "sparse", None), ("5d", "dense", None), ("5d", "sparse", None),
          ("5d", "pruned", 8), ("6d", "dense", None), ("6d", "sparse", None), ("6d", "pruned", 10), ("6d", "pruned", 16)]


def part_a(reads, seeds):
    cfg = LEVEL_CFG["energy"]
    rows = []
    print(f"{'örnek':<5}{'kodlama':<12}{'qubit':>6}" + "".join(f"{'SA ' + str(s) + ' sweep':>20}" for s in SWEEPS))
    for key, enc, M in DIRECT:
        inst = named_instance(key)
        q = build_route_selection(inst, cfg, count_constraint=(enc == "dense"), max_routes=M)
        e0 = ground_energy(q)
        label = enc + (f" M={M}" if M else "")
        cells = []
        for s in SWEEPS:
            ps = []
            for seed in seeds:
                X, dt = anneal(q, reads, s, np.random.default_rng(seed))
                p = float(np.mean(np.abs(q.energies(X.astype(float)) - e0) < 1e-7))
                ps.append(p)
                rows.append({"bolum": "A", "ornek": key, "kodlama": label, "qubit": q.n, "sweep": s,
                             "seed": seed, "reads": reads, "P_opt": round(p, 5), "sure_s": round(dt, 3)})
            m, sd, _, _ = summarize(ps, reads)
            cells.append((m, sd))
        print(f"{key:<5}{label:<12}{q.n:>6}" + "".join(f"{100 * m:>12.2f}% ± {100 * sd:4.2f}" for m, sd in cells),
              flush=True)
    return rows


def part_b(reads, seeds, sizes=(6, 8, 10), count=5, seed=7, lam=5.0):
    from .e11_decompose import draw
    cfg = LEVEL_CFG["energy"]
    rows = []
    print(f"\n{'düğüm':>5}{'qubit':>6}{'tam sayım':>12}  "
          + "".join(f"{'SA ' + str(s) + ': P / T=10 / aday':>26}" for s in SWEEPS))
    for n_nodes in sizes:
        agg = {s: ([], [], []) for s in SWEEPS}
        t_enum = []
        for inst, opt in draw(n_nodes, count, seed, "energy"):
            q = build_assignment(inst, cfg, lam=lam, proxy="route")
            t0 = time.perf_counter()
            sp = all_splits(inst, q, cfg)                     # klasik tam sayım temel çizgisi
            t_enum.append(time.perf_counter() - t0)
            costs = np.array([sp[k]["cost"] for k in range(1 << q.n)])
            optimal = np.isclose(costs, opt, atol=1e-6)
            enum_hit = bool(np.isclose(costs.min(), opt, atol=1e-6))
            w = 1 << np.arange(q.n)
            for s in SWEEPS:
                for sd in seeds:
                    X, _ = anneal(q, reads, s, np.random.default_rng(sd))
                    idx = X.astype(np.int64) @ w
                    p = float(optimal[idx].mean())
                    top = [k for k, _ in Counter(idx.tolist()).most_common(10)]
                    hit = bool(optimal[top].any())
                    agg[s][0].append(p); agg[s][1].append(hit); agg[s][2].append(len(top))
                    rows.append({"bolum": "B", "ornek": inst.name, "kodlama": f"atama {n_nodes} düğüm",
                                 "qubit": q.n, "sweep": s, "seed": sd, "reads": reads, "P_opt": round(p, 5),
                                 "T10_bulundu": int(hit), "T10_farkli_aday": len(top),
                                 "tam_sayim_bulundu": int(enum_hit), "tam_sayim_s": round(t_enum[-1], 4)})
        print(f"{n_nodes:>5}{q.n:>6}{1000 * np.mean(t_enum):>9.1f} ms  " + "".join(
            f"{100 * np.mean(agg[s][0]):>11.1f}% / {100 * np.mean(agg[s][1]):>3.0f}% / {np.mean(agg[s][2]):>4.1f}"
            for s in SWEEPS), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", type=int, default=4000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--skip-b", action="store_true")
    a = ap.parse_args()
    rows = part_a(a.reads, a.seeds)
    if not a.skip_b:
        rows += part_b(a.reads, a.seeds)
    RESULTS.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS / "e14_sa.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("\nSonuç: results/e14_sa.csv")


if __name__ == "__main__":
    main()
