"""Ölçüm sonrası klasik yerel arama (1-bit iniş) ve dürüst taban çizgisi.

Her ölçülen bit dizisinden başlayıp QUBO enerjisini düşüren tek bit çevirmeleri
yapılır (en çok düşüren seçilir, iyileşme kalmayınca durulur). Kazancın ne kadarının
QAOA'dan geldiğini ayırmak için aynı işlem rastgele (düzgün) örneklere de uygulanır:
"rastgele + yerel arama" taban çizgisi.
"""
from __future__ import annotations

import numpy as np

from .qaoa import QAOAProblem


def counts_to_probs(counts: dict, n: int) -> np.ndarray:
    """Qiskit ölçüm sayımları → 2^n olasılık vektörü (sağdaki karakter = qubit 0)."""
    p = np.zeros(1 << n)
    for bs, c in counts.items():
        p[int(bs.replace(" ", ""), 2)] += c
    return p / p.sum()


def descent_map(prob: QAOAProblem, max_steps: int | None = None) -> np.ndarray:
    """Her durum için yerel aramanın vardığı durum (2^n dizi; n ≲ 22)."""
    n, E = prob.n, prob.energies
    N = 1 << n
    tgt = np.arange(N)
    rows = np.arange(N)
    for _ in range(max_steps or 2 * n):
        nbr = np.stack([tgt ^ (1 << i) for i in range(n)], 1)
        e_n = E[nbr]
        best = e_n.argmin(1)
        move = e_n[rows, best] < E[tgt] - 1e-12
        if not move.any():
            break
        tgt = np.where(move, nbr[rows, best], tgt)
    return tgt


def with_local_search(prob: QAOAProblem, probs: np.ndarray, dmap=None) -> dict:
    dmap = descent_map(prob) if dmap is None else dmap
    after = np.bincount(dmap, weights=probs, minlength=1 << prob.n)
    return {"P_opt_LS": float(after[prob.optimal].sum()),
            "P_gecerli_LS": float(after[prob.feasible].sum())}


def random_baseline(prob: QAOAProblem, dmap=None) -> dict:
    N = 1 << prob.n
    r = with_local_search(prob, np.full(N, 1 / N), dmap)
    return {"P_opt_rastgele_LS": r["P_opt_LS"], "P_gecerli_rastgele_LS": r["P_gecerli_LS"]}
