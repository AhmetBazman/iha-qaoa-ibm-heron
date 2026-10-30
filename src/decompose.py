"""İki aşamalı ayrıştırma: önce ATAMA (kuantum), sonra SIRALAMA (kuantum/klasik).

Aşama 1 — atama QUBO'su (K = 2 İHA):
    x_i = 1  ⇔  i müşterisi İHA-1'e,  x_i = 0  ⇔  İHA-2'ye.
    Simetri kırma: ilk müşteri İHA-1'e sabitlenir → (müşteri sayısı − 1) qubit.
    Amaç (Clarke–Wright tasarruf vekili):
        E1 = − Σ_{i<j} s_ij · aynı(i,j)  +  λ · ( Σ_i q_i (2x_i − 1) / Σ q )²
        s_ij = c_0i + c_0j − c_ij   (aynı İHA'ya konunca kazanılan yol)
        aynı(i,j) = 1 − x_i − x_j + 2 x_i x_j
    İkinci terim yükleri dengeler (kapasite/batarya için kaba yönlendirme).
    Not: E1 bir VEKİLDİR; gerçek maliyet aşama 2'de hesaplanır. Bu yüzden ölçülen
    birkaç farklı atama aşama 2'de değerlendirilip en iyisi seçilir.

Aşama 2 — her İHA için sıralama:
    * klasik: kümenin tüm sıralamaları denenir (yük-bağımlı enerji dahil, kesin);
    * kuantum: konum tabanlı tek-İHA QUBO'su (m müşteri → m² qubit); enerji ölçüm
      sonrası denetlenir. Donanım bütçesi nedeniyle küçük kümeler (m ≤ 3) için.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from .classical import Config, check_solution, evaluate_route, route_violations
from .instances import Instance
from .qubo import QUBO, _Builder


# --------------------------------------------------------------------------
# Aşama 1
# --------------------------------------------------------------------------
def pair_savings(inst: Instance, cfg: Config, infeasible_penalty: float = 2.0) -> np.ndarray:
    """Enerji-duyarlı tasarruf: s_ij = c({i}) + c({j}) − c({i,j}); c(S), S kümesinin yük-bağımlı
    enerji ve kapasite dahil EN İYİ rotasının maliyeti. {i,j} birlikte uçamıyorsa
    s_ij = −infeasible_penalty · max|s| (aynı İHA'ya konmaları cezalanır)."""
    cust = inst.customers
    single = {}
    for i in cust:
        o = best_order(inst, (i,), cfg)
        single[i] = evaluate_route(inst, o, cfg).cost if o is not None else None
    S = np.zeros((inst.n, inst.n))
    bad = []
    for a, i in enumerate(cust):
        for j in cust[a + 1:]:
            o = best_order(inst, (i, j), cfg)
            if o is None or single[i] is None or single[j] is None:
                bad.append((i, j))
                continue
            S[i, j] = S[j, i] = single[i] + single[j] - evaluate_route(inst, o, cfg).cost
    m = max(abs(S).max(), 1e-9)
    for i, j in bad:
        S[i, j] = S[j, i] = -infeasible_penalty * m
    return S


def build_assignment(inst: Instance, cfg: Config, lam: float = 1.0,
                     proxy: str = "route") -> QUBO:
    """proxy='route': enerji-duyarlı rota tasarrufu (varsayılan);
    proxy='savings': klasik Clarke–Wright mesafe tasarrufu (enerjiyi görmez)."""
    if inst.n_vehicles != 2:
        raise ValueError("Atama QUBO'su şu an 2 İHA için yazıldı")
    cust = inst.customers
    if proxy == "route":
        S = pair_savings(inst, cfg)
    else:
        C = inst.dist + (cfg.threat_weight * inst.threat_len if cfg.use_threat else 0)
        S = np.zeros((inst.n, inst.n))
        for i in cust:
            for j in cust:
                if i != j:
                    S[i, j] = C[0, i] + C[0, j] - C[i, j]
    smax = max(abs(S).max(), 1e-9)
    S = S / smax
    free = cust[1:]                                   # cust[0] sabit: İHA-1
    idx = {c: k for k, c in enumerate(free)}
    b = _Builder([f"a{inst.label(c)}" for c in free])

    def x_lin(c):                                     # x_c = sabit + değişken
        return (1.0, None) if c == cust[0] else (0.0, idx[c])

    for a in range(len(cust)):
        for bb in range(a + 1, len(cust)):
            i, j = cust[a], cust[bb]
            w = -S[i, j]                              # aynı kümede olmak ödüllendirilir
            ci, vi = x_lin(i); cj, vj = x_lin(j)
            # aynı = 1 − x_i − x_j + 2 x_i x_j
            if vi is None and vj is None:
                b.offset += w * (1 - ci - cj + 2 * ci * cj)
            elif vi is None:                          # x_i = 1 sabit → aynı = x_j
                b.add_linear(vj, w)
            elif vj is None:
                b.add_linear(vi, w)
            else:
                b.offset += w
                b.add_linear(vi, -w); b.add_linear(vj, -w)
                b.add_quadratic(vi, vj, 2 * w)
    # denge: λ (Σ q_i (2x_i − 1) / Qtot)²
    qtot = float(inst.demand[cust].sum())
    co, const = {}, 0.0
    for c in cust:
        qn = inst.demand[c] / qtot
        if c == cust[0]:
            const += qn                               # 2·1 − 1 = 1
        else:
            co[idx[c]] = co.get(idx[c], 0) + 2 * qn
            const -= qn
    b.add_square(co, const, lam)
    return b.build({"encoding": "assignment", "fixed": cust[0], "free": free, "lam": lam, "proxy": proxy})


def split_from_bits(inst: Instance, q: QUBO, x) -> tuple[tuple, tuple]:
    one = [q.meta["fixed"]] + [c for k, c in enumerate(q.meta["free"]) if x[k] > 0.5]
    two = [c for c in inst.customers if c not in one]
    return tuple(one), tuple(two)


# --------------------------------------------------------------------------
# Aşama 2 (klasik kesin)
# --------------------------------------------------------------------------
def best_order(inst: Instance, cluster, cfg: Config):
    """Kümenin uygun sıralamaları içinde en ucuzu (yoksa None)."""
    if not cluster:
        return ()
    if inst.demand[list(cluster)].sum() > inst.params.Q + 1e-9:   # kapasite: sıralamaya gerek yok
        return None
    best = None
    for perm in itertools.permutations(cluster):
        r = evaluate_route(inst, perm, cfg)
        if not route_violations(inst, r, cfg) and (best is None or r.cost < best.cost):
            best = r
    return best.order if best else None


def evaluate_split(inst: Instance, split, cfg: Config) -> dict:
    orders = []
    for cl in split:
        o = best_order(inst, cl, cfg)
        if o is None:
            return {"feasible": False, "cost": float("inf"), "orders": None}
        if o:
            orders.append(o)
    chk = check_solution(inst, orders, cfg)
    return {"feasible": chk["feasible"], "cost": chk["cost"], "orders": orders}


def all_splits(inst: Instance, q: QUBO, cfg: Config) -> dict[int, dict]:
    """Aşama-1 bit dizisi indeksi → aşama-2 sonucu (tüm 2^(n−1) atama; n ≲ 12)."""
    out = {}
    for k in range(1 << q.n):
        x = [(k >> i) & 1 for i in range(q.n)]
        out[k] = evaluate_split(inst, split_from_bits(inst, q, x), cfg)
    return out


# --------------------------------------------------------------------------
# Aşama 2 (kuantum, tek İHA konum TSP)
# --------------------------------------------------------------------------
def cluster_instance(inst: Instance, cluster) -> Instance:
    idx = [0] + list(cluster)
    return replace(inst, name=f"{inst.name}|küme{'-'.join(inst.label(c) for c in cluster)}",
                   node_ids=[inst.node_ids[i] for i in idx], coords=inst.coords[idx].copy(),
                   demand=inst.demand[idx].copy(), n_vehicles=1)
