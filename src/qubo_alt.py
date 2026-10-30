"""Alternatif QUBO kodlamaları: KONUM tabanlı ve KENAR tabanlı (formdaki karşılaştırma).

Her ikisinde de:
  * maliyet c_ij = d_ij (+ w·t_ij tehdit seviyesinde), max c_ij ile normalize edilir;
  * kapasite Σ q_i ≤ Q, sınırlı ikili slack ile eşitliğe çevrilir (res = 0,01 kg);
    toplam talep ≤ Q ise kısıt gereksizdir ve eklenmez (auto_capacity=True);
  * YÜK-BAĞIMLI ENERJİ bu kodlamalarda ikinci dereceden yazılamaz (yük, sonraki tüm
    ziyaretlere bağlı → üçüncü ve daha yüksek dereceden terimler). Bu yüzden enerji
    kısıtı QUBO'ya girmez; ölçüm sonrası check_solution ile elenir. Taban durumun enerji
    kısıtını ihlal edip etmediği deneylerde ayrıca raporlanır.

KONUM tabanlı (Fitzek vd. 2024'e benzer):
    x[v,i,a] = 1  ⇔  v aracı i müşterisini a'ncı sırada ziyaret eder (a = 1..c)
    Kısıtlar: her müşteri tam 1 kez; her (v,a) en fazla 1 müşteri; sıralar boşluksuz.
KENAR tabanlı (formdaki ilk model):
    x[v,i,j] = 1  ⇔  v aracı i→j yönlü kenarını kullanır (depo dahil)
    Kısıtlar: her müşteri tam 1 kez; akış korunumu; depodan en fazla 1 çıkış;
    alt tur engelleme: MTZ, u_i ∈ {1..c} ikili kodlu + kenar başına slack.
"""
from __future__ import annotations

import math

import numpy as np

from .classical import Config, check_solution
from .instances import Instance
from .qubo import QUBO, _Builder


def _cost_matrix(inst: Instance, cfg: Config) -> np.ndarray:
    C = inst.dist.copy()
    if cfg.use_threat:
        C = C + cfg.threat_weight * inst.threat_len
    return C


def bounded_slack_coefs(M: int) -> list[int]:
    """[0, M] aralığını TAM olarak kapsayan ikili katsayılar (1, 2, 4, …, kalan)."""
    if M <= 0:
        return []
    k = int(math.floor(math.log2(M))) + 1
    coefs = [2 ** j for j in range(k - 1)]
    coefs.append(M - (2 ** (k - 1) - 1))
    return coefs


def _add_leq(b: _Builder, names: list, coefs: dict[int, float], bound: float, A: float,
             unit: float, tag: str):
    """Σ a_v x_v ≤ bound  →  Σ a_v x_v + unit·Σ c_k s_k = bound,  ceza A·(…)²."""
    # Tamsayı birimlerine çevrilir: en küçük ihlal (1 birim) cezayı en az A artırır.
    M = int(round(bound / unit))
    sc = bounded_slack_coefs(M)
    co = {k: float(round(a / unit)) for k, a in coefs.items()}
    for k, c in enumerate(sc):
        idx = len(names)
        names.append(f"{tag}_s{k}")
        b.Q = np.pad(b.Q, ((0, 1), (0, 1)))
        co[idx] = float(c)
    b.names = names
    b.add_square(co, -float(M), A)


# --------------------------------------------------------------------------
# KONUM tabanlı
# --------------------------------------------------------------------------
def build_position(inst: Instance, cfg: Config, penalty: float | None = None,
                   res: float = 0.01, auto_capacity: bool = True) -> QUBO:
    K, cust = inst.n_vehicles, inst.customers
    c = len(cust)
    L = c                                              # en fazla c sıra
    Cm = _cost_matrix(inst, cfg)
    cmax = Cm.max()
    Cn = Cm / cmax
    A = penalty if penalty is not None else float(c + 2 * K)

    var = {}
    names = []
    for v in range(K):
        for i in cust:
            for a in range(1, L + 1):
                var[(v, i, a)] = len(names)
                names.append(f"x{v}_{inst.label(i)}_{a}")
    b = _Builder(names)

    # amaç
    for v in range(K):
        for i in cust:
            b.add_linear(var[(v, i, 1)], Cn[0, i])                     # depo → ilk
            for a in range(1, L + 1):
                b.add_linear(var[(v, i, a)], Cn[i, 0])                 # i → depo (son ise)
                if a < L:
                    for j in cust:
                        if j != i:
                            # i (a) → j (a+1): i'nin dönüşü iptal, i→j eklenir
                            b.add_quadratic(var[(v, i, a)], var[(v, j, a + 1)], Cn[i, j] - Cn[i, 0])
                        else:
                            b.add_quadratic(var[(v, i, a)], var[(v, j, a + 1)], -Cn[i, 0])
    # her müşteri tam bir kez
    for i in cust:
        b.add_square({var[(v, i, a)]: 1.0 for v in range(K) for a in range(1, L + 1)}, -1.0, A)
    # her (v, a) en fazla bir müşteri  → A·Σ_{i<j} x x
    for v in range(K):
        for a in range(1, L + 1):
            for i, j in ((i, j) for i in cust for j in cust if i < j):
                b.add_quadratic(var[(v, i, a)], var[(v, j, a)], A)
    # boşluksuz: a+1 doluysa a da dolu  → A·Σ_i x[v,i,a+1]·(1 − Σ_j x[v,j,a])
    for v in range(K):
        for a in range(1, L):
            for i in cust:
                b.add_linear(var[(v, i, a + 1)], A)
                for j in cust:
                    b.add_quadratic(var[(v, i, a + 1)], var[(v, j, a)], -A)
    # kapasite
    cap_needed = not (auto_capacity and inst.demand[1:].sum() <= inst.params.Q + 1e-9)
    if cap_needed:
        for v in range(K):
            co = {var[(v, i, a)]: float(inst.demand[i]) for i in cust for a in range(1, L + 1)}
            _add_leq(b, names, co, inst.params.Q, A, res, f"cap{v}")
    q = b.build({"encoding": "position", "var": var, "L": L, "cost_scale": cmax,
                 "penalty": A, "capacity_in_qubo": cap_needed, "energy_in_qubo": False})
    return q


def decode_position(inst: Instance, q: QUBO, x, cfg: Config) -> dict:
    var, L = q.meta["var"], q.meta["L"]
    orders, structural = [], []
    for v in range(inst.n_vehicles):
        seq, gap = [], False
        for a in range(1, L + 1):
            here = [i for i in inst.customers if x[var[(v, i, a)]] > 0.5]
            if len(here) > 1:
                structural.append(f"İHA{v + 1} sıra {a}: {len(here)} müşteri")
            if not here:
                gap = True
            elif gap:
                structural.append(f"İHA{v + 1}: sıra boşluğu")
            seq += here
        if seq:
            orders.append(tuple(seq))
    res = check_solution(inst, orders, cfg)
    if structural:
        res["feasible"] = False
        res["problems"] = structural + res["problems"]
    res["orders"] = orders
    return res


# --------------------------------------------------------------------------
# KENAR tabanlı (MTZ)
# --------------------------------------------------------------------------
def build_edge(inst: Instance, cfg: Config, penalty: float | None = None,
               res: float = 0.01, auto_capacity: bool = True) -> QUBO:
    K, n, cust = inst.n_vehicles, inst.n, inst.customers
    c = len(cust)
    Cm = _cost_matrix(inst, cfg)
    cmax = Cm.max()
    Cn = Cm / cmax
    A = penalty if penalty is not None else float(n + 2 * K)
    arcs = [(i, j) for i in range(n) for j in range(n) if i != j]

    var, names = {}, []
    for v in range(K):
        for (i, j) in arcs:
            var[(v, i, j)] = len(names)
            names.append(f"x{v}_{inst.label(i)}{inst.label(j)}")
    # MTZ sıra değişkenleri: u_i = 1 + Σ c_k b_k ∈ [1, c]
    u_bits = {}
    ucoef = bounded_slack_coefs(c - 1)
    for i in cust:
        u_bits[i] = []
        for k in range(len(ucoef)):
            u_bits[i].append(len(names))
            names.append(f"u{inst.label(i)}_{k}")
    b = _Builder(names)

    for v in range(K):                                               # amaç
        for (i, j) in arcs:
            b.add_linear(var[(v, i, j)], Cn[i, j])
    for i in cust:                                                   # her müşteri tam 1 kez
        b.add_square({var[(v, i, j)]: 1.0 for v in range(K) for j in range(n) if j != i}, -1.0, A)
    for v in range(K):
        for i in range(n):                                           # akış korunumu
            co = {}
            for j in range(n):
                if j != i:
                    co[var[(v, j, i)]] = co.get(var[(v, j, i)], 0) + 1.0
                    co[var[(v, i, j)]] = co.get(var[(v, i, j)], 0) - 1.0
            b.add_square(co, 0.0, A)
        outs = [var[(v, 0, j)] for j in cust]                         # depodan en fazla 1 çıkış
        for a_ in range(len(outs)):
            for b_ in range(a_ + 1, len(outs)):
                b.add_quadratic(outs[a_], outs[b_], A)
    # MTZ: u_i − u_j + c·X_ij ≤ c − 1   (X_ij = Σ_v x[v,i,j]),  i ≠ j müşteriler
    for i in cust:
        for j in cust:
            if i == j:
                continue
            co = {}
            for k, bit in enumerate(u_bits[i]):
                co[bit] = co.get(bit, 0) + ucoef[k]
            for k, bit in enumerate(u_bits[j]):
                co[bit] = co.get(bit, 0) - ucoef[k]
            for v in range(K):
                co[var[(v, i, j)]] = co.get(var[(v, i, j)], 0) + c
            # u_i − u_j sabit kısmı (1 − 1) = 0;  ≤ c − 1  → slack aralığı [0, 2c − 2]
            # Σ co·x ≤ c − 1 ancak sol taraf negatif olabilir: kaydırma +(c−1)
            shifted = dict(co)
            # (Σ co x) + (c − 1) ∈ [0, …] olacak şekilde: Σ co x − (c−1) + s = 0, s ∈ [0, 2c−2]
            M = 2 * c - 2
            sc = bounded_slack_coefs(M)
            for k, cc in enumerate(sc):
                idx = len(names)
                names.append(f"mtz{inst.label(i)}{inst.label(j)}_s{k}")
                b.Q = np.pad(b.Q, ((0, 1), (0, 1)))
                shifted[idx] = float(cc)
            b.names = names
            b.add_square(shifted, -float(c - 1), A)
    cap_needed = not (auto_capacity and inst.demand[1:].sum() <= inst.params.Q + 1e-9)
    if cap_needed:
        for v in range(K):
            co = {var[(v, i, j)]: float(inst.demand[i]) for i in cust for j in range(n) if j != i}
            _add_leq(b, names, co, inst.params.Q, A, res, f"cap{v}")
    return b.build({"encoding": "edge", "var": var, "cost_scale": cmax, "penalty": A,
                    "capacity_in_qubo": cap_needed, "energy_in_qubo": False,
                    "n_x": len(var), "n_u": sum(len(v) for v in u_bits.values())})


def decode_edge(inst: Instance, q: QUBO, x, cfg: Config) -> dict:
    var = q.meta["var"]
    orders, structural = [], []
    for v in range(inst.n_vehicles):
        succ = {}
        for (vv, i, j), idx in var.items():
            if vv == v and x[idx] > 0.5:
                if i in succ:
                    structural.append(f"İHA{v + 1}: {inst.label(i)} düğümünden birden fazla çıkış")
                succ[i] = j
        if 0 not in succ:
            if succ:
                structural.append(f"İHA{v + 1}: depoya bağlı olmayan kenarlar (alt tur)")
            continue
        seq, cur, seen = [], succ[0], set()
        while cur != 0 and cur not in seen and cur in succ:
            seen.add(cur); seq.append(cur); cur = succ[cur]
        if cur != 0:
            structural.append(f"İHA{v + 1}: rota depoya dönmüyor")
        if len(seen) + 1 < len(succ):
            structural.append(f"İHA{v + 1}: alt tur")
        orders.append(tuple(seq))
    res = check_solution(inst, orders, cfg)
    if structural:
        res["feasible"] = False
        res["problems"] = structural + res["problems"]
    res["orders"] = orders
    return res
