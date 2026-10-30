"""Klasik referans çözücüler ve bağımsız fizibilite denetimi.

Kısıt seviyeleri (tezin "basamaklı" deney tasarımı):
    "distance" : yalnızca mesafe + kapasite
    "threat"   : mesafe + tehdit maliyeti (veya tehditli kenar yasağı) + kapasite
    "energy"   : "threat" + yük-bağımlı enerji sınırı

İki bağımsız yöntem aynı optimumu vermelidir:
    brute_force() : her müşteri alt kümesi için en iyi sıralama + küme bölümleme
    solve_milp()  : tek-ürünlü yük akışı formülasyonu (scipy / HiGHS)
Yük akışı formülasyonu hem alt turları engeller hem de yük-bağımlı enerjiyi
doğrusal olarak ifade eder (talepler > 0 olduğu sürece).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .instances import Instance

LEVELS = ("distance", "threat", "energy")


@dataclass(frozen=True)
class Config:
    level: str = "energy"
    threat_weight: float = 10.0     # tehdit içindeki her km için ek maliyet
    forbid_threat: bool = False     # True: tehdit bölgesini kesen kenarlar yasak

    def __post_init__(self):
        assert self.level in LEVELS, f"level ∈ {LEVELS}"

    @property
    def use_threat(self) -> bool:
        return self.level in ("threat", "energy")

    @property
    def use_energy(self) -> bool:
        return self.level == "energy"


@dataclass(frozen=True)
class Route:
    order: tuple[int, ...]   # depo hariç ziyaret sırası (örnek içi indeksler)
    length: float            # km
    threat: float            # tehdit bölgesi içinde kalan km
    energy: float            # kWh
    load: float              # kg
    cost: float              # amaç fonksiyonu katkısı


# --------------------------------------------------------------------------
# Tek rota değerlendirme
# --------------------------------------------------------------------------
def evaluate_route(inst: Instance, order, cfg: Config, D=None, T=None) -> Route:
    D = inst.dist if D is None else D
    T = inst.threat_len if T is None else T
    p = inst.params
    seq = [0, *order, 0]
    load = float(sum(inst.demand[c] for c in order))
    total_load = load
    length = threat = energy = 0.0
    for a, b in zip(seq, seq[1:]):
        length += D[a, b]
        threat += T[a, b]
        energy += (p.alpha * (p.mass + load) + p.beta) * D[a, b] / p.v
        if b != 0:
            load -= inst.demand[b]
    cost = length + (cfg.threat_weight * threat if cfg.use_threat else 0.0)
    return Route(tuple(order), length, threat, energy, total_load, cost)


def route_violations(inst: Instance, r: Route, cfg: Config) -> list[str]:
    v = []
    if r.load > inst.params.Q + 1e-9:
        v.append(f"kapasite ({r.load:.2f} > {inst.params.Q} kg)")
    if cfg.use_energy and r.energy > inst.params.emax_kwh + 1e-9:
        v.append(f"enerji ({r.energy:.3f} > {inst.params.emax_kwh:.3f} kWh)")
    if cfg.use_threat and cfg.forbid_threat and r.threat > 1e-9:
        v.append(f"yasak bölge ({r.threat:.2f} km)")
    return v


def check_solution(inst: Instance, orders: list, cfg: Config) -> dict:
    """Bağımsız fizibilite denetimi. Kuantum bit dizilerinden çözülen rotalar da
    buradan geçirilecek (feasibility.py bunu kullanacak)."""
    problems = []
    visited = [c for o in orders for c in o]
    if sorted(visited) != inst.customers:
        missing = set(inst.customers) - set(visited)
        dup = {c for c in visited if visited.count(c) > 1}
        if missing:
            problems.append(f"ziyaret edilmeyen: {sorted(inst.label(c) for c in missing)}")
        if dup:
            problems.append(f"birden fazla ziyaret: {sorted(inst.label(c) for c in dup)}")
    if sum(1 for o in orders if o) > inst.n_vehicles:
        problems.append("İHA sayısı aşıldı")
    routes = [evaluate_route(inst, o, cfg) for o in orders if o]
    for r in routes:
        problems += route_violations(inst, r, cfg)
    return {"feasible": not problems, "problems": problems, "routes": routes,
            "cost": sum(r.cost for r in routes),
            "length": sum(r.length for r in routes)}


# --------------------------------------------------------------------------
# Rota üretimi (rota seçimi / küme bölümleme QUBO'su da bunu kullanacak)
# --------------------------------------------------------------------------
def enumerate_routes(inst: Instance, cfg: Config) -> dict[frozenset, Route]:
    """Her müşteri alt kümesi için uygun sıralamalar içinde en ucuz rotayı döndürür.
    Uygun sıralaması olmayan alt kümeler sözlükte yer almaz."""
    D, T = inst.dist, inst.threat_len
    best: dict[frozenset, Route] = {}
    for k in range(1, inst.n):
        for subset in itertools.combinations(inst.customers, k):
            if inst.demand[list(subset)].sum() > inst.params.Q + 1e-9:
                continue
            cand = None
            for perm in itertools.permutations(subset):
                r = evaluate_route(inst, perm, cfg, D, T)
                if route_violations(inst, r, cfg):
                    continue
                if cand is None or r.cost < cand.cost - 1e-12:
                    cand = r
            if cand is not None:
                best[frozenset(subset)] = cand
    return best


def brute_force(inst: Instance, cfg: Config) -> dict:
    """Tam sayım: müşterileri en fazla K rotaya bölen tüm bölümlemeler."""
    routes = enumerate_routes(inst, cfg)
    K = inst.n_vehicles
    best = {"cost": np.inf, "routes": None}

    def rec(remaining: frozenset, chosen: list, cost: float):
        if not remaining:
            if cost < best["cost"] - 1e-9:
                best.update(cost=cost, routes=list(chosen))
            return
        if len(chosen) == K or cost >= best["cost"]:
            return
        first = min(remaining)                     # simetri kırma
        rest = remaining - {first}
        for k in range(len(rest) + 1):
            for others in itertools.combinations(sorted(rest), k):
                s = frozenset((first, *others))
                if s in routes:
                    chosen.append(routes[s])
                    rec(remaining - s, chosen, cost + routes[s].cost)
                    chosen.pop()

    rec(frozenset(inst.customers), [], 0.0)
    if best["routes"] is None:
        return {"status": "infeasible", "cost": None, "orders": [], "n_routes": len(routes)}
    return {"status": "optimal", "cost": best["cost"],
            "orders": [r.order for r in best["routes"]],
            "n_routes": len(routes)}


# --------------------------------------------------------------------------
# MILP: kenar tabanlı model + tek-ürünlü yük akışı (scipy.optimize.milp / HiGHS)
# --------------------------------------------------------------------------
def solve_milp(inst: Instance, cfg: Config, time_limit: float = 60.0) -> dict:
    from scipy.optimize import Bounds, LinearConstraint, milp

    n, K, p = inst.n, inst.n_vehicles, inst.params
    if (inst.demand[1:] <= 0).any():
        raise ValueError("Yük akışı alt tur engellemesi için tüm talepler > 0 olmalı")
    D, T = inst.dist, inst.threat_len
    arcs = [(i, j) for i in range(n) for j in range(n) if i != j]
    A = len(arcs)
    nx = K * A                       # x[k,a] ikili, f[k,a] sürekli (yük, kg)
    X = lambda k, a: k * A + a
    F = lambda k, a: nx + k * A + a
    nv = 2 * nx

    c = np.zeros(nv)
    lb, ub = np.zeros(nv), np.full(nv, np.inf)
    for k in range(K):
        for a, (i, j) in enumerate(arcs):
            c[X(k, a)] = D[i, j] + (cfg.threat_weight * T[i, j] if cfg.use_threat else 0)
            ub[X(k, a)] = 1
            if cfg.use_threat and cfg.forbid_threat and T[i, j] > 1e-9:
                ub[X(k, a)] = 0
            ub[F(k, a)] = 0 if j == 0 else p.Q     # depoya dönüşte yük 0
    integrality = np.r_[np.ones(nx), np.zeros(nx)]

    rows, rlb, rub = [], [], []

    def add(coefs: dict, lo, hi):
        row = np.zeros(nv)
        for idx, v in coefs.items():
            row[idx] += v
        rows.append(row); rlb.append(lo); rub.append(hi)

    out_arcs = {i: [a for a, (s, _) in enumerate(arcs) if s == i] for i in range(n)}
    in_arcs = {i: [a for a, (_, t) in enumerate(arcs) if t == i] for i in range(n)}

    for i in inst.customers:                     # her müşteri tam bir kez
        add({X(k, a): 1 for k in range(K) for a in out_arcs[i]}, 1, 1)
    for k in range(K):
        add({X(k, a): 1 for a in out_arcs[0]}, 0, 1)           # depodan en fazla 1 çıkış
        for i in range(n):                                       # akış korunumu
            co = {X(k, a): 1 for a in in_arcs[i]}
            for a in out_arcs[i]:
                co[X(k, a)] = co.get(X(k, a), 0) - 1
            add(co, 0, 0)
        for i in inst.customers:                                 # yük akışı: giren - çıkan = talep
            co = {F(k, a): 1 for a in in_arcs[i]}
            for a in out_arcs[i]:
                co[F(k, a)] = -1
            for a in out_arcs[i]:
                co[X(k, a)] = -inst.demand[i]
            add(co, 0, 0)
        for a in range(A):                                       # f ≤ Q x
            add({F(k, a): 1, X(k, a): -p.Q}, -np.inf, 0)
        if cfg.use_energy:                                       # yük-bağımlı enerji
            co = {}
            for a, (i, j) in enumerate(arcs):
                co[X(k, a)] = (p.alpha * p.mass + p.beta) * D[i, j] / p.v
                co[F(k, a)] = p.alpha * D[i, j] / p.v
            add(co, -np.inf, p.emax_kwh)

    res = milp(c, constraints=LinearConstraint(np.array(rows), rlb, rub),
               integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        return {"status": "infeasible", "cost": None, "orders": [], "n_vars": nx}

    x = res.x
    orders = []
    for k in range(K):
        succ = {arcs[a][0]: arcs[a][1] for a in range(A) if x[X(k, a)] > 0.5}
        if 0 not in succ:
            continue
        order, cur = [], succ[0]
        while cur != 0:
            order.append(cur)
            cur = succ[cur]
        orders.append(tuple(order))
    return {"status": "optimal" if res.status == 0 else res.message,
            "cost": float(res.fun), "orders": orders, "n_vars": nx}


def describe(inst: Instance, orders, cfg: Config) -> str:
    chk = check_solution(inst, orders, cfg)
    lines = []
    for k, r in enumerate(chk["routes"], 1):
        path = " → ".join(["D", *[inst.label(c) for c in r.order], "D"])
        lines.append(f"  İHA{k}: {path:<28} uzunluk {r.length:7.2f} km | yük {r.load:4.2f} kg | "
                     f"enerji {r.energy:.3f} kWh | tehdit {r.threat:5.2f} km")
    status = "GEÇERLİ" if chk["feasible"] else "GEÇERSİZ: " + "; ".join(chk["problems"])
    lines.append(f"  toplam uzunluk {chk['length']:.2f} km, maliyet {chk['cost']:.2f} → {status}")
    return "\n".join(lines)
