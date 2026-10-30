"""QUBO kodlamaları ve Ising dönüşümü.

Şu an uygulanan kodlama: ROTA SEÇİMİ (küme bölümleme)
-----------------------------------------------------
1. Klasik ön adım: enumerate_routes() her müşteri alt kümesi için kapasite,
   enerji ve (yasak modda) tehdit koşullarını sağlayan en ucuz rotayı üretir.
   Yük-bağımlı enerji böylece TAM olarak modele girer.
2. Her aday rota r için bir ikili değişken y_r (1 = rota seçildi).
3. QUBO:
       E(y, s) = Σ_r c'_r y_r                                   (normalize maliyet)
               + A Σ_i (Σ_{r ∋ i} y_r − 1)²                     (her müşteri tam 1 kez)
               + A (Σ_r y_r + Σ_j 2^j s_j − K)²                 (en fazla K rota)
   s_j: "en fazla K" eşitsizliği için ikili slack değişkenleri.
   c'_r = c_r / max_r c_r  → maliyetler [0, 1] aralığında (QAOA açıları için uygun ölçek).

Ceza katsayısı A için güvenli alt sınır: herhangi bir kısıt ihlali enerjiyi en az A
artırır; optimumun normalize maliyeti ≤ K olduğundan A > K yeterlidir.
Varsayılan A = penalty_factor · K (penalty_factor = 1.5).

Sonraki aşamada aynı arayüzle kenar tabanlı ve konum tabanlı kodlamalar eklenecek.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .classical import Config, Route, check_solution, enumerate_routes
from .instances import Instance


# --------------------------------------------------------------------------
# Genel QUBO yapısı
# --------------------------------------------------------------------------
@dataclass
class QUBO:
    """E(x) = xᵀ Q x + offset;  Q üst üçgen, köşegen = doğrusal terimler."""
    Q: np.ndarray
    offset: float
    names: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def n_couplings(self) -> int:
        """Sıfır olmayan ikili etkileşim sayısı (QAOA'da her biri bir RZZ kapısı)."""
        return int(np.count_nonzero(np.triu(self.Q, 1)))

    def energy(self, x) -> float:
        x = np.asarray(x, float)
        return float(x @ self.Q @ x + self.offset)

    def energies(self, X: np.ndarray) -> np.ndarray:
        """X: (m, n) 0/1 matrisi → m enerji (vektörel)."""
        return np.einsum("ij,jk,ik->i", X, self.Q, X) + self.offset


class _Builder:
    def __init__(self, names):
        self.names = list(names)
        self.Q = np.zeros((len(names), len(names)))
        self.offset = 0.0

    def add_linear(self, i, a):
        self.Q[i, i] += a

    def add_quadratic(self, i, j, a):
        if i == j:
            self.Q[i, i] += a
        else:
            i, j = min(i, j), max(i, j)
            self.Q[i, j] += a

    def add_square(self, coefs: dict[int, float], const: float, weight: float):
        """weight · (Σ a_v x_v + const)²  — x_v² = x_v kullanılarak açılır."""
        items = list(coefs.items())
        for k, (u, a) in enumerate(items):
            self.add_linear(u, weight * (a * a + 2 * a * const))
            for v, b in items[k + 1:]:
                self.add_quadratic(u, v, weight * 2 * a * b)
        self.offset += weight * const * const

    def build(self, meta) -> QUBO:
        return QUBO(self.Q, self.offset, self.names, meta)


# --------------------------------------------------------------------------
# Rota seçimi (küme bölümleme) kodlaması
# --------------------------------------------------------------------------
def build_route_selection(inst: Instance, cfg: Config, penalty: float | None = None,
                          penalty_factor: float = 1.5, count_constraint: bool = True,
                          max_routes: int | None = None) -> QUBO:
    """count_constraint=False → SEYREK varyant: "en fazla K rota" terimi QUBO'ya konmaz
    (slack yok, tüm rota çiftlerini bağlayan terim yok → %40-45 daha az etkileşim).
    K'dan fazla rota kullanan ölçümler sonradan elenir (check_solution bunu zaten yapar).
    Bedeli: taban durum K'dan fazla rota kullanan bir çözüm olabilir (garanti kaybolur)."""
    routes_by_set = enumerate_routes(inst, cfg)
    routes: list[Route] = list(routes_by_set.values())
    n_all = len(routes)
    if max_routes is not None and len(routes) > max_routes:
        # BUDAMA: müşteri başına maliyeti en düşük max_routes rota tutulur (sezgisel;
        # optimum elenebilir → deneylerde klasik optimumla mutlaka karşılaştırılır).
        routes = sorted(routes, key=lambda r: r.cost / len(r.order))[:max_routes]
    K = inst.n_vehicles
    uncovered = set(inst.customers) - {c for r in routes for c in r.order}

    if count_constraint:
        n_slack = math.ceil(math.log2(K)) if K > 1 else 0  # Σy ∈ [1, K] ⇒ slack ∈ [0, K-1]
    else:
        n_slack = 0
    names = [f"r{k}:" + "-".join(inst.label(c) for c in r.order) for k, r in enumerate(routes)]
    names += [f"s{j}" for j in range(n_slack)]
    b = _Builder(names)

    cmax = max((r.cost for r in routes), default=1.0)
    A = penalty if penalty is not None else penalty_factor * K

    for k, r in enumerate(routes):                         # amaç
        b.add_linear(k, r.cost / cmax)
    for i in inst.customers:                               # her müşteri tam bir kez
        cover = {k: 1.0 for k, r in enumerate(routes) if i in r.order}
        if cover:
            b.add_square(cover, -1.0, A)
    if count_constraint and K >= 1:                        # en fazla K rota
        co = {k: 1.0 for k in range(len(routes))}
        for j in range(n_slack):
            co[len(routes) + j] = float(2 ** j)
        b.add_square(co, -float(K), A)

    return b.build({
        "encoding": "route_selection", "instance": inst.name, "level": cfg.level,
        "routes": routes, "n_route_vars": len(routes), "n_slack": n_slack,
        "count_constraint": count_constraint, "n_routes_all": n_all,
        "penalty": A, "cost_scale": cmax, "uncovered": sorted(uncovered),
    })


def feasible_energies(inst: Instance, qubo: QUBO) -> np.ndarray:
    """Kısıtları sağlayan tüm bit dizilerinin QUBO enerjileri, küçükten büyüğe.
    (Geçerli dizide ceza sıfırdır; enerji = seçilen rotaların normalize maliyeti.)
    Sayısının 2^n'e oranı, rastgele örneklemenin geçerli çözüm bulma olasılığıdır;
    QAOA bu taban çizgisini geçmelidir."""
    routes = qubo.meta["routes"]
    sets = [frozenset(r.order) for r in routes]
    cmax, K, out = qubo.meta["cost_scale"], inst.n_vehicles, []

    def rec(remaining, used, cost):
        if not remaining:
            out.append(cost)
            return
        if used == K:
            return
        first = min(remaining)
        for s, r in zip(sets, routes):
            if first in s and s <= remaining:
                rec(remaining - s, used + 1, cost + r.cost / cmax)

    rec(frozenset(inst.customers), 0, 0.0)
    return np.sort(np.array(out))


def feasible_indices(inst: Instance, qubo: QUBO) -> np.ndarray:
    """Kısıtları sağlayan bit dizilerinin tamsayı indeksleri (bit i = değişken i).
    Rota seçimi kodlamasında slack bitleri de doğru değere ayarlanır."""
    routes = qubo.meta["routes"]
    nr, ns, K = len(routes), qubo.meta["n_slack"], inst.n_vehicles
    sets = [frozenset(r.order) for r in routes]
    out = []

    count = qubo.meta.get("count_constraint", True)

    def rec(remaining, chosen):
        if not remaining:
            base = sum(1 << k for k in chosen)
            if not count:                      # seyrek varyant: slack yok
                out.append(base)
                return
            s = K - len(chosen)
            if 0 <= s < 2 ** ns or (ns == 0 and s == 0):
                out.append(base + (s << nr))
            return
        if len(chosen) == K:
            return
        first = min(remaining)
        for k, st in enumerate(sets):
            if first in st and st <= remaining:
                rec(remaining - st, chosen + [k])

    rec(frozenset(inst.customers), [])
    return np.array(sorted(out), dtype=np.int64)


def feasible_count(inst: Instance, qubo: QUBO) -> int:
    return len(feasible_energies(inst, qubo))


def decode_route_selection(inst: Instance, qubo: QUBO, x, cfg: Config) -> dict:
    """Bit dizisi → rotalar → BAĞIMSIZ fizibilite denetimi (check_solution)."""
    routes = qubo.meta["routes"]
    orders = [routes[k].order for k in range(len(routes)) if x[k] > 0.5]
    res = check_solution(inst, orders, cfg)
    res["orders"] = orders
    return res


# --------------------------------------------------------------------------
# Tam sayım (yalnız küçük QUBO'lar için, n ≲ 26)
# --------------------------------------------------------------------------
def all_bitstrings(n: int, chunk: int = 1 << 16):
    """0 … 2^n−1 arasındaki tüm durumlar, (m, n) matris parçaları olarak.
    Bit sırası: x[i] = (indeks >> i) & 1  (Qiskit'in küçük-uçlu sırasıyla aynı)."""
    shifts = np.arange(n)
    for start in range(0, 1 << n, chunk):
        idx = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        yield idx, ((idx[:, None] >> shifts) & 1).astype(float)


def exhaustive(qubo: QUBO, keep: int = 10) -> dict:
    """En düşük enerjili `keep` durumu döndürür."""
    if qubo.n > 26:
        raise ValueError(f"{qubo.n} değişken tam sayım için çok büyük")
    best_e, best_i = np.empty(0), np.empty(0, dtype=np.int64)
    for idx, X in all_bitstrings(qubo.n):
        e = qubo.energies(X)
        k = min(keep, len(e))
        sel = np.argpartition(e, k - 1)[:k]
        best_e = np.r_[best_e, e[sel]]
        best_i = np.r_[best_i, idx[sel]]
        o = np.argsort(best_e)[:keep]
        best_e, best_i = best_e[o], best_i[o]
    states = ((best_i[:, None] >> np.arange(qubo.n)) & 1).astype(int)
    return {"energies": best_e, "indices": best_i, "states": states}


def solve_qubo_exact(qubo: QUBO, time_limit: float = 120.0) -> dict:
    """QUBO'nun kesin global minimumu: ikili çarpımlar doğrusallaştırılıp MILP ile
    çözülür (w_ij = x_i x_j). Tam sayımın yetmediği büyüklüklerde (≈30–100 değişken)
    QUBO'yu doğrulamak için kullanılır."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = qubo.n
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if qubo.Q[i, j] != 0]
    nv = n + len(pairs)
    c = np.r_[np.diag(qubo.Q), [qubo.Q[i, j] for i, j in pairs]]
    rows, lo, hi = [], [], []
    for p, (i, j) in enumerate(pairs):
        w = n + p
        if qubo.Q[i, j] > 0:                     # minimizasyon w'yi aşağı iter: w ≥ x_i + x_j − 1
            r = np.zeros(nv); r[i] = r[j] = 1; r[w] = -1
            rows.append(r); lo.append(-np.inf); hi.append(1)
        else:                                    # w'yi yukarı iter: w ≤ x_i, w ≤ x_j
            for v in (i, j):
                r = np.zeros(nv); r[w] = 1; r[v] = -1
                rows.append(r); lo.append(-np.inf); hi.append(0)
    cons = [LinearConstraint(np.array(rows), lo, hi)] if rows else []
    res = milp(c, constraints=cons, integrality=np.r_[np.ones(n), np.zeros(len(pairs))],
               bounds=Bounds(0, 1), options={"time_limit": time_limit})
    x = np.round(res.x[:n]).astype(int)
    return {"x": x, "energy": qubo.energy(x), "status": res.message}


# --------------------------------------------------------------------------
# Ising dönüşümü:  x = (1 − z) / 2,  z ∈ {+1, −1}
# --------------------------------------------------------------------------
@dataclass
class Ising:
    """E(z) = Σ h_i z_i + Σ_{i<j} J_ij z_i z_j + offset."""
    h: np.ndarray
    J: np.ndarray     # üst üçgen
    offset: float

    def energy(self, z) -> float:
        z = np.asarray(z, float)
        return float(self.h @ z + z @ self.J @ z + self.offset)


def to_ising(q: QUBO) -> Ising:
    n = q.n
    h, J, off = np.zeros(n), np.zeros((n, n)), q.offset
    for i in range(n):
        a = q.Q[i, i]                       # a·x_i = a/2 − a/2·z_i
        off += a / 2
        h[i] -= a / 2
        for j in range(i + 1, n):
            b = q.Q[i, j]                   # b·x_i x_j = b/4 (1 − z_i − z_j + z_i z_j)
            if b:
                off += b / 4
                h[i] -= b / 4
                h[j] -= b / 4
                J[i, j] += b / 4
    return Ising(h, J, off)


def to_sparse_pauli_op(ising: Ising, tol: float = 1e-12):
    """Qiskit maliyet operatörü (sabit terim hariç; offset ayrıca eklenir).
    Qiskit küçük-uçludur: qubit i ↔ ölçüm dizgisinin SAĞDAN i'nci karakteri."""
    from qiskit.quantum_info import SparsePauliOp
    n = len(ising.h)
    terms = [("Z", [i], ising.h[i]) for i in range(n) if abs(ising.h[i]) > tol]
    terms += [("ZZ", [i, j], ising.J[i, j]) for i in range(n) for j in range(i + 1, n)
              if abs(ising.J[i, j]) > tol]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify()


def bitstring_to_x(bitstring: str) -> np.ndarray:
    """Qiskit ölçüm dizgisi ('0110…', sağdaki = qubit 0) → x vektörü."""
    return np.array([int(c) for c in reversed(bitstring)])
