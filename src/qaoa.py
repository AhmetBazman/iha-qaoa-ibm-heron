"""QAOA: kesin statevector simülasyonu (numpy), parametre optimizasyonu ve metrikler.

Bu modül Qiskit'ten BAĞIMSIZDIR. İki amacı var:
  1. Parametreleri hızlı ve gürültüsüz bulmak (QPU kotası harcamadan).
  2. Qiskit uygulamasını (qaoa_qiskit.py) çapraz doğrulamak: aynı parametrelerle
     iki uygulamanın olasılık dağılımları birebir aynı olmalıdır.

Konvansiyon (qaoa_qiskit.py ile aynı):
    |ψ(γ,β)⟩ = Π_l [ e^{-i β_l Σ X} e^{-i γ_l H} ] |+⟩^n
    H = (Σ h_i Z_i + Σ J_ij Z_i Z_j) / ölçek,  ölçek = max(|h|, |J|)
    e^{-i γ h Z} = RZ(2γh),  e^{-i γ J ZZ} = RZZ(2γJ),  e^{-i β X} = RX(2β)
Bit sırası: indeks k'nin i'nci biti = qubit i (Qiskit küçük-uçlu sırası).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .instances import Instance
from .qubo import QUBO, all_bitstrings, feasible_indices, to_ising


# --------------------------------------------------------------------------
# Problem hazırlığı: tüm durumların enerjileri
# --------------------------------------------------------------------------
@dataclass
class QAOAProblem:
    qubo: QUBO
    energies: np.ndarray          # QUBO enerjisi, 2^n
    h_diag: np.ndarray            # normalize Ising köşegeni (faz için), 2^n
    scale: float
    feasible: np.ndarray          # bool maske, 2^n
    optimal: np.ndarray           # bool maske: geçerli ve minimum enerjili
    e_min: float
    order: np.ndarray = field(repr=False)   # enerjiye göre sıralı indeksler (CVaR)

    @property
    def n(self) -> int:
        return self.qubo.n


def prepare(qubo: QUBO, inst: Instance | None = None, max_qubits: int = 24) -> QAOAProblem:
    if qubo.n > max_qubits:
        raise ValueError(f"{qubo.n} qubit numpy simülasyonu için fazla (sınır {max_qubits})")
    E = np.empty(1 << qubo.n)
    for idx, X in all_bitstrings(qubo.n):
        E[idx] = qubo.energies(X)
    isg = to_ising(qubo)
    scale = float(max(np.abs(isg.h).max(initial=0), np.abs(isg.J).max(initial=0))) or 1.0
    h_diag = (E - isg.offset) / scale
    feas = np.zeros(1 << qubo.n, bool)
    if inst is not None and qubo.meta.get("encoding") == "route_selection":
        feas[feasible_indices(inst, qubo)] = True
    else:                                    # kodlamadan bağımsız yedek: taban enerji = geçerli
        feas[np.isclose(E, E.min())] = True
    e_min = float(E[feas].min()) if feas.any() else float(E.min())
    opt = feas & np.isclose(E, e_min, atol=1e-9)
    return QAOAProblem(qubo, E, h_diag, scale, feas, opt, e_min, np.argsort(E, kind="stable"))


# --------------------------------------------------------------------------
# Statevector simülasyonu
# --------------------------------------------------------------------------
def statevector(prob: QAOAProblem, gammas, betas) -> np.ndarray:
    n = prob.n
    psi = np.full(1 << n, (1 / np.sqrt(2)) ** n, dtype=complex)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * prob.h_diag)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):
            v = psi.reshape(1 << (n - q - 1), 2, 1 << q)
            a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = c * a0 + s * a1
            v[:, 1, :] = s * a0 + c * a1
    return psi


def probabilities(prob: QAOAProblem, params) -> np.ndarray:
    p = len(params) // 2
    return np.abs(statevector(prob, params[:p], params[p:])) ** 2


def expectation(prob: QAOAProblem, probs) -> float:
    return float(probs @ prob.energies)


def cvar(prob: QAOAProblem, probs, alpha: float) -> float:
    """En düşük enerjili α olasılık kütlesinin ortalama enerjisi (Barkoutsos vd. 2020)."""
    p_sorted = probs[prob.order]
    cum = np.cumsum(p_sorted)
    k = min(int(np.searchsorted(cum, alpha)), len(cum) - 1)   # α≈1 yuvarlama koruması
    w = p_sorted[: k + 1].copy()
    if cum[k] > alpha:
        w[-1] -= cum[k] - alpha
    return float(w @ prob.energies[prob.order[: k + 1]] / w.sum())


# --------------------------------------------------------------------------
# Metrikler
# --------------------------------------------------------------------------
def metrics(prob: QAOAProblem, probs, shots: int = 4000, seed: int = 0) -> dict:
    n_states = 1 << prob.n
    p_opt = float(probs[prob.optimal].sum())
    p_feas = float(probs[prob.feasible].sum())
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_states, size=shots, p=probs / probs.sum())
    feas_s = sample[prob.feasible[sample]]
    best = float(prob.energies[feas_s].min()) if len(feas_s) else float("nan")
    return {
        "P_opt": p_opt,
        "P_gecerli": p_feas,
        "P_opt_rastgele": float(prob.optimal.sum() / n_states),
        "P_gecerli_rastgele": float(prob.feasible.sum() / n_states),
        "kazanc_opt": p_opt / (prob.optimal.sum() / n_states),   # rastgeleye göre kaç kat
        "beklenen_enerji": expectation(prob, probs),
        "ornekte_opt_bulundu": bool(prob.optimal[sample].any()),
        "ornek_en_iyi_gecerli_enerji": best,
        "ornek_gecerli_oran": len(feas_s) / shots,
        "shots": shots,
    }


# --------------------------------------------------------------------------
# Optimizasyon
# --------------------------------------------------------------------------
def _objective(prob, kind, alpha):
    def f(params):
        pr = probabilities(prob, params)
        return expectation(prob, pr) if kind == "expectation" else cvar(prob, pr, alpha)
    return f


def _interp(params_p):
    """p → p+1 için INTERP sıcak başlatması (Zhou vd. 2020)."""
    p = len(params_p) // 2
    def up(x):
        x = np.r_[0.0, x, 0.0]
        return np.array([(i / p) * x[i] + ((p - i) / p) * x[i + 1] for i in range(p + 1)])
    return np.r_[up(params_p[:p]), up(params_p[p:])]


def optimize(prob: QAOAProblem, p_max: int = 3, objective: str = "expectation",
             alpha: float = 0.1, grid: int = 24, maxiter: int = 300,
             restarts: int = 2, seed: int = 0) -> list[dict]:
    """p = 1 … p_max için QAOA parametrelerini bulur.
    p=1: ızgara tarama + en iyi noktalardan COBYLA; p>1: INTERP ile sıcak başlatma."""
    rng = np.random.default_rng(seed)
    f = _objective(prob, objective, alpha)
    out = []
    t0 = time.perf_counter()
    # β'nın periyodu π'dir (e^{-iπX} = −I, global faz); γ için [0, π) normalize
    # Hamiltonyende yeterli bulundu. İlk sürümde β ∈ [0, π/2) taranıyordu ve
    # p=1 optimumu (β≈2,7) kaçırılıyordu.
    gs = np.linspace(0, np.pi, grid, endpoint=False)[1:]
    bs = np.linspace(0, np.pi, grid, endpoint=False)[1:]
    vals = sorted(((f(np.array([g, b])), g, b) for g in gs for b in bs))
    starts = [np.array([g, b]) for _, g, b in vals[:restarts]]
    best = None
    for x0 in starts:
        r = minimize(f, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.1})
        if best is None or r.fun < best.fun:
            best = r
    params = best.x
    out.append(_record(prob, params, best, 1, objective, alpha, time.perf_counter() - t0, seed))
    for p in range(2, p_max + 1):
        t0 = time.perf_counter()
        cands = [_interp(params)]
        cands += [cands[0] + rng.normal(0, 0.05, len(cands[0])) for _ in range(restarts - 1)]
        best = None
        for x0 in cands:
            r = minimize(f, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.1})
            if best is None or r.fun < best.fun:
                best = r
        params = best.x
        out.append(_record(prob, params, best, p, objective, alpha, time.perf_counter() - t0, seed))
    return out


def _record(prob, params, res, p, objective, alpha, dt, seed):
    pr = probabilities(prob, params)
    m = metrics(prob, pr, seed=seed)
    m.update({"p": p, "amac": objective if objective == "expectation" else f"cvar{alpha}",
              "gammas": params[:p].tolist(), "betas": params[p:].tolist(),
              "fonksiyon_degerlendirme": int(res.nfev), "sure_s": dt, "olcek": prob.scale})
    return m
