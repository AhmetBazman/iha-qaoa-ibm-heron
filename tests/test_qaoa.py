"""numpy QAOA simülatörünün testleri (Qiskit gerekmez)."""
import numpy as np
from scipy.linalg import expm

from src.classical import Config
from src.instances import load_mdrp, subinstance
from src.qaoa import cvar, expectation, metrics, optimize, prepare, probabilities, statevector
from src.qubo import build_route_selection, decode_route_selection, feasible_indices


def _prob(cust=(4, 17, 20), level="energy"):
    inst = subinstance(load_mdrp("MDRP-P-n21-k2"), list(cust))
    q = build_route_selection(inst, Config(level))
    return inst, q, prepare(q, inst)


def test_statevector_matches_matrix_exponential():
    _, q, pr = _prob()
    n = q.n
    X, I = np.array([[0, 1], [1, 0]]), np.eye(2)

    def op(k):
        m = np.array([[1.0]])
        for j in reversed(range(n)):
            m = np.kron(m, X if j == k else I)
        return m
    HX = sum(op(k) for k in range(n))
    g, b = [0.37, 0.81], [0.22, 2.55]
    psi = np.ones(2 ** n) / np.sqrt(2 ** n)
    for gg, bb in zip(g, b):
        psi = expm(-1j * bb * HX) @ (np.exp(-1j * gg * pr.h_diag) * psi)
    assert np.abs(psi - statevector(pr, g, b)).max() < 1e-10


def test_feasible_mask_matches_decoder():
    inst, q, pr = _prob((4, 8, 17, 20))
    cfg = Config("energy")
    idx = feasible_indices(inst, q)
    for k in idx:
        x = [(k >> i) & 1 for i in range(q.n)]
        assert decode_route_selection(inst, q, x, cfg)["feasible"]
    # geçerli durumların cezası sıfır: enerji = normalize rota maliyetleri toplamı
    for k in idx:
        x = np.array([(k >> i) & 1 for i in range(q.n)])
        cost = sum(q.meta["routes"][r].cost for r in range(q.meta["n_route_vars"]) if x[r]) / q.meta["cost_scale"]
        assert abs(pr.energies[k] - cost) < 1e-9


def test_cvar_limits():
    _, _, pr = _prob()
    P = probabilities(pr, np.array([0.5, 2.7]))
    assert abs(cvar(pr, P, 1.0) - expectation(pr, P)) < 1e-9          # α=1 → beklenen değer
    assert cvar(pr, P, 0.05) <= expectation(pr, P) + 1e-12


def test_optimizer_beats_random_guessing():
    _, _, pr = _prob()
    res = optimize(pr, p_max=2, objective="cvar", alpha=0.1)
    assert res[-1]["kazanc_opt"] > 3          # rastgeleden en az 3 kat iyi
    assert res[-1]["P_opt"] >= res[0]["P_opt"] - 1e-9


def test_uniform_state_metrics():
    _, q, pr = _prob()
    P = np.full(2 ** q.n, 1 / 2 ** q.n)
    m = metrics(pr, P)
    assert abs(m["P_opt"] - m["P_opt_rastgele"]) < 1e-12


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"OK    {name}")
            except AssertionError as e:
                fails += 1; print(f"HATA  {name}: {e!r}")
    sys.exit(1 if fails else 0)
