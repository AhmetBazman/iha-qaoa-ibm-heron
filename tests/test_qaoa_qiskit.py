"""Qiskit uygulamasının numpy uygulamasıyla çapraz doğrulaması.
Qiskit / Aer kurulu değilse testler atlanır. IBM hesabına BAĞLANMAZ."""
import numpy as np

from src.classical import Config
from src.instances import load_mdrp, subinstance
from src.qaoa import prepare, probabilities
from src.qubo import build_route_selection, to_ising


def _have(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        print(f"   ({mod} kurulu değil, atlandı)")
        return False


def _setup():
    inst = subinstance(load_mdrp("MDRP-P-n21-k2"), [4, 17, 20])
    q = build_route_selection(inst, Config("energy"))
    return inst, q, prepare(q, inst), to_ising(q)


def test_qiskit_statevector_equals_numpy():
    if not _have("qiskit"):
        return
    from src.qaoa_qiskit import circuit_for, statevector_probs
    _, _, pr, isg = _setup()
    for g, b in [([0.4], [2.6]), ([0.37, 0.81], [0.22, 2.55]), ([0.1, 0.2, 0.3], [1.0, 0.5, 0.2])]:
        p_np = probabilities(pr, np.r_[g, b])
        p_qk = statevector_probs(circuit_for(pr, isg, g, b, measure=False))
        assert np.abs(p_np - p_qk).max() < 1e-9, (g, b, np.abs(p_np - p_qk).max())


def test_counts_bit_order():
    if not _have("qiskit_aer"):
        return
    from qiskit_aer import AerSimulator
    from src.qaoa_qiskit import circuit_for, counts_metrics, counts_to_index
    _, _, pr, isg = _setup()
    g, b = [0.4], [2.6]
    qc = circuit_for(pr, isg, g, b)
    counts = AerSimulator(method="statevector").run(qc, shots=200_000, seed_simulator=1).result().get_counts()
    emp = np.zeros(2 ** pr.n)
    for k, c in counts_to_index(counts).items():
        emp[k] = c / 200_000
    exact = probabilities(pr, np.r_[g, b])
    assert np.abs(emp - exact).max() < 0.01      # örnekleme gürültüsü sınırı
    m = counts_metrics(pr, counts)
    assert abs(m["P_opt"] - exact[pr.optimal].sum()) < 0.01


def test_noisy_simulation_runs():
    if not (_have("qiskit_aer") and _have("qiskit_ibm_runtime")):
        return
    from src.qaoa_qiskit import run_noisy
    _, _, pr, isg = _setup()
    m = run_noisy(pr, isg, [0.4], [2.6], shots=2000)
    assert m["iki_qubit_kapi"] > 0 and 0 <= m["P_opt"] <= 1
    print(f"   gürültülü sim: {m['backend']}, P(opt)={m['P_opt']:.3f}, "
          f"iki-qubit kapı {m['iki_qubit_kapi']}, derinlik {m['derinlik']}")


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
