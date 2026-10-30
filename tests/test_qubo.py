"""QUBO kodlamasının doğrulama testleri.

Çalıştırma:  python -m pytest -q   veya   python -m tests.test_qubo
Qiskit kurulu değilse Qiskit testi atlanır.
"""
import numpy as np

from src.classical import LEVELS, Config, brute_force
from src.instances import (load_darlan_zone, load_mdrp, random_subinstances,
                           scale_zone_to_instance, subinstance, with_threats)
from src.qubo import (all_bitstrings, bitstring_to_x, build_route_selection,
                      decode_route_selection, exhaustive, feasible_energies,
                      solve_qubo_exact, to_ising)


def _six(cfg_level="energy"):
    full = load_mdrp("MDRP-P-n21-k2")
    inst = subinstance(full, [4, 8, 17, 18, 20])
    z, b = load_darlan_zone()
    return with_threats(inst, [scale_zone_to_instance(z, b, inst)])


def test_ground_state_equals_classical_optimum_six_node():
    inst = _six()
    for level in LEVELS:
        cfg = Config(level)
        q = build_route_selection(inst, cfg)
        dec = decode_route_selection(inst, q, solve_qubo_exact(q)["x"], cfg)
        assert dec["feasible"], level
        assert abs(dec["cost"] - brute_force(inst, cfg)["cost"]) < 1e-6, level


def test_exhaustive_and_milp_agree():
    inst = _six()
    q = build_route_selection(inst, Config("energy"))
    assert q.n == 21
    assert abs(exhaustive(q, keep=1)["energies"][0] - solve_qubo_exact(q)["energy"]) < 1e-9


def test_random_subinstances():
    full = load_mdrp("MDRP-P-n21-k2")
    z, b = load_darlan_zone()
    for n_c in (3, 4):
        for inst in random_subinstances(full, n_c, 4, seed=11):
            inst = with_threats(inst, [scale_zone_to_instance(z, b, inst)])
            for level in LEVELS:
                cfg = Config(level)
                q = build_route_selection(inst, cfg)
                ex = exhaustive(q, keep=1)
                dec = decode_route_selection(inst, q, ex["states"][0], cfg)
                bf = brute_force(inst, cfg)
                assert dec["feasible"] == (bf["status"] == "optimal")
                if dec["feasible"]:
                    assert abs(dec["cost"] - bf["cost"]) < 1e-6
                    assert abs(ex["energies"][0] - feasible_energies(inst, q)[0]) < 1e-9


def test_small_penalty_breaks_ground_state():
    inst = _six()
    cfg = Config("energy")
    q = build_route_selection(inst, cfg, penalty=0.1)
    dec = decode_route_selection(inst, q, exhaustive(q, keep=1)["states"][0], cfg)
    assert not dec["feasible"]


def test_ising_matches_qubo_on_all_states():
    full = load_mdrp("MDRP-P-n21-k2")
    inst = subinstance(full, [4, 17, 20, 8])
    q = build_route_selection(inst, Config("distance"))
    isg = to_ising(q)
    for _, X in all_bitstrings(q.n):
        Z = 1 - 2 * X
        e_ising = Z @ isg.h + np.einsum("ij,jk,ik->i", Z, isg.J, Z) + isg.offset
        assert np.allclose(e_ising, q.energies(X))


def test_qiskit_operator_diagonal():
    try:
        from src.qubo import to_sparse_pauli_op
        import qiskit  # noqa: F401
    except ImportError:
        print("   (qiskit kurulu değil, atlandı)")
        return
    full = load_mdrp("MDRP-P-n21-k2")
    inst = subinstance(full, [4, 17, 20, 8])
    q = build_route_selection(inst, Config("distance"))
    isg = to_ising(q)
    op = to_sparse_pauli_op(isg)
    diag = np.real(op.to_matrix(sparse=True).diagonal()) + isg.offset
    for idx, X in all_bitstrings(q.n):
        assert np.allclose(diag[idx], q.energies(X))
    # ölçüm dizgisi sırası: indeks 5 = ...0101 → x0 = 1, x1 = 0, x2 = 1
    bs = format(5, f"0{q.n}b")
    assert list(bitstring_to_x(bs)[:3]) == [1, 0, 1]


def test_sparse_variant_named_instances():
    """Seyrek varyant: adlandırılmış örneklerde taban durum hâlâ klasik optimum."""
    from experiments.common import LEVEL_CFG, named_instance
    for key in ("4d", "5d", "6d"):
        inst = named_instance(key)
        for level in ("distance", "energy"):
            cfg = LEVEL_CFG[level]
            dense = build_route_selection(inst, cfg)
            q = build_route_selection(inst, cfg, count_constraint=False)
            assert q.meta["n_slack"] == 0 and q.n_couplings < dense.n_couplings
            dec = decode_route_selection(inst, q, solve_qubo_exact(q)["x"], cfg)
            assert dec["feasible"], (key, level)
            assert abs(dec["cost"] - brute_force(inst, cfg)["cost"]) < 1e-6


def test_sparse_feasible_indices_decode():
    from src.qubo import feasible_indices
    from experiments.common import LEVEL_CFG, named_instance
    inst = named_instance("5d"); cfg = LEVEL_CFG["energy"]
    q = build_route_selection(inst, cfg, count_constraint=False)
    idx = feasible_indices(inst, q)
    assert len(idx) == len(feasible_energies(inst, q))
    for k in idx:
        x = [(k >> i) & 1 for i in range(q.n)]
        assert decode_route_selection(inst, q, x, cfg)["feasible"]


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
