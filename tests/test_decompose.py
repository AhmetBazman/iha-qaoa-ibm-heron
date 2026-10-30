"""İki aşamalı ayrıştırmanın testleri."""
import numpy as np

from experiments.common import LEVEL_CFG, named_instance
from src.classical import brute_force
from src.decompose import all_splits, build_assignment, split_from_bits


def test_assignment_size_and_fixed_customer():
    inst = named_instance("6d")
    q = build_assignment(inst, LEVEL_CFG["energy"])
    assert q.n == len(inst.customers) - 1
    one, two = split_from_bits(inst, q, [0] * q.n)
    assert one == (inst.customers[0],) and len(two) == q.n


def test_best_split_equals_classical_optimum():
    """Tüm atamalar aşama 2'de değerlendirilince en iyisi klasik optimuma eşit olmalı."""
    for key in ("5d", "6d"):
        inst = named_instance(key)
        for lvl in ("distance", "energy"):
            cfg = LEVEL_CFG[lvl]
            q = build_assignment(inst, cfg)
            best = min(v["cost"] for v in all_splits(inst, q, cfg).values())
            assert abs(best - brute_force(inst, cfg)["cost"]) < 1e-6, (key, lvl)


def test_balance_penalty_prefers_balanced_loads():
    inst = named_instance("6d")
    cfg = LEVEL_CFG["distance"]
    q = build_assignment(inst, cfg, lam=1000.0)
    E = [q.energy([(k >> i) & 1 for i in range(q.n)]) for k in range(1 << q.n)]
    k = int(np.argmin(E))
    one, two = split_from_bits(inst, q, [(k >> i) & 1 for i in range(q.n)])
    l1, l2 = inst.demand[list(one)].sum(), inst.demand[list(two)].sum()
    assert abs(l1 - l2) <= max(inst.demand[1:]) + 1e-9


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
