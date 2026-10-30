"""Konum ve kenar tabanlı kodlamaların doğrulama testleri (4 düğüm, kesin çözüm)."""
from experiments.common import LEVEL_CFG, named_instance
from src.classical import brute_force
from src.qubo import solve_qubo_exact
from src.qubo_alt import (bounded_slack_coefs, build_edge, build_position, decode_edge,
                          decode_position)


def test_bounded_slack_covers_range():
    for M in (1, 2, 5, 7, 8, 300):
        c = bounded_slack_coefs(M)
        sums = {sum(c[i] for i in range(len(c)) if (k >> i) & 1) for k in range(1 << len(c))}
        assert sums == set(range(M + 1)), M


def test_position_and_edge_ground_state_4d():
    inst = named_instance("4d")
    for lvl in ("distance", "threat"):
        cfg = LEVEL_CFG[lvl]
        bf = brute_force(inst, cfg)["cost"]
        for build, dec in ((build_position, decode_position), (build_edge, decode_edge)):
            q = build(inst, cfg)
            d = dec(inst, q, solve_qubo_exact(q)["x"], cfg)
            assert d["feasible"] and abs(d["cost"] - bf) < 1e-6, (lvl, q.meta["encoding"])


def test_energy_not_representable():
    """Yük-bağımlı enerji bu kodlamalarda QUBO'ya girmiyor: taban durum enerjiyi çiğner."""
    inst = named_instance("4d")
    cfg = LEVEL_CFG["energy"]
    q = build_position(inst, cfg)
    d = decode_position(inst, q, solve_qubo_exact(q)["x"], cfg)
    assert not d["feasible"] and any("enerji" in p for p in d["problems"])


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
