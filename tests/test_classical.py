"""Klasik çözücülerin doğrulama testleri.

Çalıştırma (proje kökünden):
    python -m pytest -q            # pytest kuruluysa
    python -m tests.test_classical # pytest olmadan
"""
from src.classical import LEVELS, Config, brute_force, check_solution, solve_milp
from src.instances import (ThreatZone, load_darlan_zone, load_mdrp, load_params,
                           random_subinstances, scale_zone_to_instance, segment_inside_length,
                           subinstance, with_threats)


def _six_node(unit="Wh"):
    full = load_mdrp("MDRP-P-n21-k2", params=load_params(emax_unit=unit))
    return subinstance(full, [4, 8, 17, 18, 20])


def test_known_values_from_proposal():
    """Formdaki ön bulgu: 148,8 (yalnız kapasite) → 156,3 (enerji, 600 Wh)."""
    inst = _six_node()
    assert abs(brute_force(inst, Config("distance"))["cost"] - 148.8196) < 1e-3
    assert abs(brute_force(inst, Config("energy", threat_weight=0))["cost"] - 156.2763) < 1e-3


def test_emax_unit_changes_feasibility():
    assert brute_force(_six_node("kJ"), Config("energy", threat_weight=0))["status"] == "infeasible"
    assert abs(brute_force(_six_node("kWh"), Config("energy", threat_weight=0))["cost"] - 148.8196) < 1e-3


def test_segment_inside_length():
    z = ThreatZone(0, 0, 1)
    assert abs(segment_inside_length((-2, 0), (2, 0), z) - 2) < 1e-12
    assert segment_inside_length((-2, 2), (2, 2), z) == 0
    assert abs(segment_inside_length((0, 0), (2, 0), z) - 1) < 1e-12


def test_bruteforce_equals_milp_on_random_subinstances():
    """İki bağımsız yöntem her seviyede aynı optimumu vermeli."""
    full = load_mdrp("MDRP-P-n21-k2")
    zone, bbox = load_darlan_zone()
    checked = 0
    for n_c in (3, 4, 5):
        for inst in random_subinstances(full, n_c, count=4, seed=7):
            inst = with_threats(inst, [scale_zone_to_instance(zone, bbox, inst)])
            for level in LEVELS:
                for forbid in (False, True):
                    cfg = Config(level, forbid_threat=forbid)
                    bf, mp = brute_force(inst, cfg), solve_milp(inst, cfg)
                    assert bf["status"] == mp["status"], (inst.name, cfg, bf, mp)
                    if bf["status"] == "optimal":
                        assert abs(bf["cost"] - mp["cost"]) < 1e-5, (inst.name, cfg)
                        assert check_solution(inst, mp["orders"], cfg)["feasible"]
                    checked += 1
    assert checked == 3 * 4 * 6


def test_checker_rejects_bad_solutions():
    inst = _six_node()
    cfg = Config("energy", threat_weight=0)
    assert not check_solution(inst, [(1, 2, 3)], cfg)["feasible"]           # eksik müşteri
    assert not check_solution(inst, [(1, 2, 4, 3), (5,)], cfg)["feasible"]  # enerji aşımı
    assert not check_solution(inst, [(1,), (2,), (3, 4, 5)], cfg)["feasible"]  # 3 İHA


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"OK    {name}")
            except AssertionError as e:
                fails += 1; print(f"HATA  {name}: {e}")
    sys.exit(1 if fails else 0)
