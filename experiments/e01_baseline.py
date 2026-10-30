"""Deney 1: 6 düğümlü MDRP-P alt örneğinin klasik referans çözümü.

Çalıştırma (proje kökünden):
    python -m experiments.e01_baseline
    python -m experiments.e01_baseline --emax-unit kWh      # birim duyarlılığı
    python -m experiments.e01_baseline --zone terrainStruct_s_80_40_nofly.mat

Çıktılar results/ klasörüne yazılır:
    e01_baseline.csv   senaryo tablosu
    e01_routes.png     her senaryonun rota çizimi
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from src.classical import Config, brute_force, check_solution, describe, solve_milp
from src.instances import (load_darlan_zone, load_mdrp, load_params,
                           scale_zone_to_instance, subinstance, with_threats)
from src.plotting import save_panels

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Formdaki ön çalışma: n21-k2, depo 0 + müşteriler 4, 8, 17, 18, 20
CUSTOMERS = [4, 8, 17, 18, 20]

SCENARIOS = [
    # ad, Config
    ("1) Yalnız mesafe", Config("distance")),
    ("2) Mesafe + tehdit (ceza)", Config("threat")),
    ("3) Mesafe + enerji (tehditsiz)", Config("energy", threat_weight=0.0)),
    ("4) Mesafe + tehdit + enerji (ceza)", Config("energy")),
    ("5) Mesafe + tehdit + enerji (yasak)", Config("energy", forbid_threat=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="MDRP-P-n21-k2")
    ap.add_argument("--emax-unit", default="Wh", choices=["Wh", "kWh", "kJ"])
    ap.add_argument("--zone", default="terrainStruct_c_70_40_nofly.mat",
                    help="Darlan senaryosu (yasak bölge şablonu); 'none' = tehdit yok")
    args = ap.parse_args()

    full = load_mdrp(args.instance, params=load_params(emax_unit=args.emax_unit))
    inst = subinstance(full, CUSTOMERS, f"{args.instance} / 6 düğüm")
    if args.zone != "none":
        zone, bbox = load_darlan_zone(args.zone)
        inst = with_threats(inst, [scale_zone_to_instance(zone, bbox, inst)])
    print(inst.summary())
    for z in inst.threats:
        print(f"Tehdit bölgesi ({args.zone} ölçeklendi): merkez ({z.cx:.1f}, {z.cy:.1f}), r={z.r:.1f}")
    print()

    RESULTS.mkdir(exist_ok=True)
    rows, panels = [], []
    for name, cfg in SCENARIOS:
        t0 = time.perf_counter(); bf = brute_force(inst, cfg); t_bf = time.perf_counter() - t0
        t0 = time.perf_counter(); mp = solve_milp(inst, cfg); t_mp = time.perf_counter() - t0
        print(f"=== {name}")
        if bf["status"] != "optimal":
            print("  Uygun çözüm yok (tam sayım ve MILP)." if mp["status"] != "optimal"
                  else "  UYARI: tam sayım çözüm bulamadı ama MILP buldu!")
            rows.append({"senaryo": name, "durum": "uygun çözüm yok"})
            panels.append((f"{name}\nuygun çözüm yok", []))
            continue
        agree = mp["cost"] is not None and abs(bf["cost"] - mp["cost"]) < 1e-6
        print(describe(inst, bf["orders"], cfg))
        print(f"  tam sayım {bf['cost']:.2f} ({t_bf*1e3:.0f} ms, {bf['n_routes']} uygun rota) | "
              f"MILP {mp['cost']:.2f} ({t_mp*1e3:.0f} ms, {mp['n_vars']} ikili değişken) | "
              f"{'UYUŞUYOR' if agree else 'UYUŞMUYOR!'}\n")
        chk = check_solution(inst, bf["orders"], cfg)
        rows.append({
            "senaryo": name, "durum": "optimal",
            "rotalar": " | ".join("D-" + "-".join(inst.label(c) for c in o) + "-D" for o in bf["orders"]),
            "maliyet": round(bf["cost"], 3), "uzunluk_km": round(chk["length"], 3),
            "enerji_kWh": " | ".join(f"{r.energy:.3f}" for r in chk["routes"]),
            "tehdit_km": round(sum(r.threat for r in chk["routes"]), 3),
            "uygun_rota_sayisi": bf["n_routes"], "milp_ikili_degisken": mp["n_vars"],
            "milp_uyusuyor": agree, "sure_tamsayim_ms": round(t_bf * 1e3, 1),
            "sure_milp_ms": round(t_mp * 1e3, 1),
        })
        panels.append((f"{name}\nuzunluk {chk['length']:.1f} km", bf["orders"]))

    out_csv = RESULTS / "e01_baseline.csv"
    with open(out_csv, "w", newline="", encoding="utf8") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    save_panels(inst, panels, RESULTS / "e01_routes.png")
    print(f"Kaydedildi: {out_csv} ve {RESULTS / 'e01_routes.png'}")


if __name__ == "__main__":
    main()
