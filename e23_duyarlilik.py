"""Deney 23: seyir hızı v ve batarya kapasitesi Emax'a duyarlılık (yalnızca klasik).

Soru: Güç modelinde (1) E_ij = P(l_ij)·d_ij / v olduğundan düşük hız ve küçük batarya
enerji kısıtını sıkılaştırır. v ve Emax değişince tam kısıt seviyesindeki adlandırılmış
4, 5 ve 6 düğümlü örneklerde
  (a) kapasite ve enerji açısından uygun rota sayısı (= seyrek rota seçimi kodlamasının
      qubit sayısı; yoğun biçim bir slack qubiti ekler),
  (b) örneğin çözülebilir olup olmadığı (K = 2 İHA ile),
  (c) optimum maliyet ve optimum plan
nasıl değişiyor?

Yöntem (QPU'ya gönderim yok):
  * Örnekler: experiments.common.named_instance("4d" | "5d" | "6d"), LEVEL_CFG["energy"]
    (tehdit cezası w = 10 + yüke bağlı enerji sınırı).
  * Izgara: v ∈ {40, 60, 80, 100, 113} km/h × Emax ∈ {300, 450, 600, 750, 900} Wh;
    taban nokta v = 113, Emax = 600 (MDRP-P). Diğer parametreler (κ1, κ2, m, Q, w)
    taranmaz, taban değerlerinde tutulur.
  * Her ızgara noktasında DroneParams yalnız v ve emax alanları değiştirilerek kopyalanır;
    enumerate_routes ile uygun rotalar, brute_force ile K = 2 kısıtlı optimum bulunur.
  * Maliyet (2) enerjiyi içermediğinden v ve Emax maliyeti yalnızca uygun rota kümesi
    üzerinden etkiler. Kısıt E_r ≤ Emax ve E_r ∝ 1/v olduğundan uygunluk yalnız v·Emax
    çarpımına bağlıdır; bu, CSV'de `v_x_emax` sütunuyla izlenebilir.
  * Taban noktada uygun rota sayıları makaledeki Tablo I seyrek qubit sayılarıyla
    (7 / 13 / 20) karşılaştırılır; tutmazsa betik hata verir.

Çıktı: results/e23_duyarlilik.csv (örnek × v × Emax satırları) ve konsol özeti.

Çalıştırma:  python e23_duyarlilik.py [--vs 40 60 80 100 113] [--emaxs 300 450 600 750 900]
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from experiments.common import LEVEL_CFG, named_instance
from src.classical import brute_force, enumerate_routes, evaluate_route

RESULTS = Path(__file__).resolve().parent / "results"

KEYS = ("4d", "5d", "6d")
V0, EMAX0 = 113.0, 600.0                     # taban nokta (MDRP-P)
TABLO_I_SEYREK = {"4d": 7, "5d": 13, "6d": 20}


# --------------------------------------------------------------------------
def solve(inst, cfg):
    """Uygun rota sayısı, K = 2 optimumu ve optimum planın özeti."""
    routes = enumerate_routes(inst, cfg)
    bf = brute_force(inst, cfg)
    out = {"uygun_rota": len(routes), "cozulebilir": int(bf["status"] == "optimal"),
           "maliyet": None, "plan": "", "bolumleme": None, "enerji_maks_Wh": None}
    if bf["status"] == "optimal":
        orders = sorted(bf["orders"], key=lambda o: min(o))
        out["maliyet"] = bf["cost"]
        out["plan"] = " | ".join("-".join(inst.label(c) for c in o) for o in orders)
        out["bolumleme"] = frozenset(frozenset(o) for o in orders)
        out["enerji_maks_Wh"] = 1000.0 * max(evaluate_route(inst, o, cfg).energy for o in orders)
    return out


def run(vs, emaxs, level="energy"):
    cfg = LEVEL_CFG[level]
    rows = []
    for key in KEYS:
        base_inst = named_instance(key)
        n_cap = sum(1 for _ in _capacity_subsets(base_inst))
        base = solve(replace(base_inst, params=replace(base_inst.params, v=V0, emax=EMAX0)), cfg)
        for v in vs:
            for emax in emaxs:
                inst = replace(base_inst, params=replace(base_inst.params, v=v, emax=emax))
                r = solve(inst, cfg)
                ok = r["cozulebilir"] and base["cozulebilir"]
                rows.append({
                    "ornek": key, "dugum": inst.n, "v_kmh": v, "emax_Wh": emax,
                    "v_x_emax": round(v * emax, 1),
                    "taban": int(v == V0 and emax == EMAX0),
                    "kapasite_uygun_altkume": n_cap,
                    "uygun_rota": r["uygun_rota"],
                    "qubit_seyrek": r["uygun_rota"], "qubit_yogun": r["uygun_rota"] + 1,
                    "cozulebilir": r["cozulebilir"],
                    "opt_maliyet": round(r["maliyet"], 4) if r["cozulebilir"] else "",
                    "taban_maliyet": round(base["maliyet"], 4) if base["cozulebilir"] else "",
                    "maliyet_farki_yuzde": (round(100.0 * (r["maliyet"] / base["maliyet"] - 1.0), 2)
                                            if ok else ""),
                    "bolumleme_tabanla_ayni": int(r["bolumleme"] == base["bolumleme"]) if ok else "",
                    "opt_plan": r["plan"],
                    "opt_en_buyuk_rota_enerjisi_Wh": (round(r["enerji_maks_Wh"], 1)
                                                      if r["cozulebilir"] else ""),
                })
    return rows


def _capacity_subsets(inst):
    """Yalnız kapasiteyi sağlayan müşteri alt kümeleri (enerji kısıtı olmadan üst sınır)."""
    import itertools
    for k in range(1, inst.n):
        for s in itertools.combinations(inst.customers, k):
            if inst.demand[list(s)].sum() <= inst.params.Q + 1e-9:
                yield s


def check_baseline(rows):
    """Taban noktada uygun rota sayısı Tablo I'deki seyrek qubit sayısıyla aynı olmalı."""
    for key, expect in TABLO_I_SEYREK.items():
        got = [r["uygun_rota"] for r in rows if r["ornek"] == key and r["taban"]]
        if not got:
            print(f"UYARI: {key} için taban nokta (v = {V0:g}, Emax = {EMAX0:g}) ızgarada yok.")
            continue
        durum = "TUTUYOR" if got[0] == expect else "TUTMUYOR"
        print(f"taban {key}: uygun rota = {got[0]}, Tablo I seyrek qubit = {expect} → {durum}")
        if got[0] != expect:
            raise SystemExit(f"Taban nokta doğrulaması başarısız: {key}")


def summary(rows, vs, emaxs):
    for key in KEYS:
        rs = {(r["v_kmh"], r["emax_Wh"]): r for r in rows if r["ornek"] == key}
        any_row = next(iter(rs.values()))
        print(f"\n{key} ({any_row['dugum']} düğüm; yalnız kapasiteyle {any_row['kapasite_uygun_altkume']} alt küme; "
              f"taban maliyet {any_row['taban_maliyet']})")
        print("  hücre: uygun rota sayısı / maliyet farkı (%) ; '—' = çözümsüz ; '*' = bölümleme değişti")
        print(f"  {'v / Emax':>9} " + "".join(f"{e:>16g}" for e in emaxs))
        for v in vs:
            cells = []
            for e in emaxs:
                r = rs[(v, e)]
                if not r["cozulebilir"]:
                    cells.append(f"{r['uygun_rota']:>3} / —")
                else:
                    star = "" if r["bolumleme_tabanla_ayni"] else "*"
                    cells.append(f"{r['uygun_rota']:>3} / {r['maliyet_farki_yuzde']:+.1f}{star}")
            print(f"  {v:>9g} " + "".join(f"{c:>16}" for c in cells))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vs", nargs="+", type=float, default=[40, 60, 80, 100, 113])
    ap.add_argument("--emaxs", nargs="+", type=float, default=[300, 450, 600, 750, 900])
    args = ap.parse_args()
    rows = run(args.vs, args.emaxs)
    out = RESULTS / "e23_duyarlilik.csv"
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    check_baseline(rows)
    summary(rows, args.vs, args.emaxs)
    print(out)


if __name__ == "__main__":
    main()
