"""Deney 10: En iyi tarifin genellenmesi — farklı örneklerde gerçek QPU.

Tarif: rota seçimi QUBO'su, seyrek (sayı kısıtı yok) + budanmış (M rota), tam kısıt
seviyesi (mesafe + tehdit + yük-bağımlı enerji), p = 1, CVaR (α = 0,1).

Örnekler: dört MDRP-P dosyasından (n19/n20/n21/n22-k2) sabit tohumla rastgele seçilen
5'er adet 5 ve 6 düğümlü alt örnek (uygun çözümü olmayanlar atlanır). Her örnekte
tehdit bölgesi Darlan şablonundan örneğin alanına ölçeklenir.

Her örnek için ayrı ayrı: budama optimumu korudu mu, ideal P(opt), QPU P(opt),
4000 atışta optimum bulundu mu. Sonra örnekler arası ortalama ± sapma.

Çalıştırma:
    python -m experiments.e10_generalize                  # PLAN (gönderilmez)
    python -m experiments.e10_generalize --submit         # plan → "evet" → gönder
    python -m experiments.e10_generalize --summarize
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.classical import brute_force
from src.instances import load_mdrp, subinstance
from src.postprocess import counts_to_probs
from src.qaoa import metrics, optimize, prepare, probabilities
from src.qubo import build_route_selection, decode_route_selection, solve_qubo_exact, to_ising
from src.stats import mean_std

from .common import LEVEL_CFG, with_zone
from .e06_sparse_mitigation import make_sampler, transpile_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "e10_qpu.csv"
PARAMS_PATH = RESULTS / "e10_params.json"
FILES = ["MDRP-P-n19-k2", "MDRP-P-n20-k2", "MDRP-P-n21-k2", "MDRP-P-n22-k2"]
DEFAULT_SPECS = ["5:10", "6:10", "6:16"]   # düğüm:M  (M = tutulan rota; 20 örnekte optimum
#   koruma oranı: 5 düğüm M=10 → 20/20; 6 düğüm M=10 → 12/20, M=16 → 19/20)
SEC_PER_PUB = 1.5


def draw_instances(n_nodes: int, count: int, seed: int, level: str):
    """Dosyalar arasında dönüşümlü, sabit tohumlu; uygun çözümü olmayanlar atlanır."""
    rng = random.Random(seed * 100 + n_nodes)
    fulls = {f: load_mdrp(f) for f in FILES}
    out, seen, k = [], set(), 0
    while len(out) < count and k < 500:
        f = FILES[k % len(FILES)]; k += 1
        full = fulls[f]
        pick = tuple(sorted(rng.sample(full.node_ids[1:], n_nodes - 1)))
        if (f, pick) in seen:
            continue
        seen.add((f, pick))
        inst = with_zone(subinstance(full, list(pick), f"{f.replace('MDRP-P-', '')}:{'-'.join(map(str, pick))}"))
        if brute_force(inst, LEVEL_CFG[level])["status"] == "optimal":
            out.append(inst)
    return out


def load_configs(specs, count, seed, level="energy", alpha=0.1, p=1):
    cache = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    cfg_l = LEVEL_CFG[level]
    cfgs, changed = [], False
    for n_nodes, M in specs:
        for inst in draw_instances(n_nodes, count, seed, level):
            q = build_route_selection(inst, cfg_l, count_constraint=False, max_routes=M)
            prob = prepare(q, inst)
            bf = brute_force(inst, cfg_l)["cost"]
            d = decode_route_selection(inst, q, solve_qubo_exact(q)["x"], cfg_l)
            kept = d["feasible"] and abs(d["cost"] - bf) < 1e-6
            ck = f"{inst.name}|M{M}|{level}|cvar{alpha}|p{p}"
            if ck not in cache:
                print(f"  parametre: {inst.name} ({q.n} qubit)...", flush=True)
                r = optimize(prob, p_max=p, objective="cvar", alpha=alpha)[-1]
                cache[ck] = {"gammas": r["gammas"], "betas": r["betas"]}
                changed = True
            g, b = cache[ck]["gammas"], cache[ck]["betas"]
            ideal = metrics(prob, probabilities(prob, np.r_[g, b]))
            cfgs.append({"ornek": inst.name, "dugum": n_nodes, "p": p, "kodlama": f"budanmis_M{M}",
                         "M": M, "prob": prob, "isg": to_ising(q), "gammas": g, "betas": b,
                         "ideal": ideal, "qubit": q.n, "etkilesim": q.n_couplings,
                         "rota_tum": q.meta["n_routes_all"], "optimum_korundu": kept})
    if changed:
        RESULTS.mkdir(exist_ok=True)
        PARAMS_PATH.write_text(json.dumps(cache, indent=1), encoding="utf8")
    return cfgs


def print_plan(items, shots, reps):
    print(f"\n{'örnek':<26}{'düğüm':>6}{'rota':>9}{'qubit':>6}{'etk':>5}{'2q kapı':>14}"
          f"{'opt korundu':>13}{'ideal P(opt)':>14}")
    seen = {}
    for it in items:
        seen.setdefault((it["ornek"], it["M"]), []).append(it)
    for (o, _), its in seen.items():
        c = its[0]
        twoq = ",".join(str(i["stats"]["iki_qubit_kapi"]) for i in its)
        print(f"{o:<26}{c['dugum']:>6}{c['rota_tum']:>4}→{c['M']:<4}{c['qubit']:>6}{c['etkilesim']:>5}"
              f"{twoq:>14}{('evet' if c['optimum_korundu'] else 'HAYIR'):>13}{c['ideal']['P_opt']:>14.4f}")
    return SEC_PER_PUB * len(items) * shots / 4000


def submit(items, backend, shots):
    from src import ibm
    sampler, _ = make_sampler(backend, "yok")
    job = sampler.run([it["isa"] for it in items], shots=shots)
    print(f"İş gönderildi: {job.job_id()} ({len(items)} devre). Sonuç bekleniyor...", flush=True)
    res = job.result()
    used = ibm.job_usage_seconds(job)
    print(f"   tamam, QPU süresi {used} s")
    stamp = datetime.now().isoformat(timespec="seconds")
    phys = sorted({q for it in items for q in (it["stats"]["fiziksel_qubitler"] or [])})
    log = {"tarih": stamp, "deney": "e10", "shots": shots,
           "isler": [{"job_id": job.job_id(), "backend": backend.name, "qpu_sure_s": used,
                      "devre_sayisi": len(items),
                      "kalibrasyon": ibm.calibration_snapshot(backend, phys)}], "counts": {}}
    rows = []
    for it, pub in zip(items, res):
        counts = pub.data.meas.get_counts()
        P = counts_to_probs(counts, it["prob"].n)
        prob = it["prob"]
        n = sum(counts.values())
        p_opt = float(P[prob.optimal].sum()) if it["optimum_korundu"] else 0.0
        rows.append({"tarih": stamp, "backend": backend.name, "ornek": it["ornek"],
                     "dugum": it["dugum"], "M": it["M"], "p": it["p"], "tekrar": it["tekrar"],
                     "qubit": it["qubit"], "iki_qubit_kapi": it["stats"]["iki_qubit_kapi"],
                     "optimum_korundu": it["optimum_korundu"], "shots": n,
                     "P_opt": p_opt, "opt_bulundu": p_opt * n >= 0.5,
                     "P_gecerli": float(P[prob.feasible].sum()),
                     "P_opt_ideal": it["ideal"]["P_opt"] if it["optimum_korundu"] else 0.0,
                     "P_opt_rastgele": it["ideal"]["P_opt_rastgele"], "job_id": job.job_id()})
        log["counts"][f"{it['ornek']}|r{it['tekrar']}"] = counts
    return rows, log


def append_csv(rows):
    RESULTS.mkdir(exist_ok=True)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def summarize():
    if not CSV_PATH.exists():
        print("Henüz kayıtlı sonuç yok."); return
    per_inst = defaultdict(list)
    with open(CSV_PATH, encoding="utf8") as f:
        for r in csv.DictReader(f):
            per_inst[(int(r["dugum"]), int(r["M"]), r["ornek"])].append(r)
    print(f"\n{'düğüm':>5}{'M':>4}  {'örnek':<26}{'2q':>5}{'QPU P(opt)':>12}{'ideal':>9}{'QPU/ideal':>11}"
          f"{'×rastgele':>11}{'opt bulundu':>13}")
    by_size = defaultdict(list)
    for (n, Mv, o), rs in sorted(per_inst.items()):
        m, _ = mean_std([float(r["P_opt"]) for r in rs])
        ideal = float(rs[0]["P_opt_ideal"]); rnd = float(rs[0]["P_opt_rastgele"])
        found = sum(r["opt_bulundu"] == "True" for r in rs)
        twoq = round(sum(int(r["iki_qubit_kapi"]) for r in rs) / len(rs))
        ratio = m / ideal if ideal else float("nan")
        print(f"{n:>5}{Mv:>4}  {o:<26}{twoq:>5}{m:>12.4f}{ideal:>9.4f}{ratio:>11.2f}{m / rnd:>11.1f}"
              f"{found:>8}/{len(rs)}")
        by_size[(n, Mv)].append({"P": m, "ideal": ideal, "oran": ratio, "kazanc": m / rnd,
                           "bulundu": found / len(rs), "korundu": rs[0]["optimum_korundu"] == "True"})
    print(f"\n{'düğüm':>5}{'M':>4}{'örnek':>7}{'QPU P(opt) ort ± ss':>24}{'QPU/ideal':>12}{'×rastgele':>12}"
          f"{'opt bulunan koşu':>18}{'budama optimumu korudu':>24}")
    out = []
    for (n, Mv), xs in sorted(by_size.items()):
        m, s = mean_std([x["P"] for x in xs])
        r, _ = mean_std([x["oran"] for x in xs])
        g, _ = mean_std([x["kazanc"] for x in xs])
        fb = sum(x["bulundu"] for x in xs) / len(xs)
        kp = sum(x["korundu"] for x in xs)
        print(f"{n:>5}{Mv:>4}{len(xs):>7}{m:>14.4f} ± {s:.4f}{r:>12.2f}{g:>12.1f}{100 * fb:>16.0f}%"
              f"{kp:>18}/{len(xs)}")
        out.append({"dugum": n, "M": Mv, "ornek_sayisi": len(xs), "P_opt_ort": m, "P_opt_ss": s,
                    "QPU_ideal_ort": r, "rastgeleye_kazanc_ort": g, "opt_bulunan_kosu_orani": fb,
                    "budama_optimumu_korudu": f"{kp}/{len(xs)}"})
    with open(RESULTS / "e10_ozet.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("\nÖzet: results/e10_ozet.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", default=DEFAULT_SPECS, help="düğüm:M, ör. 5:10 6:16")
    ap.add_argument("--count", type=int, default=5, help="her boyutta örnek sayısı")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return

    print("Örnekler seçiliyor ve parametreler aranıyor (simülatör)...")
    specs = [(int(a), int(b)) for a, b in (x.split(":") for x in args.specs)]
    cfgs = load_configs(specs, args.count, args.seed)
    from src import ibm
    backend = ibm.get_backend(args.backend)
    items = transpile_all(cfgs, backend, ["yok"], args.reps)
    est = print_plan(items, args.shots, args.reps)
    sys.path.insert(0, str(ROOT / "tools"))
    from kota import LIMIT_S, used_seconds
    used, _ = used_seconds()
    print(f"\n{len(items)} devre, 1 iş. Tahmini QPU süresi ≈ {est:.0f} s. "
          f"Kayıtlı kullanım: {used:.0f} s / {LIMIT_S:.0f} s.")
    if not args.submit:
        print("PLAN modu: gönderilmedi. Göndermek için --submit."); return
    if not args.yes and input("Gerçek QPU'ya gönderilsin mi? (evet/hayır): ").strip().lower() \
            not in ("evet", "e", "yes", "y"):
        print("İptal edildi."); return
    rows, log = submit(items, backend, args.shots)
    append_csv(rows)
    print(f"Kaydedildi: {CSV_PATH} ve {ibm.save_log(log, 'e10')}")
    summarize()


if __name__ == "__main__":
    main()
