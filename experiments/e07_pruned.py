"""Deney 7: Budanmış (en ucuz M rota) seyrek QUBO ile 5 ve 6 düğüm gerçek QPU'da.

Izgara (varsayılan): (5d, M=8) ve (6d, M=10) × p {1, 2} × 3 tekrar = 12 devre, 1 iş.
Her yapılandırmada:
  * budanmış QUBO'nun optimumu, budanmamış klasik optimumla karşılaştırılır
    ("optimum korundu mu?"); korunmadıysa P(opt) gerçek optimuma göre 0 sayılır.
  * Ham QPU sonucu, ölçüm sonrası yerel arama sonucu ve "rastgele + yerel arama"
    taban çizgisi AYRI raporlanır (kazancın kaynağı karışmasın diye).

Çalıştırma:
    python -m experiments.e07_pruned                # PLAN (gönderilmez)
    python -m experiments.e07_pruned --submit       # plan → "evet" → gönder
    python -m experiments.e07_pruned --summarize
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.classical import brute_force, check_solution
from src.postprocess import counts_to_probs, descent_map, random_baseline, with_local_search
from src.qaoa import metrics, optimize, prepare, probabilities
from src.qubo import build_route_selection, solve_qubo_exact, decode_route_selection, to_ising
from src.stats import mean_std, wilson

from .common import LEVEL_CFG, named_instance
from .e06_sparse_mitigation import make_sampler, transpile_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "e07_qpu.csv"
PARAMS_PATH = RESULTS / "e07_params.json"
SEC_PER_PUB = 1.5


def load_configs(specs, ps, level="energy", alpha=0.1):
    cache = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    cfg_l = LEVEL_CFG[level]
    cfgs, changed = [], False
    for key, M in specs:
        inst = named_instance(key)
        q = build_route_selection(inst, cfg_l, count_constraint=False, max_routes=M)
        prob = prepare(q, inst)
        true_opt = brute_force(inst, cfg_l)["cost"]
        pr_opt = decode_route_selection(inst, q, solve_qubo_exact(q)["x"], cfg_l)
        kept = pr_opt["feasible"] and abs(pr_opt["cost"] - true_opt) < 1e-6
        dmap = descent_map(prob)
        base = random_baseline(prob, dmap)
        for p in ps:
            ck = f"{key}|M{M}|{level}|cvar{alpha}|p{p}"
            if ck not in cache:
                print(f"  parametre aranıyor: {ck} ({q.n} qubit)...", flush=True)
                r = optimize(prob, p_max=p, objective="cvar", alpha=alpha)[-1]
                cache[ck] = {"gammas": r["gammas"], "betas": r["betas"]}
                changed = True
            g, b = cache[ck]["gammas"], cache[ck]["betas"]
            P = probabilities(prob, np.r_[g, b])
            ideal = metrics(prob, P)
            ideal.update(with_local_search(prob, P, dmap))
            cfgs.append({"ornek": key, "p": p, "kodlama": f"budanmis_M{M}", "M": M,
                         "prob": prob, "isg": to_ising(q), "gammas": g, "betas": b,
                         "ideal": ideal, "qubit": q.n, "etkilesim": q.n_couplings,
                         "rota_tum": q.meta["n_routes_all"], "optimum_korundu": kept,
                         "dmap": dmap, "taban": base})
    if changed:
        RESULTS.mkdir(exist_ok=True)
        PARAMS_PATH.write_text(json.dumps(cache, indent=1), encoding="utf8")
    return cfgs


def print_plan(items, shots):
    print(f"\n{'örnek':<6}{'p':>3}  {'rota':>8}{'qubit':>6}{'etk.':>6}{'2q kapı (tekrarlar)':>22}"
          f"{'opt korundu':>13}{'ideal P(opt)':>14}{'ideal+LS':>10}{'rastgele+LS':>13}")
    seen = {}
    for it in items:
        seen.setdefault((it["ornek"], it["p"]), []).append(it)
    for (o, p), its in seen.items():
        c = its[0]
        twoq = ", ".join(str(i["stats"]["iki_qubit_kapi"]) for i in its)
        print(f"{o:<6}{p:>3}  {c['rota_tum']:>3}→{c['M']:<4}{c['qubit']:>6}{c['etkilesim']:>6}"
              f"{twoq:>22}{('evet' if c['optimum_korundu'] else 'HAYIR'):>13}"
              f"{c['ideal']['P_opt']:>14.4f}{c['ideal']['P_opt_LS']:>10.3f}"
              f"{c['taban']['P_opt_rastgele_LS']:>13.3f}")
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
    log = {"tarih": stamp, "deney": "e07", "shots": shots,
           "isler": [{"job_id": job.job_id(), "backend": backend.name, "qpu_sure_s": used,
                      "devre_sayisi": len(items),
                      "kalibrasyon": ibm.calibration_snapshot(backend, phys)}], "counts": {}}
    rows = []
    for it, pub in zip(items, res):
        counts = pub.data.meas.get_counts()
        P = counts_to_probs(counts, it["prob"].n)
        prob = it["prob"]
        raw_opt = float(P[prob.optimal].sum()) if it["optimum_korundu"] else 0.0
        ls = with_local_search(prob, P, it["dmap"])
        shots_n = sum(counts.values())
        rows.append({"tarih": stamp, "backend": backend.name, "ornek": it["ornek"], "p": it["p"],
                     "M": it["M"], "tekrar": it["tekrar"], "qubit": it["qubit"],
                     "etkilesim": it["etkilesim"], "iki_qubit_kapi": it["stats"]["iki_qubit_kapi"],
                     "optimum_korundu": it["optimum_korundu"], "shots": shots_n,
                     "k_opt": round(raw_opt * shots_n), "P_opt": raw_opt,
                     "P_gecerli": float(P[prob.feasible].sum()),
                     "P_opt_LS": ls["P_opt_LS"] if it["optimum_korundu"] else 0.0,
                     "P_gecerli_LS": ls["P_gecerli_LS"],
                     "P_opt_ideal": it["ideal"]["P_opt"], "P_opt_ideal_LS": it["ideal"]["P_opt_LS"],
                     "P_opt_rastgele": it["ideal"]["P_opt_rastgele"],
                     "P_opt_rastgele_LS": it["taban"]["P_opt_rastgele_LS"], "job_id": job.job_id()})
        log["counts"][f"{it['ornek']}|M{it['M']}|p{it['p']}|r{it['tekrar']}"] = counts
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
    groups = defaultdict(list)
    with open(CSV_PATH, encoding="utf8") as f:
        for r in csv.DictReader(f):
            groups[(r["ornek"], int(r["M"]), int(r["p"]))].append(r)
    print(f"\n{'örnek':<6}{'M':>3}{'p':>3}{'2q':>6}{'QPU P(opt)':>18}{'%95 GA':>18}{'ideal':>8}"
          f"{'×rastgele':>10}{'QPU+LS':>9}{'rastgele+LS':>13}")
    out = []
    for (o, M, p), rs in sorted(groups.items()):
        m, s = mean_std([float(r["P_opt"]) for r in rs])
        mls, _ = mean_std([float(r["P_opt_LS"]) for r in rs])
        kk = sum(int(r["k_opt"]) for r in rs); nn = sum(int(r["shots"]) for r in rs)
        lo, hi = wilson(kk, nn)
        ideal = float(rs[0]["P_opt_ideal"]); rnd = float(rs[0]["P_opt_rastgele"])
        rls = float(rs[0]["P_opt_rastgele_LS"])
        twoq = round(sum(int(r["iki_qubit_kapi"]) for r in rs) / len(rs))
        print(f"{o:<6}{M:>3}{p:>3}{twoq:>6}{m:>9.4f} ± {s:.4f}  [{lo:.4f}, {hi:.4f}]{ideal:>8.4f}"
              f"{m / rnd:>10.1f}{mls:>9.3f}{rls:>13.3f}")
        out.append({"ornek": o, "M": M, "p": p, "iki_qubit_kapi_ort": twoq, "P_opt_ort": m,
                    "P_opt_ss": s, "GA_alt": lo, "GA_ust": hi, "P_opt_ideal": ideal,
                    "rastgeleye_kazanc": m / rnd, "P_opt_LS_ort": mls, "rastgele_LS": rls})
    with open(RESULTS / "e07_ozet.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("\nÖzet: results/e07_ozet.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", default=["5d:8", "6d:10"], help="örnek:M (tutulan rota)")
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return

    specs = [(s.split(":")[0], int(s.split(":")[1])) for s in args.specs]
    print("Yapılandırmalar hazırlanıyor...")
    cfgs = load_configs(specs, args.p)
    from src import ibm
    backend = ibm.get_backend(args.backend)
    items = transpile_all(cfgs, backend, ["yok"], args.reps)
    est = print_plan(items, args.shots)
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
    print(f"Kaydedildi: {CSV_PATH} ve {ibm.save_log(log, 'e07')}")
    summarize()


if __name__ == "__main__":
    main()
