"""Deney 11: İki aşamalı ayrıştırma — aşama 1 (atama) gerçek QPU'da.

Aşama 1: müşteri→İHA ataması, enerji-duyarlı tasarruf vekili + yük dengesi (λ),
         QAOA p=1, CVaR; müşteri başına 1 qubit (ilk müşteri sabit).
Aşama 2: her atama için iki rotanın en iyi sıralaması KLASİK ve kesin
         (yük-bağımlı enerji dahil).

"T aday" kuralı: aşama 1'den T farklı atama alınır, her biri aşama 2'de
değerlendirilir, en iyisi seçilir. Üç aday seçme yöntemi karşılaştırılır:
    QPU      : QPU ölçümlerinde en sık görülen T atama
    ideal    : ideal QAOA olasılığı en yüksek T atama
    vekil    : vekil enerjisi en düşük T atama (kuantumsuz, klasik sıralama)
    rastgele : T rastgele atama (başarı olasılığı kesin hesaplanır)

Çalıştırma:
    python -m experiments.e11_decompose                 # PLAN + simülasyon özeti (gönderilmez)
    python -m experiments.e11_decompose --submit        # plan → "evet" → gönder
    python -m experiments.e11_decompose --summarize
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np

from src.classical import solve_milp
from src.decompose import all_splits, build_assignment
from src.instances import load_mdrp, subinstance
from src.postprocess import counts_to_probs
from src.qaoa import optimize, prepare, probabilities
from src.qubo import to_ising

from .common import LEVEL_CFG, with_zone
from .e06_sparse_mitigation import make_sampler, transpile_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "e11_qpu.csv"
PARAMS_PATH = RESULTS / "e11_params.json"
FILES = ["MDRP-P-n19-k2", "MDRP-P-n20-k2", "MDRP-P-n21-k2", "MDRP-P-n22-k2"]
TS = (1, 3, 5, 10)
SEC_PER_PUB = 1.5


def draw(n_nodes, count, seed, level="energy"):
    """Uygun (MILP ile kesin çözülebilen) rastgele örnekler; sabit tohum."""
    rng = random.Random(seed * 100 + n_nodes)
    fulls = {f: load_mdrp(f) for f in FILES}
    out, tries = [], 0
    while len(out) < count and tries < 400:
        f = FILES[tries % len(FILES)]; tries += 1
        pick = sorted(rng.sample(fulls[f].node_ids[1:], n_nodes - 1))
        inst = with_zone(subinstance(fulls[f], pick, f"{f.replace('MDRP-P-', '')}:{'-'.join(map(str, pick))}"))
        r = solve_milp(inst, LEVEL_CFG[level], time_limit=60)
        if r["status"] == "optimal":
            out.append((inst, r["cost"]))
    return out


def rank_success(order, costs, opt, T):
    best = min((costs[k] for k in order[:T]), default=float("inf"))
    ok = abs(best - opt) < 1e-6
    gap = (best - opt) / opt if np.isfinite(best) else float("nan")
    return ok, gap


def random_success(n_states, m_opt, T):
    T = min(T, n_states)
    return 1.0 - comb(n_states - m_opt, T) / comb(n_states, T) if m_opt else 0.0


def load_configs(sizes, count, seed, lam, level="energy", alpha=0.1):
    cache = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    cfg_l = LEVEL_CFG[level]
    cfgs, changed = [], False
    for n_nodes in sizes:
        print(f"  {n_nodes} düğüm: örnekler seçiliyor (klasik kesin çözümle)...", flush=True)
        for inst, opt in draw(n_nodes, count, seed, level):
            q = build_assignment(inst, cfg_l, lam=lam, proxy="route")
            sp = all_splits(inst, q, cfg_l)
            N = 1 << q.n
            costs = np.array([sp[k]["cost"] for k in range(N)])
            prob = prepare(q, None)
            prob.feasible = np.isfinite(costs)
            prob.optimal = np.isclose(costs, opt, atol=1e-6)
            ck = f"{inst.name}|lam{lam}|{level}|cvar{alpha}|p1"
            if ck not in cache:
                r = optimize(prob, p_max=1, objective="cvar", alpha=alpha)[-1]
                cache[ck] = {"gammas": r["gammas"], "betas": r["betas"]}
                changed = True
            g, b = cache[ck]["gammas"], cache[ck]["betas"]
            P = probabilities(prob, np.r_[g, b])
            proxy_order = list(np.argsort(prob.energies, kind="stable"))
            ideal_order = list(np.argsort(-P, kind="stable"))
            m_opt = int(prob.optimal.sum())
            static = {}
            for T in TS:
                static[f"vekil_{T}"], static[f"vekil_acik_{T}"] = rank_success(proxy_order, costs, opt, T)
                static[f"ideal_{T}"], static[f"ideal_acik_{T}"] = rank_success(ideal_order, costs, opt, T)
                static[f"rastgele_{T}"] = random_success(N, m_opt, T)
            cfgs.append({"ornek": inst.name, "dugum": n_nodes, "p": 1, "kodlama": "atama",
                         "prob": prob, "isg": to_ising(q), "gammas": g, "betas": b,
                         "qubit": q.n, "etkilesim": q.n_couplings, "costs": costs, "opt": opt,
                         "static": static, "P_opt_ideal": float(P[prob.optimal].sum()),
                         "P_opt_rastgele": m_opt / N,
                         "ideal": {"P_opt": float(P[prob.optimal].sum())}})
    if changed:
        RESULTS.mkdir(exist_ok=True)
        PARAMS_PATH.write_text(json.dumps(cache, indent=1), encoding="utf8")
    return cfgs


def sim_summary(cfgs):
    by = defaultdict(list)
    for c in cfgs:
        by[c["dugum"]].append(c)
    print(f"\nSimülasyon — doğru cevabı bulma oranı (T aday değerlendirilerek):")
    print(f"{'düğüm':>5}{'qubit':>6}{'örnek':>6}  " +
          "".join(f"{'T=' + str(T):>22}" for T in TS))
    print(f"{'':>17}  " + "".join(f"{'vekil/ideal/rastgele':>22}" for _ in TS))
    for n, cs in sorted(by.items()):
        cells = []
        for T in TS:
            v = np.mean([c["static"][f"vekil_{T}"] for c in cs])
            i = np.mean([c["static"][f"ideal_{T}"] for c in cs])
            r = np.mean([c["static"][f"rastgele_{T}"] for c in cs])
            cells.append(f"{100 * v:5.0f}/{100 * i:3.0f}/{100 * r:3.0f}%")
        print(f"{n:>5}{cs[0]['qubit']:>6}{len(cs):>6}  " + "".join(f"{x:>22}" for x in cells))


def print_plan(items, shots):
    print(f"\n{'örnek':<30}{'düğüm':>6}{'qubit':>6}{'etk':>5}{'2q kapı':>12}{'ideal P(opt atama)':>20}"
          f"{'rastgele':>10}")
    seen = {}
    for it in items:
        seen.setdefault(it["ornek"], []).append(it)
    for o, its in seen.items():
        c = its[0]
        twoq = ",".join(str(i["stats"]["iki_qubit_kapi"]) for i in its)
        print(f"{o:<30}{c['dugum']:>6}{c['qubit']:>6}{c['etkilesim']:>5}{twoq:>12}"
              f"{c['P_opt_ideal']:>20.3f}{c['P_opt_rastgele']:>10.3f}")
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
    log = {"tarih": stamp, "deney": "e11", "shots": shots,
           "isler": [{"job_id": job.job_id(), "backend": backend.name, "qpu_sure_s": used,
                      "devre_sayisi": len(items),
                      "kalibrasyon": ibm.calibration_snapshot(backend, phys)}], "counts": {}}
    rows = []
    for it, pub in zip(items, res):
        counts = pub.data.meas.get_counts()
        P = counts_to_probs(counts, it["prob"].n)
        qpu_order = list(np.argsort(-P, kind="stable"))
        row = {"tarih": stamp, "backend": backend.name, "ornek": it["ornek"], "dugum": it["dugum"],
               "tekrar": it["tekrar"], "qubit": it["qubit"],
               "iki_qubit_kapi": it["stats"]["iki_qubit_kapi"],
               "P_opt_qpu": float(P[it["prob"].optimal].sum()), "P_opt_ideal": it["P_opt_ideal"],
               "P_opt_rastgele": it["P_opt_rastgele"], "job_id": job.job_id()}
        for T in TS:
            row[f"qpu_{T}"], row[f"qpu_acik_{T}"] = rank_success(qpu_order, it["costs"], it["opt"], T)
            for k in ("vekil", "ideal", "rastgele"):
                row[f"{k}_{T}"] = it["static"][f"{k}_{T}"]
        rows.append(row)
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
    by = defaultdict(list)
    with open(CSV_PATH, encoding="utf8") as f:
        for r in csv.DictReader(f):
            by[int(r["dugum"])].append(r)
    b = lambda v: 1.0 if v in ("True", "1", "1.0") else (0.0 if v in ("False", "0", "0.0") else float(v))
    print("\nDoğru cevabı bulma oranı (T aday) — QPU / vekil (klasik) / rastgele")
    print(f"{'düğüm':>5}{'koşu':>6}{'2q':>6}{'P(opt atama) QPU/ideal/rastgele':>36}  " +
          "".join(f"{'T=' + str(T):>18}" for T in TS))
    out = []
    for n, rs in sorted(by.items()):
        row = {"dugum": n, "kosu": len(rs)}
        pq = np.mean([float(r["P_opt_qpu"]) for r in rs])
        pi = np.mean([float(r["P_opt_ideal"]) for r in rs])
        pr = np.mean([float(r["P_opt_rastgele"]) for r in rs])
        twoq = round(np.mean([int(r["iki_qubit_kapi"]) for r in rs]))
        cells = []
        for T in TS:
            q = np.mean([b(r[f"qpu_{T}"]) for r in rs])
            v = np.mean([b(r[f"vekil_{T}"]) for r in rs])
            ra = np.mean([float(r[f"rastgele_{T}"]) for r in rs])
            cells.append(f"{100 * q:4.0f}/{100 * v:3.0f}/{100 * ra:3.0f}%")
            row.update({f"qpu_T{T}": q, f"vekil_T{T}": v, f"rastgele_T{T}": ra})
        row.update({"P_opt_qpu": pq, "P_opt_ideal": pi, "P_opt_rastgele": pr, "iki_qubit_kapi": twoq})
        print(f"{n:>5}{len(rs):>6}{twoq:>6}{pq:>14.3f} /{pi:6.3f} /{pr:6.3f}       " +
              "".join(f"{x:>18}" for x in cells))
        out.append(row)
    with open(RESULTS / "e11_ozet.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("\nÖzet: results/e11_ozet.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[6, 8, 10])
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--sim-only", action="store_true", help="IBM'e bağlanmadan yalnız simülasyon özeti")
    args = ap.parse_args()
    if args.summarize:
        summarize(); return

    print("Yapılandırmalar hazırlanıyor (birkaç dakika sürebilir)...")
    cfgs = load_configs(args.sizes, args.count, args.seed, args.lam)
    sim_summary(cfgs)
    if args.sim_only:
        return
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
    print(f"Kaydedildi: {CSV_PATH} ve {ibm.save_log(log, 'e11')}")
    summarize()


if __name__ == "__main__":
    main()
