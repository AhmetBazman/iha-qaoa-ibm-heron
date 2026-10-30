"""Deney 5: Tekrarlı gerçek QPU ölçümleri (tezin donanım bölümünün ana tablosu).

Izgara (varsayılan):  örnek {4d, 5d} × p {1, 2} × kapı {standart, fractional} × 3 tekrar
                      = 24 devre, 2 iş (her kapı türü için bir iş, devreler tek işte toplanır)

Çalıştırma:
    python -m experiments.e05_qpu_batch                  # PLAN: transpile + tablo, GÖNDERMEZ
    python -m experiments.e05_qpu_batch --submit         # plan → onay ("evet") → gönder
    python -m experiments.e05_qpu_batch --summarize      # yalnız kayıtlı sonuçların özeti
    python -m experiments.e05_qpu_batch --inst 4d --p 2 --gates standard --reps 5 --submit

Tekrarlar farklı transpile tohumlarıyla derlenir; böylece hem atış gürültüsü hem de
fiziksel qubit yerleşiminin (layout) etkisi tekrarlar arası sapmaya yansır.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from src.qaoa import metrics, prepare, probabilities
from src.qubo import build_route_selection, to_ising
from src.stats import mean_std, wilson

from .common import LEVEL_CFG, named_instance

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "e05_qpu_batch.csv"
SEC_PER_PUB = 1.5           # ölçülen: 24 devre ≈ 32 s → ~1,3 s/devre (+ pay)

FIELDS = ["tarih", "backend", "ornek", "p", "kapi", "tekrar", "qubit", "iki_qubit_kapi",
          "iki_qubit_derinlik", "derinlik", "fiziksel_qubitler", "shots", "k_opt", "P_opt",
          "P_gecerli", "ornekte_opt_bulundu", "P_opt_ideal", "P_gecerli_ideal",
          "P_opt_rastgele", "job_id"]


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------
def load_configs(insts, ps, level, objective):
    params = json.loads((RESULTS / "e03_params.json").read_text())
    cfgs = []
    for key in insts:
        inst = named_instance(key)
        q = build_route_selection(inst, LEVEL_CFG[level])
        prob = prepare(q, inst)
        isg = to_ising(q)
        for p in ps:
            pk = f"n21k2-{key}|{level}|{objective}|p{p}"
            if pk not in params:
                raise SystemExit(f"{pk} yok: önce 'python -m experiments.e03_qaoa_ideal' çalıştırın.")
            g, b = params[pk]["gammas"], params[pk]["betas"]
            ideal = metrics(prob, probabilities(prob, np.r_[g, b]))
            cfgs.append({"ornek": key, "p": p, "prob": prob, "isg": isg, "gammas": g,
                         "betas": b, "ideal": ideal, "qubit": q.n})
    return cfgs


def transpile_all(cfgs, backends, reps):
    from src.qaoa_qiskit import circuit_for, circuit_stats, transpile_for
    items = []
    for gate, backend in backends.items():
        for c in cfgs:
            qc = circuit_for(c["prob"], c["isg"], c["gammas"], c["betas"])
            for r in range(reps):
                isa = transpile_for(backend, qc, seed=7 + r)
                items.append({**c, "kapi": gate, "tekrar": r + 1, "isa": isa,
                              "stats": circuit_stats(isa), "backend": backend.name})
    return items


def print_plan(items, shots):
    print(f"\n{'örnek':<6}{'p':>3}  {'kapı':<11}{'qubit':>6}{'2q kapı (tekrarlar)':>24}"
          f"{'derinlik':>10}{'ideal P(opt)':>14}")
    seen = defaultdict(list)
    for it in items:
        seen[(it["ornek"], it["p"], it["kapi"])].append(it)
    for (o, p, k), its in seen.items():
        twoq = ", ".join(str(i["stats"]["iki_qubit_kapi"]) for i in its)
        print(f"{o:<6}{p:>3}  {k:<11}{its[0]['qubit']:>6}{twoq:>24}"
              f"{its[0]['stats']['derinlik']:>10}{its[0]['ideal']['P_opt']:>14.4f}")
    est = SEC_PER_PUB * len(items) * shots / 4000
    return est


# --------------------------------------------------------------------------
# Gönderim
# --------------------------------------------------------------------------
def submit(items, backends, shots):
    from qiskit_ibm_runtime import SamplerV2
    from src import ibm
    from src.qaoa_qiskit import counts_metrics

    jobs = {}
    for gate, backend in backends.items():
        mine = [it for it in items if it["kapi"] == gate]
        job = SamplerV2(mode=backend).run([it["isa"] for it in mine], shots=shots)
        jobs[gate] = (job, mine, backend)
        print(f"İş gönderildi [{gate}]: {job.job_id()} ({backend.name}, {len(mine)} devre)")

    stamp = datetime.now().isoformat(timespec="seconds")
    rows, log = [], {"tarih": stamp, "shots": shots, "isler": []}
    for gate, (job, mine, backend) in jobs.items():
        print(f"Sonuç bekleniyor [{gate}]...", flush=True)
        res = job.result()
        used = ibm.job_usage_seconds(job)
        phys = sorted({q for it in mine for q in (it["stats"]["fiziksel_qubitler"] or [])})
        log["isler"].append({"kapi": gate, "job_id": job.job_id(), "backend": backend.name,
                             "qpu_sure_s": used, "devre_sayisi": len(mine),
                             "kalibrasyon": ibm.calibration_snapshot(backend, phys)})
        print(f"   tamam, QPU süresi {used} s")
        for it, pub in zip(mine, res):
            counts = pub.data.meas.get_counts()
            m = counts_metrics(it["prob"], counts)
            st = it["stats"]
            rows.append({"tarih": stamp, "backend": backend.name, "ornek": it["ornek"],
                         "p": it["p"], "kapi": gate, "tekrar": it["tekrar"], "qubit": it["qubit"],
                         "iki_qubit_kapi": st["iki_qubit_kapi"],
                         "iki_qubit_derinlik": st["iki_qubit_derinlik"], "derinlik": st["derinlik"],
                         "fiziksel_qubitler": " ".join(map(str, st["fiziksel_qubitler"] or [])),
                         "shots": m["shots"], "k_opt": round(m["P_opt"] * m["shots"]),
                         "P_opt": m["P_opt"], "P_gecerli": m["P_gecerli"],
                         "ornekte_opt_bulundu": m["ornekte_opt_bulundu"],
                         "P_opt_ideal": it["ideal"]["P_opt"],
                         "P_gecerli_ideal": it["ideal"]["P_gecerli"],
                         "P_opt_rastgele": it["ideal"]["P_opt_rastgele"], "job_id": job.job_id()})
            log.setdefault("counts", {})[f"{it['ornek']}|p{it['p']}|{gate}|r{it['tekrar']}"] = counts
    return rows, log


def append_csv(rows):
    RESULTS.mkdir(exist_ok=True)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# Özet
# --------------------------------------------------------------------------
def summarize(path=CSV_PATH, out_path=RESULTS / "e05_ozet.csv"):
    if not Path(path).exists():
        print("Henüz kayıtlı sonuç yok."); return []
    groups = defaultdict(list)
    with open(path, encoding="utf8") as f:
        for r in csv.DictReader(f):
            groups[(r["ornek"], int(r["p"]), r["kapi"])].append(r)
    print(f"\n{'örnek':<6}{'p':>3} {'kapı':<11}{'n':>3}{'2q':>6}  "
          f"{'P(opt) ort ± ss':>18}  {'%95 GA (birleşik)':>20}{'ideal':>8}{'QPU/ideal':>10}"
          f"{'×rastgele':>10}{'P(geçerli)':>12}")
    out = []
    for (o, p, k), rs in sorted(groups.items()):
        po = [float(r["P_opt"]) for r in rs]
        pf = [float(r["P_gecerli"]) for r in rs]
        m, s = mean_std(po)
        mf, sf = mean_std(pf)
        kk = sum(int(r["k_opt"]) for r in rs); nn = sum(int(r["shots"]) for r in rs)
        lo, hi = wilson(kk, nn)
        ideal = float(rs[0]["P_opt_ideal"]); rnd = float(rs[0]["P_opt_rastgele"])
        twoq = round(sum(int(r["iki_qubit_kapi"]) for r in rs) / len(rs))
        print(f"{o:<6}{p:>3} {k:<11}{len(rs):>3}{twoq:>6}  {m:>9.4f} ± {s:.4f}  "
              f"[{lo:.4f}, {hi:.4f}]{ideal:>10.4f}{m / ideal:>10.2f}{m / rnd:>10.1f}"
              f"{mf:>8.3f}±{sf:.3f}")
        out.append({"ornek": o, "p": p, "kapi": k, "tekrar": len(rs), "iki_qubit_kapi_ort": twoq,
                    "P_opt_ort": m, "P_opt_ss": s, "P_opt_GA_alt": lo, "P_opt_GA_ust": hi,
                    "P_opt_ideal": ideal, "QPU_ideal_orani": m / ideal,
                    "rastgeleye_kazanc": m / rnd, "P_gecerli_ort": mf, "P_gecerli_ss": sf})
    if out:
        with open(out_path, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        print(f"\nÖzet: {out_path}")
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", nargs="+", default=["4d", "5d"], choices=["4d", "5d", "6d"])
    ap.add_argument("--p", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--gates", nargs="+", default=["standard", "fractional"],
                    choices=["standard", "fractional"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--level", default="energy", choices=list(LEVEL_CFG))
    ap.add_argument("--objective", default="cvar0.1")
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--submit", action="store_true", help="planı gösterdikten sonra onayla gönder")
    ap.add_argument("--yes", action="store_true", help="onay sorma (dikkat!)")
    ap.add_argument("--summarize", action="store_true", help="yalnız kayıtlı sonuçları özetle")
    args = ap.parse_args()

    if args.summarize:
        summarize(); return

    from src import ibm
    cfgs = load_configs(args.inst, args.p, args.level, args.objective)
    svc = ibm.service()
    backends = {g: ibm.get_backend(args.backend, fractional=(g == "fractional"), svc=svc)
                for g in args.gates}
    print(f"Backend: {args.backend} | {len(cfgs)} yapılandırma × {len(args.gates)} kapı türü "
          f"× {args.reps} tekrar, {args.shots} atış")
    items = transpile_all(cfgs, backends, args.reps)
    est = print_plan(items, args.shots)

    try:
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        from kota import LIMIT_S, used_seconds
        used, n_jobs = used_seconds()
        print(f"\nToplam {len(items)} devre, {len(backends)} iş. Tahmini QPU süresi ≤ {est:.0f} s "
              f"(kaba üst sınır). Kayıtlı kullanım (28 gün): {used:.0f} s / {LIMIT_S:.0f} s.")
        if used + est > LIMIT_S:
            print("UYARI: tahmin, kalan kotayı aşabilir!")
    except Exception:  # noqa: BLE001
        print(f"\nToplam {len(items)} devre. Tahmini QPU süresi ≤ {est:.0f} s.")

    if not args.submit:
        print("\nPLAN modu: hiçbir iş gönderilmedi. Göndermek için --submit ekleyin.")
        return
    if not args.yes:
        ans = input("\nGerçek QPU'ya gönderilsin mi? (evet/hayır): ").strip().lower()
        if ans not in ("evet", "e", "yes", "y"):
            print("İptal edildi; iş gönderilmedi."); return

    rows, log = submit(items, backends, args.shots)
    append_csv(rows)
    log_path = ibm.save_log(log, "e05")
    print(f"\nKaydedildi: {CSV_PATH} ve {log_path}")
    summarize()


if __name__ == "__main__":
    main()
