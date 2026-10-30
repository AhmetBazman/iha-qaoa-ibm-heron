"""Deney 6: Seyrek QUBO ve hata azaltmanın gerçek QPU'daki etkisi.

Izgara (varsayılan):
    (örnek, p) ∈ {(4d, 2), (5d, 1), (5d, 2)}
  × kodlama   ∈ {yogun (sayı kısıtlı), seyrek (sayı kısıtı yok + son-seçim)}
  × hata azaltma ∈ {yok, dd_twirl (dynamical decoupling + gate twirling)}
  × 3 tekrar  = 36 devre, 2 iş (hata azaltma ayarı iş düzeyinde olduğu için)

Parametreler bu betik içinde numpy simülatörüyle bulunur (CVaR α=0,1) ve
results/e06_params.json dosyasına yazılır; tekrar çalıştırıldığında oradan okunur.

Çalıştırma:
    python -m experiments.e06_sparse_mitigation               # PLAN (gönderilmez)
    python -m experiments.e06_sparse_mitigation --submit      # plan → "evet" → gönder
    python -m experiments.e06_sparse_mitigation --summarize   # özet tablo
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

from src.qaoa import metrics, optimize, prepare, probabilities
from src.qubo import build_route_selection, to_ising
from src.stats import mean_std, wilson

from .common import LEVEL_CFG, named_instance

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "e06_qpu.csv"
PARAMS_PATH = RESULTS / "e06_params.json"
SEC_PER_PUB = 1.5           # e05 ölçümü: 24 devre ≈ 32 s → ~1,3 s/devre (+ pay)
ENCODINGS = {"yogun": True, "seyrek": False}
MITIGATIONS = ("yok", "dd_twirl")

FIELDS = ["tarih", "backend", "ornek", "p", "kodlama", "hata_azaltma", "tekrar", "qubit",
          "etkilesim", "iki_qubit_kapi", "iki_qubit_derinlik", "derinlik", "fiziksel_qubitler",
          "shots", "k_opt", "P_opt", "P_gecerli", "P_opt_ideal", "P_gecerli_ideal",
          "P_opt_rastgele", "job_id"]


# --------------------------------------------------------------------------
def load_configs(pairs, encodings, level="energy", alpha=0.1):
    cache = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    cfgs, changed = [], False
    for key, p in pairs:
        inst = named_instance(key)
        for enc in encodings:
            q = build_route_selection(inst, LEVEL_CFG[level], count_constraint=ENCODINGS[enc])
            prob = prepare(q, inst)
            ck = f"{key}|{level}|{enc}|cvar{alpha}|p{p}"
            if ck not in cache:
                print(f"  parametre aranıyor: {ck} ({q.n} qubit)...", flush=True)
                r = optimize(prob, p_max=p, objective="cvar", alpha=alpha)[-1]
                cache[ck] = {"gammas": r["gammas"], "betas": r["betas"]}
                changed = True
            g, b = cache[ck]["gammas"], cache[ck]["betas"]
            ideal = metrics(prob, probabilities(prob, np.r_[g, b]))
            cfgs.append({"ornek": key, "p": p, "kodlama": enc, "prob": prob, "isg": to_ising(q),
                         "gammas": g, "betas": b, "ideal": ideal, "qubit": q.n,
                         "etkilesim": q.n_couplings})
    if changed:
        RESULTS.mkdir(exist_ok=True)
        PARAMS_PATH.write_text(json.dumps(cache, indent=1), encoding="utf8")
    return cfgs


def transpile_all(cfgs, backend, mitigations, reps):
    from src.qaoa_qiskit import circuit_for, circuit_stats, transpile_for
    items = []
    for c in cfgs:
        qc = circuit_for(c["prob"], c["isg"], c["gammas"], c["betas"])
        isas = [transpile_for(backend, qc, seed=7 + r) for r in range(reps)]
        for mit in mitigations:          # aynı derlenmiş devreler, farklı çalıştırma ayarı
            for r, isa in enumerate(isas):
                items.append({**c, "hata_azaltma": mit, "tekrar": r + 1, "isa": isa,
                              "stats": circuit_stats(isa), "backend": backend.name})
    return items


def print_plan(items, shots):
    print(f"\n{'örnek':<6}{'p':>3}  {'kodlama':<8}{'qubit':>6}{'etkileşim':>11}"
          f"{'2q kapı (tekrarlar)':>22}{'ideal P(opt)':>14}")
    seen = {}
    for it in items:
        seen.setdefault((it["ornek"], it["p"], it["kodlama"]), []).append(it)
    for (o, p, k), its in seen.items():
        reps = [i for i in its if i["hata_azaltma"] == its[0]["hata_azaltma"]]
        twoq = ", ".join(str(i["stats"]["iki_qubit_kapi"]) for i in reps)
        print(f"{o:<6}{p:>3}  {k:<8}{its[0]['qubit']:>6}{its[0]['etkilesim']:>11}{twoq:>22}"
              f"{its[0]['ideal']['P_opt']:>14.4f}")
    return SEC_PER_PUB * len(items) * shots / 4000


def make_sampler(backend, mitigation):
    from qiskit_ibm_runtime import SamplerV2
    s = SamplerV2(mode=backend)
    applied = {}
    if mitigation == "dd_twirl":
        try:
            s.options.dynamical_decoupling.enable = True
            s.options.dynamical_decoupling.sequence_type = "XpXm"
            applied["dynamical_decoupling"] = "XpXm"
        except Exception as e:  # noqa: BLE001
            print(f"   Uyarı: dynamical decoupling ayarlanamadı: {e}")
        try:
            s.options.twirling.enable_gates = True
            s.options.twirling.num_randomizations = "auto"
            applied["twirling"] = "gates, auto"
        except Exception as e:  # noqa: BLE001
            print(f"   Uyarı: twirling ayarlanamadı: {e}")
    return s, applied


def submit(items, backend, mitigations, shots):
    from src import ibm
    from src.qaoa_qiskit import counts_metrics

    jobs = {}
    for mit in mitigations:
        mine = [it for it in items if it["hata_azaltma"] == mit]
        sampler, applied = make_sampler(backend, mit)
        job = sampler.run([it["isa"] for it in mine], shots=shots)
        jobs[mit] = (job, mine, applied)
        print(f"İş gönderildi [{mit}]: {job.job_id()} ({len(mine)} devre) {applied or ''}")

    stamp = datetime.now().isoformat(timespec="seconds")
    rows, log = [], {"tarih": stamp, "deney": "e06", "shots": shots, "isler": []}
    for mit, (job, mine, applied) in jobs.items():
        print(f"Sonuç bekleniyor [{mit}]...", flush=True)
        res = job.result()
        used = ibm.job_usage_seconds(job)
        phys = sorted({q for it in mine for q in (it["stats"]["fiziksel_qubitler"] or [])})
        log["isler"].append({"hata_azaltma": mit, "ayarlar": applied, "job_id": job.job_id(),
                             "backend": backend.name, "qpu_sure_s": used,
                             "devre_sayisi": len(mine),
                             "kalibrasyon": ibm.calibration_snapshot(backend, phys)})
        print(f"   tamam, QPU süresi {used} s")
        for it, pub in zip(mine, res):
            counts = pub.data.meas.get_counts()
            m = counts_metrics(it["prob"], counts)
            st = it["stats"]
            rows.append({"tarih": stamp, "backend": backend.name, "ornek": it["ornek"],
                         "p": it["p"], "kodlama": it["kodlama"], "hata_azaltma": mit,
                         "tekrar": it["tekrar"], "qubit": it["qubit"], "etkilesim": it["etkilesim"],
                         "iki_qubit_kapi": st["iki_qubit_kapi"],
                         "iki_qubit_derinlik": st["iki_qubit_derinlik"], "derinlik": st["derinlik"],
                         "fiziksel_qubitler": " ".join(map(str, st["fiziksel_qubitler"] or [])),
                         "shots": m["shots"], "k_opt": round(m["P_opt"] * m["shots"]),
                         "P_opt": m["P_opt"], "P_gecerli": m["P_gecerli"],
                         "P_opt_ideal": it["ideal"]["P_opt"],
                         "P_gecerli_ideal": it["ideal"]["P_gecerli"],
                         "P_opt_rastgele": it["ideal"]["P_opt_rastgele"], "job_id": job.job_id()})
            log.setdefault("counts", {})[
                f"{it['ornek']}|p{it['p']}|{it['kodlama']}|{mit}|r{it['tekrar']}"] = counts
    return rows, log


def append_csv(rows):
    RESULTS.mkdir(exist_ok=True)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def summarize(path=CSV_PATH, out_path=RESULTS / "e06_ozet.csv"):
    if not Path(path).exists():
        print("Henüz kayıtlı sonuç yok."); return []
    groups = defaultdict(list)
    with open(path, encoding="utf8") as f:
        for r in csv.DictReader(f):
            groups[(r["ornek"], int(r["p"]), r["kodlama"], r["hata_azaltma"])].append(r)
    print(f"\n{'örnek':<6}{'p':>3} {'kodlama':<8}{'azaltma':<10}{'n':>3}{'2q':>6}"
          f"{'P(opt) ort ± ss':>19}  {'%95 GA':>18}{'ideal':>8}{'QPU/ideal':>10}"
          f"{'×rastgele':>10}{'P(geçerli)':>13}")
    out = []
    for (o, p, k, mit), rs in sorted(groups.items()):
        m, s = mean_std([float(r["P_opt"]) for r in rs])
        mf, sf = mean_std([float(r["P_gecerli"]) for r in rs])
        kk = sum(int(r["k_opt"]) for r in rs); nn = sum(int(r["shots"]) for r in rs)
        lo, hi = wilson(kk, nn)
        ideal = float(rs[0]["P_opt_ideal"]); rnd = float(rs[0]["P_opt_rastgele"])
        twoq = round(sum(int(r["iki_qubit_kapi"]) for r in rs) / len(rs))
        print(f"{o:<6}{p:>3} {k:<8}{mit:<10}{len(rs):>3}{twoq:>6}{m:>10.4f} ± {s:.4f}  "
              f"[{lo:.4f}, {hi:.4f}]{ideal:>8.4f}{m / ideal:>10.2f}{m / rnd:>10.1f}"
              f"{mf:>8.3f}±{sf:.3f}")
        out.append({"ornek": o, "p": p, "kodlama": k, "hata_azaltma": mit, "tekrar": len(rs),
                    "iki_qubit_kapi_ort": twoq, "P_opt_ort": m, "P_opt_ss": s,
                    "P_opt_GA_alt": lo, "P_opt_GA_ust": hi, "P_opt_ideal": ideal,
                    "QPU_ideal_orani": m / ideal, "rastgeleye_kazanc": m / rnd,
                    "P_gecerli_ort": mf, "P_gecerli_ss": sf})
    if out:
        with open(out_path, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        print(f"\nÖzet: {out_path}")
    return out


def parse_pairs(items):
    out = []
    for s in items:
        k, p = s.split(":")
        out.append((k, int(p)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["4d:2", "5d:1", "5d:2"],
                    help="örnek:p çiftleri, ör. 4d:2 5d:1")
    ap.add_argument("--encodings", nargs="+", default=list(ENCODINGS), choices=list(ENCODINGS))
    ap.add_argument("--mitigations", nargs="+", default=list(MITIGATIONS), choices=MITIGATIONS)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        summarize(); return

    print("Yapılandırmalar hazırlanıyor (gerekirse QAOA parametreleri simülatörde aranır)...")
    cfgs = load_configs(parse_pairs(args.pairs), args.encodings)

    from src import ibm
    backend = ibm.get_backend(args.backend)
    items = transpile_all(cfgs, backend, args.mitigations, args.reps)
    est = print_plan(items, args.shots)

    sys.path.insert(0, str(ROOT / "tools"))
    from kota import LIMIT_S, used_seconds
    used, _ = used_seconds()
    print(f"\nToplam {len(items)} devre, {len(args.mitigations)} iş. Tahmini QPU süresi ≈ {est:.0f} s. "
          f"Kayıtlı kullanım (28 gün): {used:.0f} s / {LIMIT_S:.0f} s.")
    print("Not: twirling açıkken her devre birkaç rastgele kopya olarak koşar; o işin süresi "
          "tahminden uzun olabilir.")
    if used + est > LIMIT_S:
        print("UYARI: tahmin, kalan kotayı aşabilir!")

    if not args.submit:
        print("\nPLAN modu: hiçbir iş gönderilmedi. Göndermek için --submit ekleyin.")
        return
    if not args.yes:
        ans = input("\nGerçek QPU'ya gönderilsin mi? (evet/hayır): ").strip().lower()
        if ans not in ("evet", "e", "yes", "y"):
            print("İptal edildi; iş gönderilmedi."); return

    rows, log = submit(items, backend, args.mitigations, args.shots)
    append_csv(rows)
    print(f"\nKaydedildi: {CSV_PATH} ve {ibm.save_log(log, 'e06')}")
    summarize()


if __name__ == "__main__":
    main()
