"""Deney 4: Aynı QAOA parametreleri ile ideal → gürültülü simülasyon → gerçek QPU.

Önce e03 çalıştırılmış olmalı (parametreler results/e03_params.json'dan okunur).

Çalıştırma:
    python -m experiments.e04_qaoa_qiskit                       # kuru çalışma, KOTA HARCAMAZ
    python -m experiments.e04_qaoa_qiskit --inst 5d --p 2
    python -m experiments.e04_qaoa_qiskit --backend ibm_marrakesh --submit   # gerçek QPU!

Adımlar:
  1. Qiskit Statevector ile numpy simülatörünün aynı olasılıkları verdiği kontrol edilir.
  2. İdeal örnekleme (numpy) — referans.
  3. Gürültülü simülasyon: Heron sahte backend'inin kayıtlı gürültü modeli (Aer).
  4. Gerçek backend için transpile (ücretsiz) + kalibrasyon kaydı;
     --submit verilirse iş gönderilir ve sonuç/QPU süresi results/qpu_logs/ altına yazılır.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.qaoa import metrics, prepare, probabilities
from src.qaoa_qiskit import (circuit_for, run_noisy, run_on_qpu, statevector_probs)
from src.qubo import build_route_selection, to_ising

from .common import LEVEL_CFG, named_instance

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="4d", choices=["4d", "5d", "6d"])
    ap.add_argument("--level", default="energy", choices=list(LEVEL_CFG))
    ap.add_argument("--objective", default="cvar0.1", help="expectation | cvar0.1")
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--backend", default=None, help="ör. ibm_marrakesh (boş = en az kuyruklu)")
    ap.add_argument("--submit", action="store_true", help="GERÇEK QPU'ya gönder (kota harcar)")
    ap.add_argument("--fractional", action="store_true", help="Heron doğal RZZ kapıları (deneysel)")
    ap.add_argument("--skip-qpu", action="store_true", help="IBM'e hiç bağlanma (yalnız simülasyon)")
    ap.add_argument("--noisy-shots", type=int, default=1000, help="gürültülü simülasyon atış sayısı")
    ap.add_argument("--noisy-max-2q", type=int, default=600,
                    help="bu sayıdan fazla iki-qubit kapıda gürültülü simülasyonu atla (0 = sınırsız)")
    ap.add_argument("--skip-noisy", action="store_true", help="gürültülü simülasyonu hiç çalıştırma")
    args = ap.parse_args()

    key = f"n21k2-{args.inst}|{args.level}|{args.objective}|p{args.p}"
    params = json.loads((RESULTS / "e03_params.json").read_text())
    if key not in params:
        raise SystemExit(f"{key} bulunamadı. Önce e03'ü çalıştırın (6d için --big).")
    gam, bet = params[key]["gammas"], params[key]["betas"]

    inst = named_instance(args.inst)
    q = build_route_selection(inst, LEVEL_CFG[args.level])
    prob = prepare(q, inst)
    isg = to_ising(q)
    print(f"{key}: {q.n} qubit, γ={np.round(gam, 3).tolist()}, β={np.round(bet, 3).tolist()}\n")

    # 1) Çapraz doğrulama
    p_np = probabilities(prob, np.r_[gam, bet])
    p_qk = statevector_probs(circuit_for(prob, isg, gam, bet, measure=False))
    diff = float(np.abs(p_np - p_qk).max())
    print(f"1) Qiskit ↔ numpy olasılık farkı (maks): {diff:.2e}  "
          f"{'TAMAM' if diff < 1e-8 else 'UYUŞMUYOR — durun ve kontrol edin!'}")

    rows = []
    ideal = metrics(prob, p_np, shots=args.shots)
    rows.append({"ortam": "ideal (numpy)", **ideal})
    print(f"2) İdeal:     P(opt)={ideal['P_opt']:.4f}  P(geçerli)={ideal['P_gecerli']:.3f}")

    if args.skip_noisy:
        print("3) Gürültülü simülasyon atlandı (--skip-noisy)")
    else:
        print(f"3) Gürültülü simülasyon ({args.noisy_shots} atış, 1 çekirdek)...", flush=True)
        noisy = run_noisy(prob, isg, gam, bet, shots=args.noisy_shots,
                          max_two_qubit=args.noisy_max_2q or None)
        if noisy["atlandi"]:
            print(f"   ATLANDI: {noisy['neden']} (zorlamak için --noisy-max-2q 0); "
                  f"derinlik {noisy['derinlik']}")
        else:
            rows.append({"ortam": f"gürültülü sim ({noisy['backend']})", **noisy})
            print(f"   P(opt)={noisy['P_opt']:.4f}  P(geçerli)={noisy['P_gecerli']:.3f}  "
                  f"| derinlik {noisy['derinlik']}, iki-qubit kapı {noisy['iki_qubit_kapi']}  "
                  f"[{noisy['sure_s']:.0f} s]")

    if not args.skip_qpu:
        rec = run_on_qpu(prob, isg, gam, bet, backend_name=args.backend, shots=args.shots,
                         submit=args.submit, fractional=args.fractional,
                         meta={"anahtar": key, "ideal_P_opt": ideal["P_opt"]})
        d = rec["devre"]
        print(f"4) {rec['backend']}: derinlik {d['derinlik']}, iki-qubit kapı {d['iki_qubit_kapi']}, "
              f"fiziksel qubitler {d['fiziksel_qubitler']}")
        print(f"   ort. iki-qubit hata {rec['kalibrasyon']['ozet']['ort_iki_qubit_hatasi']}, "
              f"ort. okuma hatası {rec['kalibrasyon']['ozet']['ort_okuma_hatasi']}")
        if args.submit:
            s = rec["sonuc"]
            print(f"   QPU:       P(opt)={s['P_opt']:.4f}  P(geçerli)={s['P_gecerli']:.3f}  "
                  f"QPU süresi {rec['qpu_sure_s']} s")
            rows.append({"ortam": f"QPU ({rec['backend']})", **s, **d})
        else:
            print("   (kuru çalışma: iş gönderilmedi; göndermek için --submit)")
        print(f"   günlük: {rec['log']}")

    out = RESULTS / "e04_runs.csv"
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf8") as f:
        fields = ["tarih", "anahtar", "ortam", "P_opt", "P_gecerli", "ornekte_opt_bulundu",
                  "ornek_en_iyi_gecerli_enerji", "derinlik", "iki_qubit_kapi", "shots"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({"tarih": datetime.now().isoformat(timespec="seconds"), "anahtar": key, **r})
    print(f"\nEklendi: {out}")


if __name__ == "__main__":
    main()
