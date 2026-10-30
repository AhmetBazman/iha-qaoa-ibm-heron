"""IBM Quantum'daki geçmiş işlerin ham sonuçlarını indirir (kayıp CSV'yi kurtarmak için).

Her iş için:
  * <klasor>/<is_id>.json  → tam sayımlar (bit dizisi → adet), backend, tarih, QPU süresi
  * <klasor>/ozet.csv      → iş başına satır: optimum sayısı, P(opt), %95 GA

Kullanım (sanal makinede, ~/tez/iha_rota_gui içinde):
    python araclar/ibm_sonuclari_indir.py --tarih 2026-10-24 --optimum 0010000010

--optimum: optimum rotanın bit dizisi (6d, budanmış M=10 için 0010000010).
Bit uzunluğu --optimum ile aynı olmayan işler (ör. Bell testleri) atlanır.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sayimlar(is_):
    veri = is_.result()[0].data
    for ad in ("meas", "c", *[a for a in dir(veri) if not a.startswith("_")]):
        alan = getattr(veri, ad, None)
        if alan is not None and hasattr(alan, "get_counts"):
            return alan.get_counts()
    raise RuntimeError("ölçüm kaydı bulunamadı")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarih", required=True, help="Bu tarihten sonraki işler (YYYY-AA-GG)")
    ap.add_argument("--optimum", required=True, help="Optimum bit dizisi, ör. 0010000010")
    ap.add_argument("--backend", default=None, help="Yalnız bu işlemci (ör. ibm_fez)")
    ap.add_argument("--klasor", default="qpu_indirilen", help="Çıktı klasörü")
    ap.add_argument("--limit", type=int, default=100)
    a = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    isler = svc.jobs(limit=a.limit, backend_name=a.backend,
                     created_after=datetime.fromisoformat(a.tarih), descending=False)
    out = Path(a.klasor)
    out.mkdir(exist_ok=True)
    n_bit = len(a.optimum)
    satirlar = []
    print(f"{len(isler)} iş bulundu.")
    for is_ in isler:
        jid = is_.job_id()
        try:
            durum = str(getattr(is_.status(), "name", is_.status()))
            if durum.upper() != "DONE":
                print(f"  {jid}: {durum} – atlandı")
                continue
            c = sayimlar(is_)
        except Exception as e:  # noqa: BLE001
            print(f"  {jid}: okunamadı ({e})")
            continue
        uzunluk = len(next(iter(c)))
        if uzunluk != n_bit:
            print(f"  {jid}: {uzunluk} bit – atlandı (Bell vb.)")
            continue
        try:
            usage = is_.usage()
        except Exception:  # noqa: BLE001
            usage = None
        try:
            tarih = is_.creation_date.isoformat()
        except Exception:  # noqa: BLE001
            tarih = ""
        backend = is_.backend().name
        N = sum(c.values())
        k = c.get(a.optimum, 0)
        lo, hi = wilson(k, N)
        (out / f"{jid}.json").write_text(json.dumps(
            {"is_id": jid, "backend": backend, "tarih": tarih, "qpu_sure_s": usage,
             "shots": N, "optimum": a.optimum, "optimum_sayisi": k, "counts": c},
            indent=1), encoding="utf8")
        satirlar.append({"tarih": tarih, "is_id": jid, "backend": backend, "shots": N,
                         "optimum_sayisi": k, "P_opt": round(k / N, 5),
                         "GA95_alt": round(lo, 5), "GA95_ust": round(hi, 5),
                         "farkli_dizi": len(c), "qpu_sure_s": usage})
        print(f"  {tarih[:19]}  {jid}  {backend}  optimum {k}/{N}  P(opt)={k / N:.4f}")

    if satirlar:
        with open(out / "ozet.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
            w.writeheader()
            w.writerows(satirlar)
        print(f"\n{len(satirlar)} iş kaydedildi → {out.resolve()}/ozet.csv")
    else:
        print("Uygun iş bulunamadı.")


if __name__ == "__main__":
    main()
