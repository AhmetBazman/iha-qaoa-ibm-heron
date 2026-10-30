"""IBM Quantum yardımcıları: QPU seçimi, kalibrasyon kaydı, iş günlüğü.

Kimlik bilgisi bu dosyada YOKTUR; hesap daha önce QiskitRuntimeService.save_account()
ile ~/.qiskit/ altına kaydedilmiş olmalıdır.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "results" / "qpu_logs"
TWO_Q_GATES = ("cz", "ecr", "cx", "rzz")


def service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService()


def list_backends(svc=None) -> list[dict]:
    """tools/ibm_durum.py ile aynı bilgi; programdan kullanmak için."""
    svc = svc or service()
    out = []
    for b in svc.backends(simulator=False):
        try:
            st = b.status()
            out.append({"ad": b.name, "qubit": b.num_qubits, "online": bool(st.operational),
                        "kuyruk": st.pending_jobs, "mesaj": str(st.status_msg)})
        except Exception as e:  # noqa: BLE001
            out.append({"ad": b.name, "qubit": b.num_qubits, "online": False,
                        "kuyruk": None, "mesaj": f"hata: {e}"})
    return sorted(out, key=lambda d: (not d["online"], d["kuyruk"] if d["kuyruk"] is not None else 1e9))


def get_backend(name: str | None = None, fractional: bool = False, svc=None):
    """name=None → en az kuyruklu çevrimiçi QPU.
    fractional=True → Heron işlemcilerde doğal RZZ(θ) kapısını açar (deneysel;
    QAOA'nın ZZ terimlerini CZ ayrıştırması olmadan uygular)."""
    svc = svc or service()
    if name is None:
        name = list_backends(svc)[0]["ad"]
    if fractional:
        try:
            return svc.backend(name, use_fractional_gates=True)
        except TypeError:
            print("Uyarı: bu qiskit-ibm-runtime sürümü use_fractional_gates desteklemiyor.")
    return svc.backend(name)


def calibration_snapshot(backend, physical_qubits=None) -> dict:
    """Seçilen fiziksel qubitlerin o anki T1/T2, okuma hatası ve iki-qubit kapı hataları.
    H2 hipotezinde simülasyon–donanım farkını açıklamak için her işle birlikte saklanır."""
    snap = {"backend": backend.name, "zaman_utc": datetime.now(timezone.utc).isoformat(),
            "qubitler": {}, "iki_qubit_hatalari": {}}
    tgt = backend.target
    qubits = list(physical_qubits) if physical_qubits is not None else list(range(backend.num_qubits))
    for q in qubits:
        d = {}
        try:
            qp = tgt.qubit_properties[q]
            d["T1_us"] = qp.t1 * 1e6 if qp.t1 else None
            d["T2_us"] = qp.t2 * 1e6 if qp.t2 else None
        except Exception:  # noqa: BLE001
            pass
        try:
            d["okuma_hatasi"] = tgt["measure"][(q,)].error
        except Exception:  # noqa: BLE001
            pass
        snap["qubitler"][str(q)] = d
    qs = set(qubits)
    for g in TWO_Q_GATES:
        if g not in tgt.operation_names:
            continue
        for pair, props in tgt[g].items():
            if props is not None and pair[0] in qs and pair[1] in qs and props.error is not None:
                snap["iki_qubit_hatalari"][f"{g}{pair}"] = props.error
    errs = list(snap["iki_qubit_hatalari"].values())
    ro = [v["okuma_hatasi"] for v in snap["qubitler"].values() if v.get("okuma_hatasi") is not None]
    snap["ozet"] = {"ort_iki_qubit_hatasi": sum(errs) / len(errs) if errs else None,
                    "ort_okuma_hatasi": sum(ro) / len(ro) if ro else None}
    return snap


def save_log(record: dict, prefix: str = "qpu") -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"{prefix}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf8")
    return path


def job_usage_seconds(job) -> float | None:
    """İşin harcadığı QPU süresi (kota takibi için). Sürüme göre farklı yerlerde durur."""
    for getter in (lambda: job.usage(),
                   lambda: job.metrics()["usage"]["quantum_seconds"],
                   lambda: job.metrics()["usage"]["seconds"]):
        try:
            v = getter()
            if v is not None:
                return float(v)
        except Exception:  # noqa: BLE001
            continue
    return None
