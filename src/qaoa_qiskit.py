"""QAOA'nın Qiskit uygulaması: devre, gürültülü simülasyon, transpile metrikleri, QPU.

Konvansiyon qaoa.py ile birebir aynıdır; bu yüzden numpy'de bulunan (γ, β)
parametreleri doğrudan bu devreye aktarılır (QPU'da optimizasyon döngüsü koşulmaz).
tests/test_qaoa_qiskit.py iki uygulamanın aynı olasılıkları verdiğini doğrular.
"""
from __future__ import annotations

import time
from datetime import datetime

import numpy as np

from .qaoa import QAOAProblem
from .qubo import Ising

TWO_Q = ("cz", "ecr", "cx", "rzz", "swap")


# --------------------------------------------------------------------------
# Devre
# --------------------------------------------------------------------------
def build_circuit(ising: Ising, p: int, scale: float, measure: bool = True):
    """Parametrik QAOA devresi. Parametre sırası açıkça tutulur (g[l], b[l])."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n = len(ising.h)
    g, b = ParameterVector("g", p), ParameterVector("b", p)
    qc = QuantumCircuit(n, name=f"QAOA_p{p}")
    qc.h(range(n))
    for l in range(p):
        for i in range(n):
            if ising.h[i]:
                qc.rz(2 * g[l] * (ising.h[i] / scale), i)
        for i in range(n):
            for j in range(i + 1, n):
                if ising.J[i, j]:
                    qc.rzz(2 * g[l] * (ising.J[i, j] / scale), i, j)
        for i in range(n):
            qc.rx(2 * b[l], i)
    if measure:
        qc.measure_all()
    return qc, g, b


def bind(qc, g, b, gammas, betas):
    vals = {g[l]: float(gammas[l]) for l in range(len(g))}
    vals.update({b[l]: float(betas[l]) for l in range(len(b))})
    return qc.assign_parameters(vals)


def circuit_for(prob: QAOAProblem, ising: Ising, gammas, betas, measure=True):
    qc, g, b = build_circuit(ising, len(gammas), prob.scale, measure)
    return bind(qc, g, b, gammas, betas)


def statevector_probs(qc_no_measure) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    return Statevector(qc_no_measure).probabilities()   # indeks bit i = qubit i


# --------------------------------------------------------------------------
# Ölçüm sonuçlarından metrik
# --------------------------------------------------------------------------
def counts_to_index(counts: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for bs, c in counts.items():
        k = int(bs.replace(" ", ""), 2)       # sağdaki karakter = qubit 0
        out[k] = out.get(k, 0) + c
    return out


def counts_metrics(prob: QAOAProblem, counts: dict) -> dict:
    idx = counts_to_index(counts)
    shots = sum(idx.values())
    keys = np.fromiter(idx.keys(), dtype=np.int64)
    vals = np.fromiter(idx.values(), dtype=float)
    feas = prob.feasible[keys]
    opt = prob.optimal[keys]
    e = prob.energies[keys]
    best = float(e[feas].min()) if feas.any() else float("nan")
    return {"shots": shots,
            "P_opt": float(vals[opt].sum() / shots),
            "P_gecerli": float(vals[feas].sum() / shots),
            "ornekte_opt_bulundu": bool(opt.any()),
            "ornek_en_iyi_gecerli_enerji": best,
            "farkli_dizi": len(idx),
            "ortalama_enerji": float(vals @ e / shots)}


# --------------------------------------------------------------------------
# Transpile ve devre metrikleri
# --------------------------------------------------------------------------
def transpile_for(backend, qc, optimization_level: int = 3, seed: int = 7):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                      seed_transpiler=seed)
    return strip_global_phase_gates(pm.run(qc))


def strip_global_phase_gates(isa):
    """Kesirli (fractional) RZZ derlemesi devreye 'global_phase' komutu ekleyebiliyor;
    IBM doğrulayıcısı bunu reddediyor. Komut fiziksel değildir (yalnız genel faz):
    devreden çıkarılıp circuit.global_phase'e eklenir; ölçüm olasılıkları değişmez."""
    gp = [ins for ins in isa.data if ins.operation.name == "global_phase"]
    if not gp:
        return isa
    out = isa.copy()
    out.data = [ins for ins in isa.data if ins.operation.name != "global_phase"]
    for ins in gp:
        out.global_phase += float(ins.operation.params[0])
    return out


def circuit_stats(isa) -> dict:
    ops = dict(isa.count_ops())
    two_q = sum(1 for ins in isa.data
                if ins.operation.num_qubits == 2 and ins.operation.name not in ("barrier",))
    try:
        depth_2q = isa.depth(lambda ins: ins.operation.num_qubits == 2
                             and ins.operation.name != "barrier")
    except Exception:  # noqa: BLE001
        depth_2q = None
    try:
        phys = list(isa.layout.final_index_layout())
    except Exception:  # noqa: BLE001
        phys = None
    return {"derinlik": isa.depth(), "iki_qubit_kapi": two_q, "iki_qubit_derinlik": depth_2q,
            "kapi_sayilari": {k: int(v) for k, v in ops.items()}, "fiziksel_qubitler": phys}


# --------------------------------------------------------------------------
# Gürültülü simülasyon (sahte backend = gerçek cihazın kayıtlı gürültü modeli)
# --------------------------------------------------------------------------
def fake_backend(prefer=("FakeMarrakesh", "FakeFez", "FakeKingston", "FakeTorino")):
    from qiskit_ibm_runtime import fake_provider as fp
    for name in prefer:
        if hasattr(fp, name):
            return getattr(fp, name)()
    raise RuntimeError("Uygun Heron sahte backend bulunamadı; qiskit-ibm-runtime'ı güncelleyin.")


def run_noisy(prob: QAOAProblem, ising: Ising, gammas, betas, backend=None,
              shots: int = 1000, seed: int = 7, threads: int = 1,
              max_two_qubit: int | None = 600) -> dict:
    """Gürültülü simülasyon. Maliyet ≈ atış × kapı × 2^n olduğundan büyük devrelerde
    sanal makineyi kilitleyebilir: iki-qubit kapı sayısı max_two_qubit'i aşarsa
    simülasyon ATLANIR (None = sınırsız). threads: Aer'in kullanacağı çekirdek sayısı
    (1 = makine yanıt vermeye devam eder)."""
    from qiskit_aer import AerSimulator
    backend = backend or fake_backend()
    isa = transpile_for(backend, circuit_for(prob, ising, gammas, betas), seed=seed)
    stats = circuit_stats(isa)
    if max_two_qubit is not None and stats["iki_qubit_kapi"] > max_two_qubit:
        return {**stats, "backend": backend.name, "atlandi": True,
                "P_opt": float("nan"), "P_gecerli": float("nan"),
                "neden": f"{stats['iki_qubit_kapi']} iki-qubit kapı > sınır {max_two_qubit}"}
    sim = AerSimulator.from_backend(backend, max_parallel_threads=threads,
                                    max_parallel_shots=threads)
    t0 = time.perf_counter()
    counts = sim.run(isa, shots=shots, seed_simulator=seed).result().get_counts()
    m = counts_metrics(prob, counts)
    m.update(stats)
    m.update({"backend": backend.name, "sure_s": time.perf_counter() - t0, "atlandi": False})
    return m


# --------------------------------------------------------------------------
# Gerçek QPU
# --------------------------------------------------------------------------
def run_on_qpu(prob: QAOAProblem, ising: Ising, gammas, betas, backend_name=None,
               shots: int = 4000, submit: bool = False, fractional: bool = False,
               meta: dict | None = None) -> dict:
    """submit=False (varsayılan): yalnız transpile + kalibrasyon kaydı, KOTA HARCAMAZ.
    submit=True: işi SamplerV2 ile gönderir, sonucu ve QPU süresini günlüğe yazar."""
    from . import ibm

    backend = ibm.get_backend(backend_name, fractional=fractional)
    isa = transpile_for(backend, circuit_for(prob, ising, gammas, betas))
    stats = circuit_stats(isa)
    rec = {"tarih": datetime.now().isoformat(), "backend": backend.name, "shots": shots,
           "fractional": fractional, "gammas": list(map(float, gammas)),
           "betas": list(map(float, betas)), "n_qubit_mantiksal": prob.n,
           "devre": stats, "gonderildi": submit, **(meta or {})}
    rec["kalibrasyon"] = ibm.calibration_snapshot(backend, stats["fiziksel_qubitler"])
    if not submit:
        rec["log"] = str(ibm.save_log(rec, "kuru"))
        return rec

    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa], shots=shots)
    rec["job_id"] = job.job_id()
    print(f"İş gönderildi: {rec['job_id']} ({backend.name}). Sonuç bekleniyor...")
    result = job.result()
    counts = result[0].data.meas.get_counts()
    rec["sonuc"] = counts_metrics(prob, counts)
    rec["qpu_sure_s"] = ibm.job_usage_seconds(job)
    rec["counts"] = counts
    rec["log"] = str(ibm.save_log(rec, "qpu"))
    return rec
