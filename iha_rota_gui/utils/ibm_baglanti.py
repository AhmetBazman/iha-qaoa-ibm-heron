"""IBM Quantum Platform bağlantısı (qiskit-ibm-runtime).

Bu modül Qt'den bağımsızdır; fonksiyonlar arka plan iş parçacığında çağrılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

try:
    import qiskit  # noqa: F401
    import qiskit_ibm_runtime  # noqa: F401
    QISKIT_VAR, QISKIT_HATA = True, ""
except ImportError as _e:  # GUI yine de açılsın, sekmeler uyarı göstersin
    QISKIT_VAR, QISKIT_HATA = False, str(_e)

KANAL = "ibm_quantum_platform"
SON_DURUMLAR = {"DONE", "ERROR", "CANCELLED"}


# ------------------------------------------------------------------ Hesap
def kayitli_hesap_var() -> bool:
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
        return bool(QiskitRuntimeService.saved_accounts())
    except Exception:  # noqa: BLE001
        return False


def baglan(token: str | None = None, instance: str | None = None, kaydet: bool = False):
    """Token verilirse onunla, verilmezse kayıtlı varsayılan hesapla bağlanır."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    instance = (instance or "").strip() or None
    if token:
        token = token.strip()
        if kaydet:
            QiskitRuntimeService.save_account(
                channel=KANAL, token=token, instance=instance,
                overwrite=True, set_as_default=True,
            )
        servis = QiskitRuntimeService(channel=KANAL, token=token, instance=instance)
    else:
        servis = QiskitRuntimeService()
    # Bağlantıyı gerçekten doğrulamak için bir backend listesi iste
    servis.backends()
    return servis


# --------------------------------------------------------------- Backend
@dataclass
class BackendBilgi:
    ad: str
    qubit: int
    bekleyen_is: int
    calisiyor: bool
    durum_mesaji: str
    islemci: str


def backend_listesi(servis) -> list[BackendBilgi]:
    """Erişilebilir gerçek QPU'ları ve anlık kuyruk yoğunluğunu döndürür."""
    sonuc = []
    for b in servis.backends():
        if getattr(b, "simulator", False) or b.name.startswith("simulator"):
            continue
        try:
            d = b.status()
            bekleyen, calisiyor, mesaj = d.pending_jobs, d.operational, d.status_msg
        except Exception as e:  # noqa: BLE001
            bekleyen, calisiyor, mesaj = -1, False, f"durum alınamadı ({e})"
        islemci = getattr(b, "processor_type", None) or {}
        if isinstance(islemci, dict):
            islemci = " ".join(str(v) for v in (islemci.get("family"), islemci.get("revision")) if v)
        sonuc.append(BackendBilgi(b.name, b.num_qubits, bekleyen, calisiyor, mesaj or "", str(islemci)))
    sonuc.sort(key=lambda x: (not x.calisiyor, x.bekleyen_is if x.bekleyen_is >= 0 else 10**9))
    return sonuc


# ------------------------------------------------------------------- İşler
def _pass_manager(backend, seviye: int):
    try:
        from qiskit.transpiler import generate_preset_pass_manager
    except ImportError:  # eski qiskit sürümleri
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    return generate_preset_pass_manager(optimization_level=seviye, backend=backend)


def devre_metrikleri(devre) -> dict:
    iki_qubit = sum(1 for k in devre.data if k.operation.num_qubits == 2)
    return {"derinlik": devre.depth(), "iki_qubit_kapi": iki_qubit,
            "kapi_sayilari": dict(devre.count_ops())}


def devre_gonder(servis, backend_adi: str, devre, shots: int, opt_seviye: int = 1) -> dict:
    """Devreyi seçilen QPU için transpile eder ve SamplerV2 ile gönderir."""
    from qiskit_ibm_runtime import SamplerV2

    backend = servis.backend(backend_adi)
    isa = _pass_manager(backend, opt_seviye).run(devre)
    try:
        fiziksel = list(isa.layout.final_index_layout())
    except Exception:  # noqa: BLE001
        fiziksel = []

    sampler = SamplerV2(mode=backend)
    is_ = sampler.run([isa], shots=shots)
    return {
        "job": is_,
        "id": is_.job_id(),
        "backend": backend_adi,
        "shots": shots,
        "zaman": datetime.now().strftime("%H:%M:%S"),
        "fiziksel_qubitler": fiziksel,
        "kayit_adlari": [c.name for c in devre.cregs],
        "durum": "QUEUED",
        **devre_metrikleri(isa),
    }


def is_getir(servis, is_id: str) -> dict:
    """Daha önce gönderilmiş bir işi ID ile geri getirir."""
    is_ = servis.job(is_id.strip())
    try:
        backend = is_.backend().name
    except Exception:  # noqa: BLE001
        backend = "?"
    return {"job": is_, "id": is_.job_id(), "backend": backend, "shots": None,
            "zaman": "(getirildi)", "fiziksel_qubitler": [], "kayit_adlari": None,
            "durum": is_durumu(is_), "derinlik": None, "iki_qubit_kapi": None}


def is_durumu(is_) -> str:
    d = is_.status()
    return str(getattr(d, "name", d)).upper()


def _sayimlari_al(pub_sonuc, kayit_adlari) -> dict:
    veri = pub_sonuc.data
    if not kayit_adlari:
        try:
            kayit_adlari = list(veri.keys())
        except Exception:  # noqa: BLE001
            kayit_adlari = [a for a in dir(veri) if not a.startswith("_")]
    for ad in kayit_adlari:
        alan = getattr(veri, ad, None)
        if alan is not None and hasattr(alan, "get_counts"):
            return alan.get_counts()
    raise RuntimeError("Sonuçta ölçüm kaydı bulunamadı.")


def is_sonucu(is_, kayit_adlari=None) -> dict:
    return _sayimlari_al(is_.result()[0], kayit_adlari)


def yerel_calistir(devre, shots: int) -> dict:
    """Gürültüsüz yerel simülasyon (IBM hesabı gerekmez)."""
    from qiskit.primitives import StatevectorSampler

    sonuc = StatevectorSampler().run([devre], shots=shots).result()
    return _sayimlari_al(sonuc[0], [c.name for c in devre.cregs])
