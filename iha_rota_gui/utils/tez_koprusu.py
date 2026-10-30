"""GUI ile tez kod tabanı (~/tez/src) arasındaki köprü.

Bu modül Qt'den bağımsızdır; fonksiyonlar arka plan iş parçacığında çağrılır.
Tüm hesaplar tezin kendi fonksiyonlarıyla yapılır (classical, qubo, qaoa, qaoa_qiskit),
böylece GUI'de görülen sayılar deney betikleriyle birebir aynıdır.

Tez klasörü şu sırayla aranır:
    1. TEZ_DIZINI ortam değişkeni
    2. GUI klasörünün üst klasörü  (ör. ~/tez/1 → ~/tez)
    3. ~/tez
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

GUI_DIZINI = Path(__file__).resolve().parent.parent
KODLAMALAR = {
    "yogun": "Yoğun (en fazla K rota terimi QUBO'da)",
    "seyrek": "Seyrek (K kısıtı ölçüm sonrası)",
    "budanmis": "Budanmış seyrek (en ucuz M rota)",
}
SEVIYELER = {
    "distance": "Mesafe + kapasite",
    "threat": "+ Tehdit",
    "energy": "+ Tehdit + yük-bağımlı enerji",
}
NUMPY_QUBIT_SINIRI = 24


# ------------------------------------------------------------- Tez klasörü
def tez_dizinini_bul() -> Path | None:
    adaylar = []
    if os.environ.get("TEZ_DIZINI"):
        adaylar.append(Path(os.environ["TEZ_DIZINI"]).expanduser())
    adaylar += [GUI_DIZINI.parent, Path.home() / "tez"]
    for d in adaylar:
        if (d / "src" / "qubo.py").exists() and (d / "src" / "qaoa.py").exists():
            return d.resolve()
    return None


TEZ_DIZINI = tez_dizinini_bul()
TEZ_HATA = ""
if TEZ_DIZINI is None:
    TEZ_VAR = False
    TEZ_HATA = ("Tez kod klasörü bulunamadı (src/qubo.py). GUI klasörünü ~/tez içine koyun "
                "veya TEZ_DIZINI ortam değişkenini ayarlayın.")
else:
    if str(TEZ_DIZINI) not in sys.path:
        sys.path.append(str(TEZ_DIZINI))
    try:
        from src.classical import Config, brute_force, check_solution, describe  # noqa: F401
        from src.instances import Instance, ThreatZone, load_params
        from src.qaoa import optimize, prepare, probabilities
        from src.qubo import build_route_selection, decode_route_selection, to_ising
        TEZ_VAR = True
    except Exception as e:  # noqa: BLE001
        TEZ_VAR = False
        TEZ_HATA = f"Tez kodu yüklenemedi ({TEZ_DIZINI}): {type(e).__name__}: {e}"


# ----------------------------------------------------------- Örnek dönüşümü
def ornekten_instance(aktif: dict):
    """Tab1'in seçili örneğini tezin Instance yapısına çevirir.

    İHA parametreleri tezdeki data/mdrp/params.txt dosyasından okunur;
    tehdit yarıçapına Tab1'deki güvenlik tamponu eklenir.
    """
    df = aktif["dugumler"]
    tampon = float(aktif.get("tampon_km", 0.0))
    tehditler = [ThreatZone(float(t.tehdit_merkez_x), float(t.tehdit_merkez_y),
                            float(t.tehdit_yaricap_km) + tampon)
                 for t in aktif["tehditler"].itertuples()]
    return Instance(
        name=f"GUI-{aktif['ad']}",
        node_ids=[int(v) for v in df["dugum_id"]],
        coords=df[["x_km", "y_km"]].to_numpy(dtype=float),
        demand=df["talep_kg"].to_numpy(dtype=float),
        params=load_params(),
        n_vehicles=2,
        threats=tehditler,
    )


def rota_etiketi(inst, order) -> str:
    return " → ".join(["D", *[inst.label(c) for c in order], "D"])


def rotalari_dugum_idsine(inst, orders) -> list[list[int]]:
    """Örnek içi indeksler → harita için orijinal düğüm numaraları ([0, 4, 17, 0] gibi)."""
    return [[inst.node_ids[0], *[inst.node_ids[c] for c in o], inst.node_ids[0]] for o in orders]


def _bitler(k: int, n: int) -> np.ndarray:
    return np.array([(k >> i) & 1 for i in range(n)])


def _dizgi(k: int, n: int) -> str:
    """Qiskit ölçüm dizgisi biçimi (sağdaki karakter = qubit 0)."""
    return format(k, f"0{n}b")


# ------------------------------------------------------------ QAOA hazırlığı
def qubo_boyutu(aktif: dict, seviye: str = "energy", yasak_bolge: bool = False,
                kodlama: str = "seyrek", M: int = 10) -> dict:
    """Hızlı ön kontrol: QAOA çalıştırmadan qubit ve etkileşim sayısını verir."""
    inst = ornekten_instance(aktif)
    cfg = Config(seviye, forbid_threat=yasak_bolge)
    q = build_route_selection(inst, cfg, count_constraint=(kodlama == "yogun"),
                              max_routes=M if kodlama == "budanmis" else None)
    return {"qubit": q.n, "etkilesim": q.n_couplings, "rota_tum": q.meta["n_routes_all"]}


def qaoa_hazirla(aktif: dict, seviye: str = "energy", yasak_bolge: bool = False,
                 kodlama: str = "seyrek", M: int = 10, p: int = 1,
                 amac: str = "cvar", alpha: float = 0.1, ust_n: int = 20) -> dict:
    """Klasik optimum + QUBO + QAOA parametre optimizasyonu (gürültüsüz, numpy).

    Dönen sözlük devre üretimi, simülasyon ve QPU sonucu değerlendirmesi için
    gereken her şeyi içerir.
    """
    inst = ornekten_instance(aktif)
    cfg = Config(seviye, forbid_threat=yasak_bolge)

    klasik = brute_force(inst, cfg)
    if klasik["status"] != "optimal":
        raise ValueError("Bu kısıtlarla geçerli bir çözüm yok (klasik çözücü 'infeasible').")

    q = build_route_selection(inst, cfg, count_constraint=(kodlama == "yogun"),
                              max_routes=M if kodlama == "budanmis" else None)
    if q.meta["uncovered"]:
        raise ValueError("Budama sonrası hiçbir rotanın kapsamadığı müşteri var: "
                         f"{[inst.label(c) for c in q.meta['uncovered']]}. M değerini artırın.")
    if q.n > NUMPY_QUBIT_SINIRI:
        raise ValueError(f"QUBO {q.n} qubit; gürültüsüz simülasyon sınırı {NUMPY_QUBIT_SINIRI}. "
                         "Seyrek/budanmış kodlama seçin veya M'yi küçültün.")

    prob = prepare(q, inst)

    # QUBO'nun en iyi geçerli çözümü gerçek (budanmamış) optimumla aynı mı?
    k_opt = int(np.flatnonzero(prob.optimal)[0])
    qubo_opt = decode_route_selection(inst, q, _bitler(k_opt, q.n), cfg)
    korundu = qubo_opt["feasible"] and abs(qubo_opt["cost"] - klasik["cost"]) < 1e-6

    gecmis = optimize(prob, p_max=p, objective=amac, alpha=alpha)
    son = gecmis[-1]
    gammas, betas = son["gammas"], son["betas"]
    P = probabilities(prob, np.r_[gammas, betas])

    # En olası durumlar
    ust = []
    for k in np.argsort(P)[::-1][:ust_n]:
        k = int(k)
        kayit = {"dizgi": _dizgi(k, q.n), "olasilik": float(P[k]),
                 "gecerli": bool(prob.feasible[k]), "optimal": bool(prob.optimal[k]),
                 "rotalar": "", "maliyet": None}
        if prob.feasible[k]:
            d = decode_route_selection(inst, q, _bitler(k, q.n), cfg)
            kayit["rotalar"] = " | ".join(rota_etiketi(inst, o) for o in d["orders"])
            kayit["maliyet"] = d["cost"]
        ust.append(kayit)

    # En olası GEÇERLİ çözüm (haritada gösterilir)
    gecerli_idx = np.flatnonzero(prob.feasible)
    k_en = int(gecerli_idx[np.argmax(P[gecerli_idx])])
    en_olasi = decode_route_selection(inst, q, _bitler(k_en, q.n), cfg)

    return {
        "inst": inst, "cfg": cfg, "qubo": q, "prob": prob, "ising": to_ising(q),
        "ayarlar": {"seviye": seviye, "yasak_bolge": yasak_bolge, "kodlama": kodlama,
                    "M": M, "p": p, "amac": amac, "alpha": alpha},
        "klasik": klasik,
        "klasik_metin": describe(inst, klasik["orders"], cfg),
        "optimum_korundu": korundu,
        "qubo_opt_maliyet": qubo_opt["cost"],
        "gecmis": gecmis,
        "gammas": gammas, "betas": betas,
        "ust_durumlar": ust,
        "en_olasi_gecerli": {"orders": en_olasi["orders"], "maliyet": en_olasi["cost"],
                             "olasilik": float(P[k_en])},
        "optimal_dizgiler": {_dizgi(int(k), q.n) for k in np.flatnonzero(prob.optimal)},
        "gecerli_dizgiler": {_dizgi(int(k), q.n) for k in gecerli_idx},
        "ozet": {
            "qubit": q.n, "etkilesim": q.n_couplings,
            "rota_degiskeni": q.meta["n_route_vars"], "slack": q.meta["n_slack"],
            "rota_tum": q.meta["n_routes_all"],
            "rzz_kapi_mantiksal": q.n_couplings * p,
            "P_opt_rastgele": son["P_opt_rastgele"],
        },
    }


# --------------------------------------------------------- Qiskit kısımları
def qaoa_devresi(sonuc: dict):
    """Bulunan (γ, β) ile bağlanmış, ölçümlü QAOA devresi."""
    from src.qaoa_qiskit import circuit_for

    qc = circuit_for(sonuc["prob"], sonuc["ising"], sonuc["gammas"], sonuc["betas"], measure=True)
    a = sonuc["ayarlar"]
    qc.name = f"QAOA_{sonuc['inst'].name}_{a['kodlama']}_p{a['p']}"
    return qc


def sayimlari_degerlendir(sonuc: dict, counts: dict) -> dict:
    """QPU / simülasyon sayımları → tezin metrikleri (P_opt, P_gecerli, en iyi çözüm)."""
    from src.qaoa_qiskit import counts_metrics, counts_to_index

    m = counts_metrics(sonuc["prob"], counts)
    inst, q, cfg, prob = sonuc["inst"], sonuc["qubo"], sonuc["cfg"], sonuc["prob"]
    idx = counts_to_index(counts)
    gecerli = {k: c for k, c in idx.items() if prob.feasible[k]}
    m["en_iyi_rotalar"] = None
    if gecerli:
        k_best = min(gecerli, key=lambda k: prob.energies[k])
        d = decode_route_selection(inst, q, _bitler(k_best, q.n), cfg)
        m["en_iyi_rotalar"] = d["orders"]
        m["en_iyi_maliyet"] = d["cost"]
    m["klasik_maliyet"] = sonuc["klasik"]["cost"]
    m["optimum_korundu"] = sonuc["optimum_korundu"]
    return m


def degerlendirme_metni(m: dict) -> str:
    satir = (f"P(opt) = {m['P_opt']:.4f} · P(geçerli) = {m['P_gecerli']:.4f} · "
             f"farklı dizi = {m['farkli_dizi']}")
    if m.get("en_iyi_rotalar") is not None:
        fark = 100 * (m["en_iyi_maliyet"] - m["klasik_maliyet"]) / m["klasik_maliyet"]
        satir += f" · ölçülen en iyi geçerli maliyet {m['en_iyi_maliyet']:.2f} (optimuma fark %{fark:.2f})"
    else:
        satir += " · geçerli çözüm ölçülmedi"
    if not m.get("optimum_korundu", True):
        satir += " · UYARI: budanmış QUBO gerçek optimumu içermiyor"
    return satir


def devre_ozeti(qc) -> dict:
    iki = sum(1 for k in qc.data if k.operation.num_qubits == 2)
    return {"qubit": qc.num_qubits, "derinlik": qc.depth(), "iki_qubit_kapi": iki,
            "kapi_sayilari": {k: int(v) for k, v in qc.count_ops().items()}}


def gurultulu_simulasyon(sonuc: dict, shots: int = 2000, iki_qubit_siniri: int = 600) -> dict:
    """Gerçek Heron cihazının kayıtlı gürültü modeliyle (FakeMarrakesh vb.) Aer simülasyonu."""
    from qiskit_aer import AerSimulator
    from src.qaoa_qiskit import circuit_stats, fake_backend, transpile_for

    backend = fake_backend()
    isa = transpile_for(backend, qaoa_devresi(sonuc))
    st = circuit_stats(isa)
    if st["iki_qubit_kapi"] > iki_qubit_siniri:
        raise ValueError(f"Transpile sonrası {st['iki_qubit_kapi']} iki-qubit kapı > sınır "
                         f"{iki_qubit_siniri}; gürültülü simülasyon makineyi kilitleyebilir.")
    sim = AerSimulator.from_backend(backend, max_parallel_threads=1, max_parallel_shots=1)
    counts = sim.run(isa, shots=shots, seed_simulator=7).result().get_counts()
    return {"counts": counts, "backend": backend.name, "devre": st,
            "metrik": sayimlari_degerlendir(sonuc, counts)}


def ideal_sayimlar(sonuc: dict, shots: int = 4000, seed: int = 0) -> dict:
    """Gürültüsüz olasılıklardan örneklenmiş sayımlar (histogram için)."""
    prob = sonuc["prob"]
    P = probabilities(prob, np.r_[sonuc["gammas"], sonuc["betas"]])
    rng = np.random.default_rng(seed)
    orn = rng.choice(len(P), size=shots, p=P / P.sum())
    k, c = np.unique(orn, return_counts=True)
    return {_dizgi(int(a), prob.n): int(b) for a, b in zip(k, c)}


# ------------------------------------------------------- Tekrar istatistiği
def tekrar_ozeti(satirlar: list[dict]) -> list[dict]:
    """Aynı yöntem + aynı işlemcideki tekrarlar (≥2) için özet satırları üretir.

    P(opt) için: tekrarların ortalaması ± örneklem std ve tüm ölçümler birleştirilerek
    %95 Wilson güven aralığı (tezdeki src/stats.py ile aynı hesap).
    Satırlarda gizli alanlar beklenir: _k (optimum sayısı), _kg (geçerli sayısı), _n (ölçüm).
    """
    from src.stats import mean_std, wilson

    gruplar: dict[tuple, list[dict]] = {}
    for r in satirlar:
        if "_n" in r:
            anahtar = (r["Yöntem"], str(r["Kaynak"]).split(" · ")[0])
            gruplar.setdefault(anahtar, []).append(r)

    ozet = []
    for (yontem, kaynak), rs in gruplar.items():
        if len(rs) < 2:
            continue
        m_opt, s_opt = mean_std([r["P(opt)"] for r in rs])
        m_gec, s_gec = mean_std([r["P(geçerli)"] for r in rs])
        K = sum(r["_k"] for r in rs)
        N = sum(r["_n"] for r in rs)
        lo, hi = wilson(K, N)
        maliyetler = [r["En iyi maliyet"] for r in rs if r["En iyi maliyet"] == r["En iyi maliyet"]]
        kapilar = [r["2q kapı"] for r in rs if isinstance(r["2q kapı"], (int, float))]
        ozet.append({
            "Yöntem": f"▶ {yontem} ORTALAMA (n={len(rs)})", "Kaynak": kaynak,
            "P(opt)": m_opt, "P(geçerli)": m_gec,
            "En iyi maliyet": min(maliyetler) if maliyetler else float("nan"),
            "2q kapı": f"{sum(kapilar) / len(kapilar):.1f}" if kapilar else "-",
            "Not": (f"P(opt) std ±{s_opt:.4f} · birleşik {K}/{N} optimum · "
                    f"%95 GA [{lo:.4f}, {hi:.4f}] · optimumu bulan tekrar "
                    f"{sum(1 for r in rs if r['_k'] > 0)}/{len(rs)}"),
        })
    return ozet


# ------------------------------------------------------------ Otomatik kayıt
def kayit_dosyasi() -> Path:
    """Tüm ölçüm sonuçlarının biriktiği CSV (tez klasörü varsa results/ altında)."""
    kok = (TEZ_DIZINI / "results") if TEZ_DIZINI else (GUI_DIZINI / "kayitlar")
    kok.mkdir(parents=True, exist_ok=True)
    return kok / "gui_olcumler.csv"


def otomatik_kaydet(sonuc: dict, yontem: str, kaynak: str, m: dict, iki_q) -> Path:
    """Bir ölçüm sonucunu (QPU / gürültülü sim.) kayıt dosyasına SATIR OLARAK EKLER.
    Program kapansa bile sonuçlar kaybolmaz."""
    import csv
    from datetime import datetime
    from src.stats import wilson

    a = sonuc["ayarlar"]
    n = int(m["shots"])
    k = int(round(m["P_opt"] * n))
    lo, hi = wilson(k, n)
    satir = {
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "ornek": sonuc["inst"].name.replace("GUI-", ""),
        "seviye": a["seviye"], "yasak_bolge": a["yasak_bolge"], "kodlama": a["kodlama"],
        "M": a["M"] if a["kodlama"] == "budanmis" else "", "p": a["p"],
        "amac": a["amac"], "alpha": a["alpha"],
        "qubit": sonuc["ozet"]["qubit"], "etkilesim": sonuc["ozet"]["etkilesim"],
        "yontem": yontem, "kaynak": kaynak, "is_id": m.get("is_id", ""),
        "iki_qubit_kapi": iki_q if iki_q is not None else "",
        "shots": n, "optimum_sayisi": k, "P_opt": round(m["P_opt"], 6),
        "GA95_alt": round(lo, 6), "GA95_ust": round(hi, 6),
        "P_gecerli": round(m["P_gecerli"], 6),
        "en_iyi_maliyet": m.get("en_iyi_maliyet", ""),
        "klasik_optimum": sonuc["klasik"]["cost"],
        "optimum_korundu": sonuc["optimum_korundu"],
        "P_opt_ideal": round(sonuc["gecmis"][-1]["P_opt"], 6),
        "gammas": " ".join(f"{v:.5f}" for v in sonuc["gammas"]),
        "betas": " ".join(f"{v:.5f}" for v in sonuc["betas"]),
    }
    yol = kayit_dosyasi()
    yeni = not yol.exists()
    with open(yol, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satir))
        if yeni:
            w.writeheader()
        w.writerow(satir)
    return yol
