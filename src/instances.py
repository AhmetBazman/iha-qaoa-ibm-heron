"""Veri okuma, alt örnek üretme ve statik tehdit bölgesi modeli.

Bu modül tezin "veri ve senaryo hazırlığı" adımını karşılar:
  * MDRP-P (ana kaynak): koordinat, talep ve İHA parametreleri
  * Darlan benchmark'ı: dairesel uçuşa yasak bölge şablonu (merkez + yarıçap)
  * UAV-TOP: ikincil doğrulama için takım oryantiring örnekleri

Birim varsayımları (tezde açıkça yazılmalı):
  * Koordinatlar km kabul edilir (MDRP-P hızı km/sa verildiği için).
  * Emax birimi veri setinde yazmıyor; varsayılan olarak Wh kabul edilir
    ve `emax_unit` parametresiyle değiştirilebilir ("Wh", "kWh", "kJ").
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Emax'ı kWh'e çevirmek için çarpanlar
_EMAX_TO_KWH = {"Wh": 1e-3, "kWh": 1.0, "kJ": 1.0 / 3600.0}


# --------------------------------------------------------------------------
# Veri yapıları
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DroneParams:
    """MDRP-P params.txt içindeki İHA parametreleri.

    Güç modeli (Dorling vd. 2017, doğrusal yaklaşım):
        P [kW] = alpha * (mass + yük) + beta
        Enerji [kWh] = P * mesafe / hız
    """
    Q: float = 3.0          # azami yük (kg)
    emax: float = 600.0     # azami batarya enerjisi (ham değer)
    emax_unit: str = "Wh"   # ham değerin birimi (varsayım!)
    alpha: float = 0.217    # kW/kg
    beta: float = 0.185     # kW
    v: float = 113.0        # km/sa
    mass: float = 1.5       # boş kütle (kg)

    @property
    def emax_kwh(self) -> float:
        return self.emax * _EMAX_TO_KWH[self.emax_unit]


@dataclass(frozen=True)
class ThreatZone:
    """Dairesel statik tehdit / uçuşa yasak bölge."""
    cx: float
    cy: float
    r: float


@dataclass
class Instance:
    """Bir rotalama örneği. İndeks 0 her zaman depodur.

    node_ids: veri setindeki orijinal düğüm numaraları (raporlama için)
    """
    name: str
    node_ids: list[int]
    coords: np.ndarray            # (n, 2)
    demand: np.ndarray            # (n,), demand[0] = 0
    params: DroneParams
    n_vehicles: int = 2
    threats: list[ThreatZone] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.node_ids)

    @property
    def customers(self) -> list[int]:
        return list(range(1, self.n))

    @property
    def dist(self) -> np.ndarray:
        d = self.coords[:, None, :] - self.coords[None, :, :]
        return np.sqrt((d ** 2).sum(-1))

    @property
    def threat_len(self) -> np.ndarray:
        """t[i, j] = i→j doğru parçasının tehdit bölgeleri içinde kalan uzunluğu."""
        n = self.n
        t = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    t[i, j] = sum(segment_inside_length(self.coords[i], self.coords[j], z)
                                  for z in self.threats)
        return t

    def label(self, i: int) -> str:
        return "D" if i == 0 else str(self.node_ids[i])

    def summary(self) -> str:
        return (f"{self.name}: {self.n} düğüm (depo + {self.n - 1} müşteri), "
                f"{self.n_vehicles} İHA, toplam talep {self.demand.sum():.2f} kg, "
                f"Q={self.params.Q} kg, Emax={self.params.emax_kwh:.3f} kWh "
                f"({self.params.emax:g} {self.params.emax_unit} varsayımı), "
                f"{len(self.threats)} tehdit bölgesi")


# --------------------------------------------------------------------------
# MDRP-P
# --------------------------------------------------------------------------
def load_params(path: str | Path = DATA_DIR / "mdrp" / "params.txt",
                emax_unit: str = "Wh") -> DroneParams:
    vals = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            vals[k] = float(v)
    return DroneParams(Q=vals["Q"], emax=vals["Emax"], emax_unit=emax_unit,
                       alpha=vals["alpha"], beta=vals["beta"], v=vals["v"],
                       mass=vals["mass"])


def load_mdrp(name: str = "MDRP-P-n21-k2", n_vehicles: int = 2,
              params: DroneParams | None = None) -> Instance:
    """MDRP-P örneğini okur. Şarj istasyonları (STATION) bu aşamada kullanılmaz."""
    path = DATA_DIR / "mdrp" / f"{name}.csv"
    params = params or load_params()
    ids, xy, dem = [], [], []
    with open(path, encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["TYPE"] == "STATION":
                continue
            ids.append(int(row["NODE_ID"]))
            xy.append((float(row["X"]), float(row["Y"])))
            dem.append(float(row["DEMAND"]))
    assert ids[0] == 0, "İlk satır depo olmalı"
    return Instance(name, ids, np.array(xy), np.array(dem), params, n_vehicles)


def subinstance(full: Instance, customer_ids: list[int], name: str | None = None) -> Instance:
    """Orijinal düğüm numaralarıyla (ör. [4, 8, 17, 18, 20]) alt örnek üretir."""
    idx = [0] + [full.node_ids.index(c) for c in customer_ids]
    return Instance(name or f"{full.name}-sub{'-'.join(map(str, customer_ids))}",
                    [full.node_ids[i] for i in idx], full.coords[idx].copy(),
                    full.demand[idx].copy(), full.params, full.n_vehicles,
                    list(full.threats))


def random_subinstances(full: Instance, n_customers: int, count: int,
                        seed: int = 2026) -> list[Instance]:
    """Sabit tohumla tekrar üretilebilir rastgele alt örnekler."""
    rng = random.Random(seed)
    pool = full.node_ids[1:]
    out, seen = [], set()
    while len(out) < count:
        pick = tuple(sorted(rng.sample(pool, n_customers)))
        if pick not in seen:
            seen.add(pick)
            out.append(subinstance(full, list(pick),
                                   f"{full.name}-c{n_customers}-s{seed}-{len(out)}"))
    return out


def with_threats(inst: Instance, zones: list[ThreatZone]) -> Instance:
    return replace(inst, threats=list(zones))


# --------------------------------------------------------------------------
# Darlan: dairesel uçuşa yasak bölge şablonu
# --------------------------------------------------------------------------
def load_darlan_zone(mat_name: str = "terrainStruct_c_70_40_nofly.mat") -> tuple[ThreatZone, tuple]:
    """Darlan senaryosundaki yasak bölgeyi ve alan sınırlarını döndürür."""
    from scipy.io import loadmat
    t = loadmat(DATA_DIR / "darlan" / mat_name, squeeze_me=True,
                struct_as_record=False)["terrainStruct"]
    if not hasattr(t, "nofly_c"):
        raise ValueError(f"{mat_name} uçuşa yasak bölge içermiyor")
    zone = ThreatZone(float(t.nofly_c[0]), float(t.nofly_c[1]), float(t.nofly_r))
    return zone, (float(t.xmin), float(t.xmax), float(t.ymin), float(t.ymax))


def scale_zone_to_instance(zone: ThreatZone, src_bbox: tuple, inst: Instance,
                           margin: float = 0.0) -> ThreatZone:
    """Darlan alanındaki bölgeyi, göreli konum ve büyüklüğü koruyarak örneğin
    koordinat kutusuna ölçekler (yarıçap için kısa kenar oranı kullanılır)."""
    sx0, sx1, sy0, sy1 = src_bbox
    x0, y0 = inst.coords.min(0) - margin
    x1, y1 = inst.coords.max(0) + margin
    fx = (zone.cx - sx0) / (sx1 - sx0)
    fy = (zone.cy - sy0) / (sy1 - sy0)
    fr = zone.r / min(sx1 - sx0, sy1 - sy0)
    return ThreatZone(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), fr * min(x1 - x0, y1 - y0))


def segment_inside_length(p, q, z: ThreatZone) -> float:
    """p→q doğru parçasının daire içinde kalan uzunluğu (analitik)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    f = p - np.array([z.cx, z.cy])
    a, b, c = d @ d, 2 * f @ d, f @ f - z.r ** 2
    if a == 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc <= 0:
        return 0.0
    s = math.sqrt(disc)
    t0, t1 = max(0.0, (-b - s) / (2 * a)), min(1.0, (-b + s) / (2 * a))
    return max(0.0, t1 - t0) * math.sqrt(a)


# --------------------------------------------------------------------------
# UAV-TOP (ikincil doğrulama; engeller dosyada yok, makaleden girilmeli)
# --------------------------------------------------------------------------
def load_uav_top(name: str = "Dataset_1") -> dict:
    lines = (DATA_DIR / "uav_top" / f"{name}.txt").read_text().split()
    head = dict(l.split(";") for l in lines[:3])
    nodes = [tuple(float(v) for v in l.split(";")) for l in lines[3:]]
    return {"n": int(head["n"]), "m": int(head["m"]), "tmax": float(head["tmax"]),
            "coords": np.array([n[:2] for n in nodes]),
            "reward": np.array([n[2] for n in nodes])}
