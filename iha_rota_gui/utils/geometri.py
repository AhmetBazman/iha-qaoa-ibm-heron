"""Geometri yardımcıları: mesafe matrisi ve kenar-tehdit kesişimi.

Bu modül yalnızca standart kütüphane kullanır; böylece Tab2'deki
QUBO/QAOA kodu da aynı fonksiyonları yeniden kullanabilir.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

Nokta = Tuple[float, float]


def oklid(p: Nokta, q: Nokta) -> float:
    """İki nokta arasındaki Öklid mesafesi (km)."""
    return math.hypot(p[0] - q[0], p[1] - q[1])


def mesafe_matrisi(noktalar: Sequence[Nokta]) -> List[List[float]]:
    """n x n simetrik Öklid mesafe matrisi."""
    n = len(noktalar)
    return [[oklid(noktalar[i], noktalar[j]) for j in range(n)] for i in range(n)]


def nokta_dairede_mi(p: Nokta, merkez: Nokta, yaricap: float) -> bool:
    return oklid(p, merkez) <= yaricap


def segment_daire_mesafesi(a: Nokta, b: Nokta, merkez: Nokta) -> float:
    """Daire merkezinin [a, b] doğru parçasına en kısa mesafesi."""
    ax, ay = a
    bx, by = b
    cx, cy = merkez
    dx, dy = bx - ax, by - ay
    uzunluk2 = dx * dx + dy * dy
    if uzunluk2 == 0.0:
        return oklid(a, merkez)
    t = ((cx - ax) * dx + (cy - ay) * dy) / uzunluk2
    t = max(0.0, min(1.0, t))
    en_yakin = (ax + t * dx, ay + t * dy)
    return oklid(en_yakin, merkez)


def kenar_tehdidi_kesiyor_mu(a: Nokta, b: Nokta, merkez: Nokta, yaricap: float) -> bool:
    """Doğru parçası dairesel tehdit bölgesine giriyor veya teğet geçiyor mu?"""
    return segment_daire_mesafesi(a, b, merkez) <= yaricap


def kenar_icindeki_uzunluk(a: Nokta, b: Nokta, merkez: Nokta, yaricap: float) -> float:
    """Doğru parçasının daire içinde kalan uzunluğu (km).

    Risk maliyetini kenar uzunluğuyla orantılı tanımlamak istenirse kullanılır.
    """
    ax, ay = a
    bx, by = b
    cx, cy = merkez
    dx, dy = bx - ax, by - ay
    fx, fy = ax - cx, ay - cy
    A = dx * dx + dy * dy
    if A == 0.0:
        return 0.0
    B = 2 * (fx * dx + fy * dy)
    C = fx * fx + fy * fy - yaricap * yaricap
    disk = B * B - 4 * A * C
    if disk <= 0:
        return 0.0
    kok = math.sqrt(disk)
    t1 = (-B - kok) / (2 * A)
    t2 = (-B + kok) / (2 * A)
    t_bas = max(0.0, t1)
    t_son = min(1.0, t2)
    if t_son <= t_bas:
        return 0.0
    return (t_son - t_bas) * math.sqrt(A)


def riskli_kenarlar(
    dugum_idleri: Sequence[int],
    noktalar: Sequence[Nokta],
    tehditler: Iterable[Tuple[Nokta, float]],
) -> List[dict]:
    """Tüm yönsüz kenarlar için tehdit kesişim bilgisini döndürür."""
    tehditler = list(tehditler)
    sonuc = []
    n = len(noktalar)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = noktalar[i], noktalar[j]
            ic_uzunluk = 0.0
            kesiyor = False
            for merkez, r in tehditler:
                if kenar_tehdidi_kesiyor_mu(a, b, merkez, r):
                    kesiyor = True
                    ic_uzunluk += kenar_icindeki_uzunluk(a, b, merkez, r)
            sonuc.append(
                {
                    "i": dugum_idleri[i],
                    "j": dugum_idleri[j],
                    "mesafe_km": oklid(a, b),
                    "tehdit_kesiyor": kesiyor,
                    "tehdit_ici_km": ic_uzunluk,
                }
            )
    return sonuc
