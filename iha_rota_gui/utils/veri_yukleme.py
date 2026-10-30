"""CSV veri setinin okunması ve doğrulanması."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pandas as pd

ZORUNLU_SUTUNLAR = [
    "ornek",
    "dugum_id",
    "tip",
    "x_km",
    "y_km",
    "talep_kg",
    "tehdit_merkez_x",
    "tehdit_merkez_y",
    "tehdit_yaricap_km",
]

SAYISAL_SUTUNLAR = [
    "dugum_id",
    "x_km",
    "y_km",
    "talep_kg",
    "tehdit_merkez_x",
    "tehdit_merkez_y",
    "tehdit_yaricap_km",
]


@dataclass
class DogrulamaSonucu:
    df: pd.DataFrame | None
    hatalar: List[str] = field(default_factory=list)
    uyarilar: List[str] = field(default_factory=list)

    @property
    def gecerli(self) -> bool:
        return self.df is not None and not self.hatalar


def csv_oku(dosya) -> DogrulamaSonucu:
    """Yüklenen CSV dosyasını okur ve yapısını kontrol eder.

    `dosya` bir yol (str) veya Streamlit'in UploadedFile nesnesi olabilir.
    Ayraç otomatik algılanır (virgül veya noktalı virgül).
    """
    try:
        df = pd.read_csv(dosya, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as e:  # noqa: BLE001
        return DogrulamaSonucu(None, [f"Dosya okunamadı: {e}"])

    df.columns = [str(c).strip().lower() for c in df.columns]
    hatalar: List[str] = []
    uyarilar: List[str] = []

    eksik = [c for c in ZORUNLU_SUTUNLAR if c not in df.columns]
    if eksik:
        return DogrulamaSonucu(None, [f"Eksik sütun(lar): {', '.join(eksik)}"])

    df["ornek"] = df["ornek"].astype(str).str.strip()
    df["tip"] = df["tip"].astype(str).str.strip().str.upper()

    for c in SAYISAL_SUTUNLAR:
        # Türkçe ondalık virgülü de kabul et
        df[c] = pd.to_numeric(
            df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce"
        )
        if df[c].isna().any():
            hatalar.append(f"'{c}' sütununda sayıya çevrilemeyen değer var.")

    if hatalar:
        return DogrulamaSonucu(None, hatalar)

    df["dugum_id"] = df["dugum_id"].astype(int)

    gecersiz_tip = sorted(set(df["tip"]) - {"DEPO", "MUSTERI"})
    if gecersiz_tip:
        hatalar.append(f"Tanımsız 'tip' değeri: {', '.join(gecersiz_tip)} (DEPO/MUSTERI olmalı)")

    for ornek, grup in df.groupby("ornek", sort=False):
        depo_sayisi = (grup["tip"] == "DEPO").sum()
        if depo_sayisi != 1:
            hatalar.append(f"'{ornek}' örneğinde {depo_sayisi} depo var (tam 1 olmalı).")
        if grup["dugum_id"].duplicated().any():
            hatalar.append(f"'{ornek}' örneğinde tekrarlanan düğüm id'si var.")
        if (grup["tehdit_yaricap_km"] <= 0).any():
            uyarilar.append(f"'{ornek}' örneğinde sıfır veya negatif tehdit yarıçapı var.")
        if (grup["talep_kg"] < 0).any():
            hatalar.append(f"'{ornek}' örneğinde negatif talep var.")

    if hatalar:
        return DogrulamaSonucu(None, hatalar, uyarilar)
    return DogrulamaSonucu(df, [], uyarilar)


def ornek_listesi(df: pd.DataFrame) -> List[str]:
    """Dosyadaki örnek adlarını, dosyadaki sırasıyla döndürür."""
    return list(dict.fromkeys(df["ornek"].tolist()))


def ornek_sec(df: pd.DataFrame, ornek: str) -> pd.DataFrame:
    """Seçilen örneği depo başta olacak şekilde döndürür."""
    alt = df[df["ornek"] == ornek].copy()
    alt["_sira"] = (alt["tip"] != "DEPO").astype(int)
    alt = alt.sort_values(["_sira", "dugum_id"]).drop(columns="_sira")
    return alt.reset_index(drop=True)


def tehdit_bolgeleri(alt_df: pd.DataFrame) -> pd.DataFrame:
    """Bir örnekteki benzersiz tehdit bölgeleri.

    Mevcut veri yapısında tehdit bilgisi her satırda tekrarlandığı için
    benzersiz (merkez, yarıçap) üçlüleri alınır. İleride birden fazla
    tehdit bölgesi eklenirse aynı fonksiyon onları da ayırır.
    """
    t = alt_df[["tehdit_merkez_x", "tehdit_merkez_y", "tehdit_yaricap_km"]]
    return t.drop_duplicates().reset_index(drop=True)
