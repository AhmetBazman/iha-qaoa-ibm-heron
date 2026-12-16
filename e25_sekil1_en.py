"""Deney 25: Şekil 1'in (örnek ve iki çözüm: yalnız mesafe / tam model) İngilizce sürümü.

Makalenin Şekil 1'ini (docx içindeki word/media/image1.png, 1035 × 555 piksel, 300 dpi) üreten
betik depoda yoktur (görsel Matplotlib ile başka bir ortamda üretilmiş; docx içindeki adı
"fig1_instance_tr"). Aynı çizimin İngilizce başlıklı sürümü ("fig1_instance") eski İngilizce
taslakta (TEZ MAKALE/Makale_Taslak_v1.docx) gömülü durmaktadır. Bu betik görseli yeniden çizmez ve
piksellerine dokunmaz; yalnızca

  1. o görseli Makale_Taslak_v1.docx içinden bayt düzeyinde aynen çıkarır,
  2. güncel Türkçe görselle (Makale_Taslak_v8_TR.docx, word/media/image1.png) piksel piksel
     karşılaştırır ve farkın yalnız panel başlıklarının bulunduğu şeritte kaldığını doğrular
     (rota çizimleri, düğümler, tehdit bölgesi, renkler, boyut aynı),
  3. results/e25_sekil1_en.png olarak kaydeder.

Başlıklar:  "(a) Yalnız mesafe (148,8 km)" → "(a) Distance only (148.8 km)"
            "(b) Tam model (158,5 km)"     → "(b) Full model (158.5 km)"

Çıktılar: results/e25_sekil1_en.csv (karşılaştırma özeti) ve results/e25_sekil1_en.png.

Çalıştırma:  python e25_sekil1_en.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EN_DOCX = ROOT / "TEZ MAKALE" / "Makale_Taslak_v1.docx"
TR_DOCX = ROOT / "TEZ MAKALE" / "Makale_Taslak_v8_TR.docx"
EN_MD5 = "1d03c74d"          # v1 taslağındaki fig1_instance görselinin MD5 öneki
BASLIK_SERIDI = (0, 70)      # panel başlıklarının bulunduğu satır aralığı (piksel)


def main():
    tr = zipfile.ZipFile(TR_DOCX).read("word/media/image1.png")
    z = zipfile.ZipFile(EN_DOCX)
    en = None
    for n in z.namelist():
        if n.startswith("word/media/") and n.endswith(".png"):
            d = z.read(n)
            if hashlib.md5(d).hexdigest().startswith(EN_MD5):
                en = d
    assert en is not None, "fig1_instance görseli Makale_Taslak_v1.docx içinde bulunamadı"
    a, b = Image.open(io.BytesIO(tr)), Image.open(io.BytesIO(en))
    assert a.size == b.size == (1035, 555), (a.size, b.size)
    diff = np.array(ImageChops.difference(a.convert("RGB"), b.convert("RGB"))).sum(axis=2) > 0
    ys, xs = np.where(diff)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    assert BASLIK_SERIDI[0] <= bbox[1] and bbox[3] < BASLIK_SERIDI[1], bbox
    out = RESULTS / "e25_sekil1_en.png"
    out.write_bytes(en)
    row = {"kaynak": EN_DOCX.name, "md5_en": hashlib.md5(en).hexdigest(), "md5_tr": hashlib.md5(tr).hexdigest(),
           "boyut": f"{a.size[0]}x{a.size[1]}", "farkli_piksel": int(diff.sum()),
           "fark_kutusu_x0_y0_x1_y1": " ".join(map(str, bbox)),
           "baslik_seridi_disinda_farkli_piksel": int(diff[BASLIK_SERIDI[1]:].sum())}
    with open(RESULTS / "e25_sekil1_en.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    for k, v in row.items():
        print(f"{k}: {v}")
    print(out)


if __name__ == "__main__":
    main()
