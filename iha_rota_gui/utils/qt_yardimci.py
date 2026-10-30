"""Qt arayüzü için küçük yardımcılar."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout


def tabloyu_doldur(tablo: QTableWidget, df: pd.DataFrame, satir_basliklari=None,
                   ondalik: int = 2) -> None:
    """DataFrame içeriğini salt okunur bir QTableWidget'a yazar."""
    tablo.clear()
    tablo.setRowCount(len(df))
    tablo.setColumnCount(len(df.columns))
    tablo.setHorizontalHeaderLabels([str(c) for c in df.columns])
    if satir_basliklari is not None:
        tablo.setVerticalHeaderLabels([str(s) for s in satir_basliklari])
        tablo.verticalHeader().setVisible(True)
    else:
        tablo.verticalHeader().setVisible(False)

    for i, satir in enumerate(df.itertuples(index=False)):
        for j, deger in enumerate(satir):
            if isinstance(deger, (bool, np.bool_)):
                metin = "Evet" if deger else "Hayır"
            elif isinstance(deger, float):
                metin = f"{deger:.{ondalik}f}"
            else:
                metin = str(deger)
            hucre = QTableWidgetItem(metin)
            hucre.setFlags(hucre.flags() & ~Qt.ItemIsEditable)
            hucre.setTextAlignment(Qt.AlignCenter)
            if metin == "Evet":
                hucre.setForeground(QColor("#d62828"))
            tablo.setItem(i, j, hucre)
    tablo.resizeColumnsToContents()


class MetrikKarti(QFrame):
    """Başlık + büyük değer gösteren küçük kart."""

    def __init__(self, baslik: str, parent=None):
        super().__init__(parent)
        self.setObjectName("metrikKarti")
        duzen = QVBoxLayout(self)
        duzen.setContentsMargins(12, 8, 12, 8)
        duzen.setSpacing(2)
        self._baslik = QLabel(baslik)
        self._baslik.setObjectName("metrikBaslik")
        self._deger = QLabel("–")
        self._deger.setObjectName("metrikDeger")
        duzen.addWidget(self._baslik)
        duzen.addWidget(self._deger)

    def deger(self, metin: str) -> None:
        self._deger.setText(metin)
