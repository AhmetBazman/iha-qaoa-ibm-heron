"""Ağ çağrılarını arayüzü dondurmadan arka planda çalıştırmak için yardımcı."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

_aktif_gorevler: set = set()  # çalışırken çöp toplayıcıdan koru


class _Sinyaller(QObject):
    bitti = Signal(object)
    hata = Signal(str)


class _Gorev(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.sinyaller = _Sinyaller()

    def run(self) -> None:
        try:
            sonuc = self.fn(*self.args, **self.kwargs)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.sinyaller.hata.emit(f"{type(e).__name__}: {e}")
        else:
            self.sinyaller.bitti.emit(sonuc)


def arka_planda(fn, *args, bitti=None, hata=None, **kwargs) -> None:
    """fn(*args, **kwargs) çağrısını iş parçacığı havuzunda çalıştırır.

    bitti(sonuc) ve hata(mesaj) geri çağrıları ana (GUI) iş parçacığında çalışır.
    """
    g = _Gorev(fn, *args, **kwargs)
    g.setAutoDelete(False)
    if bitti:
        g.sinyaller.bitti.connect(bitti)
    if hata:
        g.sinyaller.hata.connect(hata)
    # Referansı geri çağrılar GUI iş parçacığında çalıştıktan sonra bırak
    g.sinyaller.bitti.connect(lambda *_: _aktif_gorevler.discard(g))
    g.sinyaller.hata.connect(lambda *_: _aktif_gorevler.discard(g))
    _aktif_gorevler.add(g)
    QThreadPool.globalInstance().start(g)
