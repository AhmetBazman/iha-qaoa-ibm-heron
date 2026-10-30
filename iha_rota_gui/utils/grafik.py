"""Ölçüm sonuçları için histogram."""

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.patches import Patch

RENK_OPT = "#2d6a4f"
RENK_GECERLI = "#1f4e79"
RENK_GECERSIZ = "#b8c1cc"
RENK_HATA = "#e76f51"


def histogram_ciz(fig: Figure, sayimlar: dict | None, baslik: str = "",
                  beklenen: set[str] | None = None, gecerli: set[str] | None = None,
                  en_fazla: int = 16, alt_yazi: str = "") -> None:
    """Bit dizisi sayımlarını olasılık histogramı olarak çizer.

    * Yalnız `beklenen` verilirse (ör. Bell): beklenen diziler mavi, diğerleri turuncu.
    * `gecerli` de verilirse (QAOA): optimum yeşil, geçerli mavi, geçersiz gri.
    * Farklı dizi sayısı `en_fazla`'yı aşarsa en sık görülenler gösterilir.
    """
    fig.clear()
    ax = fig.add_subplot(111)
    if not sayimlar:
        ax.axis("off")
        ax.text(0.5, 0.5, "Henüz sonuç yok", ha="center", va="center",
                color="#6b7785", fontsize=11, transform=ax.transAxes)
        return

    toplam = sum(sayimlar.values())
    if len(sayimlar) > en_fazla:
        anahtarlar = sorted(sayimlar, key=sayimlar.get, reverse=True)[:en_fazla]
        kirpildi = True
    else:
        anahtarlar = sorted(sayimlar)
        kirpildi = False
    olasilik = [sayimlar[k] / toplam for k in anahtarlar]

    def renk(k):
        if gecerli is not None:
            if beklenen and k in beklenen:
                return RENK_OPT
            return RENK_GECERLI if k in gecerli else RENK_GECERSIZ
        return RENK_GECERLI if (beklenen is None or k in beklenen) else RENK_HATA

    x = range(len(anahtarlar))
    cubuklar = ax.bar(x, olasilik, color=[renk(k) for k in anahtarlar], width=0.65)
    for c, k in zip(cubuklar, anahtarlar):
        ax.annotate(f"{sayimlar[k]}", (c.get_x() + c.get_width() / 2, c.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)

    uzun = max(len(k) for k in anahtarlar)
    ax.set_xticks(list(x))
    ax.set_xticklabels(anahtarlar, rotation=90 if (uzun > 4 or len(anahtarlar) > 8) else 0,
                       fontsize=7 if uzun > 8 else 8, family="monospace")
    ax.set_ylabel("Olasılık")
    ax.set_ylim(0, max(olasilik) * 1.2)
    ax.grid(axis="y", color="#e3e8ee")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    bas = f"{baslik}  · " if baslik else ""
    bas += f"{toplam} ölçüm, {len(sayimlar)} farklı dizi"
    if kirpildi:
        bas += f" (en sık {en_fazla} gösteriliyor)"
    ax.set_title(bas, loc="left", fontsize=9)

    if gecerli is not None:
        ax.legend(handles=[Patch(color=RENK_OPT, label="optimum rota"),
                           Patch(color=RENK_GECERLI, label="geçerli çözüm"),
                           Patch(color=RENK_GECERSIZ, label="kısıt ihlali")],
                  fontsize=7, loc="upper right", frameon=False)
    if alt_yazi:
        fig.text(0.01, 0.01, alt_yazi, fontsize=8, color="#1d2733", ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
