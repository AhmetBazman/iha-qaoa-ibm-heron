"""Örnek ve rota çizimleri (tez şekilleri ve ileride GUI için)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from .instances import Instance

ROUTE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # sabit sıra, döngü yok
INK, MUTED, GRID = "#2b2b2a", "#6f6e69", "#d9d8d2"


def draw(ax, inst: Instance, orders=(), title: str = ""):
    for z in inst.threats:
        ax.add_patch(Circle((z.cx, z.cy), z.r, facecolor="#e9e8e3", edgecolor=MUTED,
                            hatch="///", lw=1, zorder=1, label="Tehdit bölgesi"))
    for k, order in enumerate(orders):
        seq = [0, *order, 0]
        xy = inst.coords[seq]
        ax.plot(xy[:, 0], xy[:, 1], "-", lw=2, color=ROUTE_COLORS[k % 4], zorder=2,
                label=f"İHA{k + 1}")
    ax.scatter(*inst.coords[1:].T, s=60, color="white", edgecolor=INK, lw=1.2, zorder=3)
    ax.scatter(*inst.coords[0], s=110, marker="s", color=INK, zorder=3, label="Depo")
    for i in range(1, inst.n):
        x, y = inst.coords[i]
        ax.annotate(f"{inst.label(i)} ({inst.demand[i]:.2f})", (x, y), xytext=(5, 5),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4,
              frameon=False)


def save_panels(inst: Instance, panels: list[tuple[str, list]], path, cols: int = 3):
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    for ax, (title, orders) in zip(axes.flat, panels):
        draw(ax, inst, orders, title)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
