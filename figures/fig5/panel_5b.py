#!/usr/bin/env python
"""Panel 5b: the MPNN sampling-temperature rescue ladder on the UMAP, as a 2x3 grid.

Draws into the axes the Figure 5 layout supplies and never moves or resizes it: the parent
axes is only a rectangle, tiled by one inset sub-axes per temperature.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np                                     # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402

from data_paths import RESCUE_UMAP_CACHE               # noqa: E402
from figures.figure_style import FS                    # noqa: E402
from figures.ggplot_theme import ggplot_legend, ggplot_panel  # noqa: E402

# UMAP coordinates stored by the rescue pipeline's combine step. Read only -- no UMAP is
# fitted here, so every render of this panel lands on the same embedding.
CACHE = RESCUE_UMAP_CACHE

# Background datasets collapsed into the two groups the sub-panels show, in legend order.
GROUPS = {"Designed": ["BindCraft", "Boltzgen", "RFDiffusion3"],
          "Natural": ["Metagenomically mined", "Uniref50 (control)"]}
# Painted first = bottom layer, so the 50k-point natural cloud cannot bury the designed one.
BG_DRAW_ORDER = ["Natural", "Designed"]

# (group label as stored in the cache, sub-panel label); list order fills the grid row by row.
# The cache also holds a T=100 run with no fixed interface residues, which this panel omits.
BINS = [("T=0.3", "T=0.3"), ("T=0.5", "T=0.5"), ("T=0.7", "T=0.7"),
        ("T=1.0", "T=1.0"), ("T=10.0", "T=10"), ("T=100.0", "T=100")]
PARENT_GROUP = "parent (control)"
PARENT_LABEL = "Parent Sequences"

# The "damped" palette of 07b_plot_temp_panels_umap_grouped.py, which is the shipped
# Figure 5b: viridis for the four low temperatures, then two hand-picked warmer steps.
TEMP_COLORS = ["#440154", "#414487", "#2a788e", "#22a884", "#4FA32F", "#B8960C"]
# Desaturated siblings of colors.UMAP_GROUP_DESIGNED / UMAP_GROUP_NATURAL: the backdrop
# carries the temperature points on top of it and has to stay readable underneath them.
GROUP_COLORS = {"Designed": "#ECD1F6", "Natural": "#C1EDCC"}

NROW, NCOL = 2, 3
BG_SUBSAMPLE = 12000      # cap per source dataset, so UniRef50 cannot swamp the backdrop
BG_SIZE, FG_SIZE, PARENT_SIZE = 1.5, 9, 120     # marker areas, points^2
FG_ALPHA = 0.90
PARENT_FILL, PARENT_EDGE, PARENT_LW = "white", "black", 0.6
XTICKS, YTICKS = [0, 5, 10], [-5, 0, 5, 10]
PAD_FRAC = 0.04           # data-range padding on the x/y limits every sub-panel shares
LABEL_XY = (0.045, 0.955)  # axes-fraction anchor of the "T=0.3" corner label
# The shared axis labels sit outside the outer sub-axes, so they clear a row of tick text.
LABEL_PAD = FS["tick"] + 10


def _load():
    """Background cloud with per-dataset keep indices, per-temperature variants, parents."""
    z = np.load(CACHE, allow_pickle=True)
    bg = z["bg_emb"]
    bg_ds = np.array([str(x) for x in z["bg_groups"].tolist()])
    m = z["m_emb"]
    mg = np.array([str(x) for x in z["mgroups"].tolist()])

    # One fixed-seed draw per source dataset, so the backdrop is identical on every render.
    rng = np.random.default_rng(0)
    keep = {}
    for names in GROUPS.values():
        for name in names:
            idx = np.where(bg_ds == name)[0]
            keep[name] = (rng.choice(idx, BG_SUBSAMPLE, replace=False)
                          if len(idx) > BG_SUBSAMPLE else idx)

    bins = {key: m[mg == key] for key, _label in BINS}
    # Both parent binders' variants are pooled into every sub-panel, so the stars are just
    # the two parent sequences themselves.
    return bg, keep, bins, m[mg == PARENT_GROUP]


def draw(ax):
    bg, keep, bins, parents = _load()
    pad = PAD_FRAC * (bg.max(axis=0) - bg.min(axis=0))
    lo, hi = bg.min(axis=0) - pad, bg.max(axis=0) + pad

    # The parent axes is a frameless rectangle that carries only the shared axis labels.
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("UMAP-1", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.set_ylabel("UMAP-2", fontsize=FS["axis"], labelpad=LABEL_PAD)

    w, h = 1.0 / NCOL, 1.0 / NROW
    for i, ((key, label), color) in enumerate(zip(BINS, TEMP_COLORS)):
        row, col = divmod(i, NCOL)
        # Flush tiling: the sub-axes fill the parent rectangle with no gaps, so a sub-panel's
        # shape follows the box the layout handed us and not anything drawn inside it.
        sub = ax.inset_axes([col * w, 1.0 - (row + 1) * h, w, h])

        # Call order is the stacking order: backdrop, then this temperature, then the parents.
        for gname in BG_DRAW_ORDER:
            for name in GROUPS[gname]:
                pts = bg[keep[name]]
                sub.scatter(pts[:, 0], pts[:, 1], s=BG_SIZE, color=GROUP_COLORS[gname],
                            linewidths=0, rasterized=True)
        pts = bins[key]
        sub.scatter(pts[:, 0], pts[:, 1], s=FG_SIZE, color=color, alpha=FG_ALPHA,
                    linewidths=0, rasterized=True)
        sub.scatter(parents[:, 0], parents[:, 1], s=PARENT_SIZE, marker="*",
                    color=PARENT_FILL, edgecolors=PARENT_EDGE, linewidths=PARENT_LW)

        ggplot_panel(sub)
        sub.set_xlim(lo[0], hi[0])
        sub.set_ylim(lo[1], hi[1])
        sub.set_xticks(XTICKS)
        sub.set_yticks(YTICKS)
        # Only the grid's outer edges carry tick labels: on an inner edge the two neighbours'
        # labels would land on top of each other.
        sub.tick_params(labelbottom=(row == NROW - 1), labelleft=(col == 0))
        sub.text(*LABEL_XY, label, transform=sub.transAxes, fontsize=FS["tick"],
                 va="top", ha="left",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.6))

    _legends(ax, parents)


def _legends(ax, parents):
    """Group and Temperature blocks, pinned to the top and bottom of the right margin."""
    kw = dict(marker="o", linestyle="none", markersize=6, markeredgewidth=0.5)
    group = [Line2D([], [], markerfacecolor=GROUP_COLORS[g], markeredgecolor="black",
                    label=g, **kw) for g in GROUPS]
    group.append(Line2D([], [], marker="*", linestyle="none", markersize=9,
                        markerfacecolor=PARENT_FILL, markeredgecolor=PARENT_EDGE,
                        markeredgewidth=PARENT_LW, label=PARENT_LABEL))
    temp = [Line2D([], [], markerfacecolor=c, markeredgecolor="black", label=lab, **kw)
            for (_key, lab), c in zip(BINS, TEMP_COLORS)]

    common = dict(handletextpad=0.3, labelspacing=0.35, handlelength=1.0,
                  alignment="left")
    # bbox_to_anchor keeps both blocks outside the plot box without resizing it. They meet at
    # the box mid-line and grow outwards from it, so the two can never collide whatever
    # height the layout gives the panel.
    first = ggplot_legend(ax, handles=group, title="Group", loc="lower left",
                          bbox_to_anchor=(1.02, 0.52), **common)
    ax.add_artist(first)        # a second ax.legend() would otherwise replace this one
    ggplot_legend(ax, handles=temp, title="Temperature", loc="upper left",
                  bbox_to_anchor=(1.02, 0.48), **common)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style, save_figure, std_axes, std_size, std_stem

    apply_style()
    # std_axes puts the axes on FIG_STD_PANEL before anything draws, so a standalone render
    # lands on the same rectangle the Figure 5 layout hands this panel and the legends are
    # anchored to that rectangle instead of to one this block picked.
    fig = plt.figure(figsize=std_size() or (7.0, 3.6))
    ax = std_axes(fig, [0.09, 0.14, 0.64, 0.82])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    assert np.allclose(before, after), "draw() resized the axes it was given"
    out = _repo / "outputs_std_explore/FIGS/panel_5b"
    w, h = save_figure(fig, out, target_w_in=fig.get_size_inches()[0])
    print(f"wrote {std_stem(out)}.png  canvas {w} x {h} in")
