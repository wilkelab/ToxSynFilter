#!/usr/bin/env python
"""Supplemental log2 fold-change densities, one panel per library, drawn to Figure 1's spec.

Same toxic/nontoxic rule and the same two DESeq2 tables the older R producer used, but the
plot box, typography and theme match the panels of Figure 1 so the supplementals sit with
them. Running this writes both panels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")                                                # noqa: E402
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.patches import Patch                                 # noqa: E402

from figures.figure_style import FS, apply_style, save_figure        # noqa: E402
from figures.ggplot_theme import GG, ggplot_legend, ggplot_panel     # noqa: E402

# One panel per library: the BindCraft 7k table and the metagenomic 30k table. The stems
# are the names the figure collector copies into figures/supplemental/.
PANELS = [("T2_M1_vs_M2_DESeq2_shrunken_7k.csv", "dist_log2FC_BC"),
          ("T2_M1_vs_M2_DESeq2_shrunken_30k.csv", "dist_log2FC_meta")]

# The labelling rule the assay uses: depleted after induction, at significance.
PADJ, LFC = 0.05, -1.0

# From the R producer, which predates the shared palette and is kept so the supplemental
# still reads as the same plot.
SERIES = [("toxic", "#D5414B"), ("nontoxic", "#595959")]

# Figure 1's panel width, so this sits beside 1b and 1c unscaled; three quarters of their
# height, which is shorter than a Figure 1 panel by design. Margins are unchanged, so the
# whitespace around the box is the same.
BOX_W, BOX_H = 1.868, 1.545
M_LEFT, M_BOTTOM, M_RIGHT, M_TOP = 0.60, 0.38, 0.10, 0.06
FIG_W = M_LEFT + BOX_W + M_RIGHT
FIG_H = M_BOTTOM + BOX_H + M_TOP

OUTLINE_LW = 0.9    # thinner than GG["data_line"]: the fill carries the shape here,
                    # so a heavy outline only thickens where the two classes overlap
GRID = 512          # points the density is evaluated on
PAD = 0.02          # x headroom beyond the data, as a fraction of its span


def _series(csv_name):
    """Each class's log2 fold changes for one library, in the legend order of SERIES."""
    d = pd.read_csv(_repo / "data" / csv_name, usecols=["log2FoldChange", "padj"]).dropna()
    toxic = (d["padj"] < PADJ) & (d["log2FoldChange"] < LFC)
    return {"toxic": d.loc[toxic, "log2FoldChange"].to_numpy(),
            "nontoxic": d.loc[~toxic, "log2FoldChange"].to_numpy()}


def draw(ax, csv_name=PANELS[0][0]):
    data = _series(csv_name)
    lo = min(v.min() for v in data.values())
    hi = max(v.max() for v in data.values())
    pad = PAD * (hi - lo)

    for name, color in SERIES:
        v = data[name]
        # Trimmed to each class's own range, matching geom_density(trim = TRUE); the y scale
        # is counts, so each density is weighted by how many sequences are in that class.
        xs = np.linspace(v.min(), v.max(), GRID)
        ys = gaussian_kde(v)(xs) * v.size
        ax.fill_between(xs, ys, color=color, alpha=0.5, linewidth=0)
        ax.plot(xs, ys, color=color, lw=OUTLINE_LW)

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(bottom=0)
    ax.margins(y=0)
    ax.set_xlabel("log$_2$ fold change", fontsize=FS["axis"])
    ax.set_ylabel("Density", fontsize=FS["axis"])
    ggplot_panel(ax)
    # Filled swatches, not line samples: each series is an area, and a line key would
    # advertise the outline rather than the fill that carries the shape.
    handles = [Patch(facecolor=c, alpha=0.5, edgecolor=c, linewidth=OUTLINE_LW,
                     label=n.capitalize()) for n, c in SERIES]
    ggplot_legend(ax, handles=handles, loc="upper left", borderaxespad=0.4)


def build(csv_name=PANELS[0][0]):
    apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([M_LEFT / FIG_W, M_BOTTOM / FIG_H, BOX_W / FIG_W, BOX_H / FIG_H])
    draw(ax, csv_name)
    return fig, ax


if __name__ == "__main__":
    for csv_name, stem in PANELS:
        fig, ax = build(csv_name)
        p = ax.get_position()
        w, h = p.width * FIG_W, p.height * FIG_H
        assert abs(w - BOX_W) < 1e-9 and abs(h - BOX_H) < 1e-9, (w, h)
        out = _repo / "figures/_renders" / stem
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"box {w:.3f} x {h:.3f} in (Figure 1 width, 0.75x its height)")
        print("saved", save_figure(fig, out, target_w_in=FIG_W), "in ->", out)
        plt.close(fig)
