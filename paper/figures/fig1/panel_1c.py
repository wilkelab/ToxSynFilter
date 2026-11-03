"""Figure 1c: DESeq2 volcano of the T2 M1-vs-M2 contrast on the 7k BindCraft library.

Draws into an axes the Figure 1 layout supplies and never moves or resizes it, so the plot
box stays where the layout put it and lines up with the other panels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import REPO as _repo

from matplotlib.lines import Line2D                 # noqa: E402
from colors import ENRICHED, NONTOXIC, TOXIC        # noqa: E402
from figures.fig2.panel_2b import PT_AREA           # noqa: E402
from figures.figure_style import FS                 # noqa: E402
from figures.ggplot_theme import ggplot_legend, ggplot_panel   # noqa: E402

# Stored shrunken DESeq2 results. Read only -- DESeq2 is not re-run here. The metagenomic
# table is drawn to this same spec by figures/scripts/supp_volcano_meta.py.
RESULTS_CSV = _repo / "paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
RESULTS_CSV_META = _repo / "paper/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv"

# Significance call, matching plot_volcano() in
# R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426.R.
LFC_THRESHOLD = 1.0
PADJ_THRESHOLD = 0.05

# One adjusted p-value is exactly 0, so -log10 of it would be infinite. Points past Y_CAP
# are drawn at the cap as upward triangles instead of being clipped away.
Y_CAP = 70.0
Y_UPPER = Y_CAP + max(3.0, 0.06 * Y_CAP)   # room for the triangle tips

# The 13 BindCraft designs from this library that went into the monoculture growth panel
# (volcano_highlight_ids[["7k"]] in the R pipeline).
HIGHLIGHT_IDS = [
    "T06A0377", "T02A1985", "T08A0444",
    "T06A1103", "T08A0153", "T08A0122",
    "T08A0445", "T08A0152", "T03A0593",
    "T08A0263", "T04A0949", "T02A0195", "T04A0962",
]

# The 8 metagenomic accessions that went into the same growth panel
# (volcano_highlight_ids[["30k"]] in the R pipeline).
HIGHLIGHT_IDS_META = [
    "KLV09598.1_1", "EOJ97614.1_1", "EOJ57585.1_1",
    "AUJI01000018.16164061954_4", "KMV15954.1_8", "BAE46251.1_8",
    "EGG92674.1", "KMK52890.1",
]
HIGHLIGHT_FILL = "gold"   # no palette entry: this marks a sample set, not a sequence class

GUIDE_COLOR = "#7f7f7f"
CAP_COLOR = "#999999"
# Not-significant keeps the alpha byte of its palette hex, so its entry sets no alpha.
STATUS = [("Not significant", NONTOXIC, None),
          ("Depleted", TOXIC, 0.6),
          ("Enriched", ENRICHED, 0.6)]


def _table(results_csv=RESULTS_CSV):
    """DESeq2 rows with the significance call, the capped y value and the off-scale flag."""
    d = pd.read_csv(results_csv)
    d["ID"] = d["ID"].astype(str).str.strip()
    y = -np.log10(d["padj"].clip(lower=np.finfo(float).tiny))
    sig = np.where(d["padj"].isna(), "Not significant",
                   np.where((d["padj"] < PADJ_THRESHOLD) & (d["log2FoldChange"] >= LFC_THRESHOLD),
                            "Enriched",
                            np.where((d["padj"] < PADJ_THRESHOLD)
                                     & (d["log2FoldChange"] <= -LFC_THRESHOLD),
                                     "Depleted", "Not significant")))
    return d.assign(status=sig, off_scale=y.gt(Y_CAP), y=y.clip(upper=Y_CAP))


def draw(ax, results_csv=RESULTS_CSV, highlight_ids=HIGHLIGHT_IDS):
    d = _table(results_csv)

    for x in (-LFC_THRESHOLD, LFC_THRESHOLD):
        ax.axvline(x, linestyle="--", color=GUIDE_COLOR, linewidth=0.6)
    ax.axhline(-np.log10(PADJ_THRESHOLD), linestyle="--", color=GUIDE_COLOR, linewidth=0.6)
    ax.axhline(Y_CAP, linestyle=":", color=CAP_COLOR, linewidth=0.6)

    # Not-significant first so the grey points cannot bury the significant calls.
    # PT_AREA is panel 2b's marker area, imported so both figures' clouds read at one
    # scale; off-scale rows double it so their triangle tips stay visible.
    for label, color, alpha in STATUS:
        sub = d[d["status"] == label]
        for off, marker, size in ((False, "o", PT_AREA), (True, "^", PT_AREA * 2)):
            part = sub[sub["off_scale"] == off]
            ax.scatter(part["log2FoldChange"], part["y"], s=size, marker=marker,
                       color=color, alpha=alpha, linewidths=0, edgecolors="none")

    hl = d[d["ID"].isin(highlight_ids) & d["log2FoldChange"].notna() & d["y"].notna()]
    for off, marker, size in ((False, "o", 13.0), (True, "^", 16.0)):
        part = hl[hl["off_scale"] == off]
        ax.scatter(part["log2FoldChange"], part["y"], s=size, marker=marker,
                   facecolor=HIGHLIGHT_FILL, edgecolor="black", linewidths=0.5, zorder=3)

    ax.set_xlabel("log$_2$ fold change", fontsize=FS["axis"])
    ax.set_ylabel("$-$log$_{10}$ adjusted $p$", fontsize=FS["axis"])
    ax.set_ylim(0, Y_UPPER)
    ax.margins(y=0)
    ggplot_panel(ax)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=3, color=c, label=lab)
               for lab, c, _ in STATUS]
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=3,
                          markerfacecolor=HIGHLIGHT_FILL, markeredgecolor="black",
                          markeredgewidth=0.5, color="none",
                          label="Tested in\nmonoculture"))
    # Centred on the plot box rather than on the sparse top of the point cloud.
    ggplot_legend(ax, handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import (apply_style, save_figure, std_axes, std_size,
                                      std_stem)

    apply_style()
    stem = _repo / "outputs_std_explore/FIGS/panel_1c"
    fig = plt.figure(figsize=std_size() or (3.5, 2.5))
    # The axes is created on the rectangle it will be saved at, so the legend anchored to
    # it below lands where this render puts the plot box rather than where a default one
    # would have.
    ax = std_axes(fig, [0.18, 0.22, 0.42, 0.68])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    print(f"before {before}\nafter  {after}")
    assert np.allclose(before, after), "draw() resized the axes it was given"
    save_figure(fig, stem, target_w_in=fig.get_size_inches()[0])
    print(f"wrote {std_stem(stem)}.png")
