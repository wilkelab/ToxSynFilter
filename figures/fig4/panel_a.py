"""Figure 4a: UMAP of ESM-C embeddings, one colour per source dataset.

Draws into an axes supplied by the caller and never moves it, so the whole figure can
place every panel's plot box on one shared rectangle.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from colors import UMAP_DATASET_COLORS
from figures.figure_style import FS
from figures.ggplot_theme import ggplot_legend, ggplot_panel

COORDS = _repo / "ToxNatFilterPipeline/outputs/PCA_UMAP/umap_coords_cache.csv"

# Dataset values stored in the cache -> legend label, keyed by the embedding CSV each
# block of rows came from.
LABELS = {
    "GSAF_bindcraft":                "BindCraft",
    "boltzgen_joint_embeddings":     "Boltzgen",
    "rfdiffusion3_joint_embeddings": "RFDiffusion3",
    "GSAF_metagenomic":              "Metagenomic",
    "uniref50_sample_embeddings":    "Uniref50",
}

# The shared palette is keyed by the long names the rescue UMAP scripts use; rekey it to
# this panel's shortened labels so every entry keeps its colour.
_LONG = {"Metagenomic": "Metagenomically mined", "Uniref50": "Uniref50 (control)"}
COLORS = {lab: UMAP_DATASET_COLORS[_LONG.get(lab, lab)] for lab in LABELS.values()}

# Painted in descending dataset size, so a smaller cluster is never buried by a larger one
# sharing the same region -- the three designed sets overlap almost completely.
DRAW_ORDER = ["Uniref50", "Metagenomic", "BindCraft", "Boltzgen", "RFDiffusion3"]
LEGEND_ORDER = ["BindCraft", "Boltzgen", "RFDiffusion3", "Metagenomic", "Uniref50"]

POINT_S = 1.65     # marker area in pt^2; ~1.4 pt across at the panel's printed size
POINT_ALPHA = 0.3
PAD = 0.02         # blank margin around the point cloud, as a fraction of its extent
# A 128-row metagenomic island sits near UMAP2 = -7, far below everything else, and on its
# own it costs a quarter of the panel's height. The frame stops here instead; those 128 rows
# (0.14% of the cache, no designed sequence among them) are the only ones drawn off-frame.
Y_FLOOR = -4.0


def draw(ax):
    df = pd.read_csv(COORDS, usecols=["UMAP1", "UMAP2", "Dataset"])
    df["Dataset"] = df["Dataset"].map(LABELS)

    for label in DRAW_ORDER:
        sub = df[df["Dataset"] == label]
        ax.scatter(sub["UMAP1"], sub["UMAP2"], s=POINT_S, alpha=POINT_ALPHA,
                   color=COLORS[label], linewidths=0, edgecolors="none")

    ggplot_panel(ax)
    ax.set_xlabel("UMAP1", fontsize=FS["axis"])
    ax.set_ylabel("UMAP2", fontsize=FS["axis"], labelpad=2)

    # Frame the point cloud itself rather than matplotlib's autoscale, which leaves a wide
    # blank band on every side.
    for setlim, col, floor in ((ax.set_xlim, "UMAP1", None), (ax.set_ylim, "UMAP2", Y_FLOOR)):
        lo, hi = df[col].min(), df[col].max()
        pad = PAD * (hi - lo)
        setlim(lo - pad if floor is None else floor, hi + pad)
    # datalim, not the default box: equal scaling on both axes without the aspect machinery
    # rewriting the axes rectangle the caller placed. It widens the narrower axis to fill
    # the box, so the limits above are a floor.
    ax.set_aspect("equal", adjustable="datalim")
    # Whole-number ticks every 5 UMAP units; the automatic locator lands on 2.5 steps over
    # this range, and "12.5" is wide enough to set the whole figure's left margin.
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(5))

    # Opaque handles an order of magnitude larger than the plotted points, which are too
    # faint to read as a colour swatch.
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=3,
                      color=COLORS[lab], label=lab) for lab in LEGEND_ORDER]
    ggplot_legend(ax, handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  handlelength=1.0)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(3.5, 2.5))
    rect = [0.28, 0.30, 0.40, 0.56]
    ax = fig.add_axes(rect)
    before = ax.get_position().bounds
    draw(ax)
    out = _repo / "outputs_std_explore/F4/panel_a.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    after = ax.get_position().bounds
    print("before", before, "\nafter ", after)
    assert before == after, "draw() resized the axes it was given"
    print("xlim", ax.get_xlim(), "ylim", ax.get_ylim())
    print("wrote", out)
