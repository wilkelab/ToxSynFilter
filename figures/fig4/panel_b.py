#!/usr/bin/env python
"""Figure 4b: NatFilter 3-class confusion matrix on generated designs, drawn into a given axes.

Fill is recall -- the share of each TRUE generation method -- read from the stored
seed-averaged summary table; nothing is refitted here.
"""

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import seaborn as sns                                                # noqa: E402

from colors import NATURALNESS_CM_PALETTE                            # noqa: E402
from figures.figure_style import FS, format_colorbar                 # noqa: E402
from figures.ggplot_theme import GG, ggplot_panel                    # noqa: E402

CSV = (_repo / "ToxNatFilterPipeline/outputs/eval_natfilter_3class_on_generated"
               "/confusion_matrix_summary_canonical.csv")
ACTUAL = ["BindCraft", "RFdiffusion3", "BoltzGen"]
PRED = ["BindCraft", "Metagenomic", "UniRef50"]


def draw(ax):
    summ = pd.read_csv(CSV).set_index(["actual", "predicted"])
    counts = np.array([[int(round(summ.loc[(a, p), "mean_count"])) for p in PRED]
                       for a in ACTUAL])
    recall = np.array([[float(summ.loc[(a, p), "mean_recall_pct"]) for p in PRED]
                       for a in ACTUAL])

    cmap = sns.cubehelix_palette(**NATURALNESS_CM_PALETTE, as_cmap=True)
    lo, hi = recall.min(), recall.max()
    # aspect="auto" so the matrix fills whatever box the layout gave it: an "equal" aspect
    # would shrink the axes itself whenever that box is not square.
    im = ax.imshow(recall, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")

    span = hi - lo
    for i in range(len(ACTUAL)):
        for j in range(len(PRED)):
            r, g, b, _ = cmap((recall[i, j] - lo) / span if span else 0.0)
            # Same luminance rule as the plotnine renderer: white text on a dark cell.
            col = "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else "black"
            ax.text(j, i - 0.085, f"{counts[i, j]}", ha="center", va="center",
                    color=col, fontsize=FS["cell"])
            ax.text(j, i + 0.110, f"{recall[i, j]:.1f}%", ha="center", va="center",
                    color=col, fontsize=FS["annot"])

    ax.set_xticks(range(len(PRED)), PRED, rotation=35, ha="right")
    ax.set_yticks(range(len(ACTUAL)), ACTUAL)
    ax.set_xlabel("Predicted naturalness class", fontsize=FS["axis"])
    ax.set_ylabel("Actual (generation method)", fontsize=FS["axis"], labelpad=1)
    # A confusion matrix is a tiled surface, not a ggplot panel, but its box and cell edges
    # take the theme border so this panel's outline reads the same as every other panel's.
    ggplot_panel(ax, grid="none")
    ax.tick_params(length=0)

    # Cell outlines: a grid on minor ticks placed at the cell edges, drawn over the image.
    ax.set_xticks(np.arange(len(PRED) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(ACTUAL) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=GG["cell_border"], linewidth=GG["border_lw"])
    ax.tick_params(which="minor", length=0)
    ax.set_axisbelow(False)

    # Own inset axes rather than fig.colorbar(ax=...), which would shrink the panel box.
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cb = format_colorbar(ax.figure.colorbar(im, cax=cax), "Recall (%)")
    cb.outline.set(edgecolor=GG["border"], linewidth=GG["border_lw"])
    # Reads downward, so it tracks the bar beside it instead of the panel to its right.
    cb.ax.yaxis.label.set_rotation(270)
    cb.ax.yaxis.labelpad = 12
    _pin_xlabel(ax)


def _pin_xlabel(ax, pad_pt=3.0):
    """Park the x axis title just under the rotated tick labels.

    Matplotlib leaves the default gap below the whole rotated-label block, which on a 35
    degree label is most of its height; pinning the title closes that band.
    """
    fig = ax.figure
    fig.canvas.draw()
    box = ax.get_window_extent()
    low = min((t.get_window_extent(fig.canvas.get_renderer()).y0
               for t in ax.get_xticklabels() if t.get_text()), default=box.y0)
    drop = (box.y0 - low + pad_pt * fig.dpi / 72.0) / box.height
    ax.xaxis.set_label_coords(0.5, -drop)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    out = _repo / "outputs_std_explore/F4/panel_b.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(3.5, 2.5))
    rect = [0.28, 0.30, 0.40, 0.56]
    ax = fig.add_axes(rect)
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    print("before", before, "\nafter ", after)
    assert np.allclose(before, after), "draw() resized the axes"
    fig.savefig(out, dpi=600)
    print(out)
