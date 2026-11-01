#!/usr/bin/env python
"""Figure 3d: NatFilter 3-class confusion matrix on the held-out test set, into a given axes.

Fill is precision -- the share of each PREDICTED column -- from the stored crosstab of stage
03's canonical predictions, on the same fixed 0-100 scale panel C uses. Nothing is refitted
here, and the axes is never resized.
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

CSV = (_repo / "ToxSynFilterPipeline/outputs/natfilter_test_cm"
               "/nattest_cm_counts_canonical.csv")
# The stored table keys rows by the split's own lowercase source_class and columns by the
# predicted class name, so the two axes are indexed by different spellings of the same classes.
ACTUAL = ["bindcraft", "metagenomic", "uniref"]
PRED = ["BindCraft", "Metagenomic", "UniRef50"]
TICKS = ["BindCraft", "Metagenomic", "Uniref50"]
# Offsets in cell units, y down, set so the clear band between count and percentage is 5% of
# a cell height. A smaller cell spends more of itself on the same text, so a 3x3 needs more.
COUNT_DY, PCT_DY = -0.006, 0.187
# Fixed 0-100, matching panel C: both panels colour a cell by the share of its predicted
# column, so the same shade has to mean the same percentage in each.
FILL_LIMITS = (0.0, 100.0)
FILL_LABEL = "% Precision"
LABEL_PAD = 2.0


def draw(ax):
    t = pd.read_csv(CSV)
    counts = (t.pivot(index="actual", columns="predicted", values="count")
              .reindex(index=ACTUAL, columns=PRED).to_numpy().astype(int))
    totals = counts.sum(axis=0, keepdims=True)
    prec = np.divide(counts, totals, out=np.zeros(counts.shape, float),
                     where=totals != 0) * 100.0

    cmap = sns.cubehelix_palette(**NATURALNESS_CM_PALETTE, as_cmap=True)
    lo, hi = FILL_LIMITS
    span = hi - lo
    # aspect="auto" so the matrix fills whatever box the layout gave it: an "equal" aspect
    # would shrink the axes itself whenever that box is not square.
    im = ax.imshow(prec, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")

    for (i, j), v in np.ndenumerate(prec):
        r, g, b, _ = cmap((v - lo) / span if span else 0.0)
        # Same luminance rule as the plotnine renderer: white text on a dark cell.
        col = "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else "black"
        ax.text(j, i + COUNT_DY, f"{counts[i, j]:d}", ha="center", va="center",
                color=col, fontsize=FS["cell"])
        ax.text(j, i + PCT_DY, f"({v:.1f}%)", ha="center", va="center",
                color=col, fontsize=FS["annot"])

    # A confusion matrix is a tiled surface, not a ggplot panel, but its box and cell edges
    # take the theme border so this panel's outline reads the same as every other panel's.
    ggplot_panel(ax, grid="none")
    ax.set_xticks(range(len(PRED)), TICKS, rotation=35, ha="right", fontsize=FS["tick"])
    ax.set_yticks(range(len(ACTUAL)), TICKS, fontsize=FS["tick"])
    ax.set_xlabel("Predicted", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.set_ylabel("Actual", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.tick_params(length=0)

    # Cell outlines: a grid on minor ticks placed at the cell edges, drawn over the image.
    ax.set_xticks(np.arange(len(PRED) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(ACTUAL) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=GG["cell_border"], linewidth=GG["border_lw"])
    ax.tick_params(which="minor", length=0)
    ax.set_axisbelow(False)

    # Own inset axes rather than fig.colorbar(ax=...), which would shrink the panel box.
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cb = format_colorbar(ax.figure.colorbar(im, cax=cax), FILL_LABEL)
    cb.outline.set(edgecolor=GG["border"], linewidth=GG["border_lw"])
    # Reads downward, so it tracks the bar beside it instead of the panel to its right.
    cb.ax.yaxis.label.set_rotation(270)
    cb.ax.yaxis.labelpad = 12


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    out = _repo / "outputs_std_explore/FIGS/panel_3d.png"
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
