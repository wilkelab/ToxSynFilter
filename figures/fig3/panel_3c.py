#!/usr/bin/env python
"""Panel 3c: the BindCraft-head ToxFilter's calls against the measured labels, as a 2x2 heatmap.

Draws into an axes the Figure 3 layout supplies and never moves or resizes it, so the plot
box stays exactly where the layout put it and lines up with the other panels.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import matplotlib.pyplot as plt                       # noqa: E402
from colors import TOX_CM_CMAP                         # noqa: E402
from figures.figure_style import FS, format_colorbar   # noqa: E402
from figures.ggplot_theme import GG, ggplot_panel      # noqa: E402

# Stored per-sequence predictions of every ToxFilter head on every split, seed 5132030.
# Read only -- nothing is refit here.
TOX_CSV = _repo / ("ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/"
                   "outputs_01b_crosscheck_toxfilters/crosscheck_predictions.csv")

# Cell colour is the percentage of its predicted column on a fixed 0-100 scale, so a shade
# means the same thing here, in panel D and in the CAR-T ToxFilter matrix.
FILL_LIMITS = (0.0, 100.0)
FILL_LABEL = "% Precision"
ROWS = ["Toxic", "Nontoxic"]   # top row first
COLS = ["Toxic", "Nontoxic"]   # left column first
LABEL_PAD = 2.0


def _counts():
    """2x2 counts in display order: rows [toxic, nontoxic], cols [toxic, nontoxic].

    Keeps the BindCraft-trained head scored on the BindCraft split, where label 1 and
    prediction 1 both mean toxic.
    """
    d = pd.read_csv(TOX_CSV)
    sub = d[(d["model"] == "BC") & (d["split"] == "Bindcraft")]
    cm = pd.crosstab(sub["label"], sub["prediction"]).reindex(
        index=[1, 0], columns=[1, 0], fill_value=0)
    return cm.to_numpy().astype(int)


def draw(ax):
    counts = _counts()
    totals = counts.sum(axis=0, keepdims=True)
    pct = np.divide(counts, totals, out=np.zeros(counts.shape, float),
                    where=totals != 0) * 100.0
    cmap = plt.get_cmap(TOX_CM_CMAP)
    lo, hi = FILL_LIMITS

    # aspect="auto" lets the matrix fill the rectangle the layout handed us. An equal aspect
    # would shrink the axes box at draw time, which is what knocks the panels out of line.
    im = ax.imshow(pct, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")

    for (i, j), v in np.ndenumerate(pct):
        r, g, b, _ = cmap((v - lo) / (hi - lo))
        ink = "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "black"
        # Offsets in cell units, y down, set so the clear band between count and percentage
        # is 5% of a cell height, as in the plotnine confusion matrices.
        ax.text(j, i - 0.0625, f"{counts[i, j]:d}", ha="center", va="center",
                color=ink, fontsize=FS["cell"])
        ax.text(j, i + 0.0825, f"({v:.1f}%)", ha="center", va="center",
                color=ink, fontsize=FS["cell"])

    # A confusion matrix is a tiled surface, not a ggplot panel, but its box and cell edges
    # take the theme border so this panel's outline reads the same as every other panel's.
    ggplot_panel(ax, grid="none")
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COLS, fontsize=FS["tick"])
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels(ROWS, fontsize=FS["tick"])
    ax.set_xlabel("Predicted", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.set_ylabel("Actual", fontsize=FS["axis"], labelpad=LABEL_PAD)
    ax.tick_params(length=0)

    # Cell outlines: a grid on minor ticks placed at the cell edges, drawn over the image.
    ax.set_xticks(np.arange(len(COLS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=GG["cell_border"], linewidth=GG["border_lw"])
    ax.tick_params(which="minor", length=0)
    ax.set_axisbelow(False)

    # Its own axes to the right of ax: fig.colorbar(..., ax=ax) would take the space out of ax.
    cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
    cb = format_colorbar(ax.figure.colorbar(im, cax=cax), FILL_LABEL)
    cb.outline.set(edgecolor=GG["border"], linewidth=GG["border_lw"])
    # Reads downward, so it tracks the bar beside it instead of the panel to its right.
    cb.ax.yaxis.label.set_rotation(270)
    cb.ax.yaxis.labelpad = 12


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    from figures.figure_style import apply_style

    apply_style()
    out = _repo / "outputs_std_explore/FIGS/panel_3c.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    rect = [0.28, 0.30, 0.40, 0.56]
    fig = plt.figure(figsize=(3.5, 2.5))
    ax = fig.add_axes(rect)
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    print(f"before {before}\nafter  {after}")
    assert np.allclose(before, after), "draw() resized the axes it was given"
    fig.savefig(out, dpi=600)
    print(f"wrote {out}")
