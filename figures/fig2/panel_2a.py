#!/usr/bin/env python
"""Panel 2a: toxic vs nontoxic share of each design library, as two 100%-stacked bars.

Draws into an axes the Figure 2 layout supplies and never moves or resizes it, so the plot
box stays where the layout put it and lines up with the other panels.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

from colors import NONTOXIC, TOXIC            # noqa: E402
from data_paths import splits_dir             # noqa: E402
from figures.figure_style import FS           # noqa: E402
from figures.ggplot_theme import below_axes, ggplot_legend, ggplot_panel   # noqa: E402

# Stored split CSVs for one seed; only the two label columns are parsed, never the 960
# embedding columns. Nothing is refit or re-predicted here.
SEED = 5132026
SPLITS = ["Train_bindcraft", "Test_bindcraft", "Train_metagenomic", "Test_metagenomic",
          "sentinel"]

# Train and test are pooled so each bar covers the whole library rather than one split.
# Sentinels sit outside both splits: counted here, never used to fit a model.
ORIGINS = [("bindcraft", "BindCraft"), ("metagenomic", "Metagenomic")]

BAR_W = 0.6

# NONTOXIC carries an alpha byte, so a bar painted with it renders lighter than its own hex.
# Flattening it over the white panel gives the single grey the nontoxic class shows in both
# Figure 2 panels -- panel 2b imports this rather than re-deriving a grey of its own.
_R, _G, _B, _A = to_rgba(NONTOXIC)
NONTOXIC_FLAT = to_hex([c * _A + (1 - _A) for c in (_R, _G, _B)])

# Legend keys: one class name and one key shape per class across the whole figure.
CLASSES = [("Nontoxic", NONTOXIC_FLAT), ("Toxic", TOXIC)]
KEY_MS = 3.5      # legend marker diameter in points; the plotted dots are far smaller

# Inches from the bottom of a plot box to the top of its legend. Shared by both Figure 2
# panels, and deep enough to clear the furniture either hangs below its box -- the deepest is
# panel 2b's tick row plus its "PC1 (46.5%)" axis title -- so the legends sit on one line.
LEGEND_DROP_IN = 0.42


def _counts():
    """Per library: (label, n_toxic, n_nontoxic) in the display order of ORIGINS.

    label==1 is the toxic class (depleted after induction in the pooled NGS assay).
    """
    d = splits_dir(SEED)
    df = pl.concat([pl.read_csv(f"{d}/{name}.csv", columns=["label", "source_class"])
                    for name in SPLITS])
    n = {(src, lab): cnt for src, lab, cnt
         in df.group_by(["source_class", "label"]).len().iter_rows()}
    return [(label, n.get((src, 1), 0), n.get((src, 0), 0)) for src, label in ORIGINS]


def class_handles(markersize=KEY_MS):
    """Round legend keys for Nontoxic then Toxic, so panels 2a and 2b label the same two
    classes with the same words, the same key shape and the same colours."""
    return [Line2D([], [], marker="o", linestyle="none", markersize=markersize,
                   color=colour, label=name) for name, colour in CLASSES]


def draw(ax):
    bars = _counts()
    xs = np.arange(len(bars))
    pct_toxic = np.array([100.0 * t / (t + nt) for _, t, nt in bars])
    pct_nontoxic = 100.0 - pct_toxic

    ax.bar(xs, pct_toxic, width=BAR_W, color=TOXIC, edgecolor="white", linewidth=0.8)
    ax.bar(xs, pct_nontoxic, bottom=pct_toxic, width=BAR_W, color=NONTOXIC,
           edgecolor="white", linewidth=0.8)

    for xi, (pt, pnt) in enumerate(zip(pct_toxic, pct_nontoxic)):
        # Only the value goes in the segment; the legend names which class it belongs to.
        ax.text(xi, pt / 2, f"{pt:.1f}%", ha="center", va="center_baseline", fontsize=FS["annot"])
        ax.text(xi, pt + pnt / 2, f"{pnt:.1f}%", ha="center", va="center_baseline",
                fontsize=FS["annot"])

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{label}\n(n={t + nt:,})" for label, t, nt in bars])
    ax.set_ylabel("Percent of library (%)", fontsize=FS["axis"])
    ax.set_yticks([0, 25, 50, 75, 100])
    # Bars sit flush on the axis: set_ylim alone is undone by the default 5% y margins.
    ax.set_ylim(0, 100)
    ax.margins(y=0)
    ax.set_xlim(-0.5 - BAR_W / 4, len(bars) - 0.5 + BAR_W / 4)
    # Only the horizontal rules; a vertical grid through two categories means nothing.
    ggplot_panel(ax, grid="y")
    # Open the box on the two sides nothing reaches: the bars stop at the 100% ceiling and
    # no bar extends past the outer category, so those two lines only close a box.
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # bbox_to_anchor places the legend below the box without resizing the axes.
    ggplot_legend(ax, handles=class_handles(), loc="upper center",
                  bbox_to_anchor=(0.5, below_axes(ax, LEGEND_DROP_IN)),
                  ncol=len(CLASSES), columnspacing=1.0)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    out = _repo / "outputs_std_explore/FIGS/panel_2a.png"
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
