#!/usr/bin/env python
"""Figure 5 as ONE image: panels B, C and D drawn into one GridSpec.

Each panel module draws into an axes this script places and never moves, so C's bar chart
and D's growth facets stand on one baseline over one visible height instead of whatever
survived each panel's own legend. The inch-valued margins below are the only thing to tune.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.gridspec import GridSpec                                # noqa: E402

from figures.fig5 import panel_5b, panel_5c, panel_5d                   # noqa: E402
from figures.figure_style import FS, apply_style, save_figure           # noqa: E402
from figures.ggplot_theme import GG                                     # noqa: E402

apply_style()

OUT_STEM = Path(os.environ["FIG_STD_ROOT"]) / "FIGS/fig5" if (
    os.environ.get("FIG_STD_ROOT")) else _repo / "outputs_std_explore/FIGS/fig5"

FIG_W = 7.0

# Every margin and gap is an explicit size in inches, fitted to the furniture each panel
# draws outside its plot box (measured with Axes.get_tightbbox, not estimated). The gaps are
# spacer rows and columns of the grid itself, so each can be sized for what sits in it.
M_LEFT = 0.62     # panel C's "% of generated variants surviving" title and its tick labels
M_RIGHT = 1.42    # panel B's and panel D's legends, which share this column
M_TOP = 0.04      # nothing sits above panel B's box; this only keeps its border off the edge
M_BOTTOM = 0.41   # panel D's "Time (h)" and its x tick labels
# Panel B's x tick labels and title and panel D's facet strips, plus the standard band of
# clear white every composite in this set leaves between neighbouring panels.
H_GAP = 0.782 + GG["panel_gap_in"]
# Panel D's OD600 title and its y tick labels, plus that same clear band.
W_GAP_CD = 0.495 + GG["panel_gap_in"]

# Panel B is a 2x3 grid of UMAP sub-panels and the two UMAP axes span nearly equal data
# ranges, so its box is given twice the height a near-square sub-panel needs. Setting an
# equal aspect instead would shrink the box at draw time and break the alignment.
# Twice a SQUARE sub-panel: panel B is a 2x3 grid with no inner gaps, so its box height is
# two sub-panel heights and a square sub-panel means height = width.
ROW_H_B = 2 * ((7.0 - 0.62 - 1.42) / 3)
# One box height shared by C and D, which is the alignment this figure exists to get: the
# survival bars and the growth curves are read off the same vertical extent.
ROW_H_CD = 1.76
# Panel D draws its facet strips above its rectangle, so its block on the page is taller
# than that rectangle. Panel C is grown by the same amount, upwards from the shared
# baseline, so the two panels occupy one visible height. The panel supplies the number.
STRIP_H = panel_5d.strip_height_in()

# C and D sit side by side under the full-width panel B. C is only as wide as its five bar
# groups need; D takes every inch left over, because it holds two facets of growth curves.
W_C = 1.56
W_D = 7.0 - M_LEFT - M_RIGHT - W_GAP_CD - W_C

FIG_H = M_TOP + ROW_H_B + H_GAP + ROW_H_CD + M_BOTTOM

PANELS = [("B", panel_5b), ("C", panel_5c), ("D", panel_5d)]


def build():
    """Return (figure, {panel key: axes}, failed_panels)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    # Rows are [B, gap, D's strip band, C|D] and columns [C, gap, D], all sized in inches;
    # the spacer row and column carry every gap, so hspace/wspace stay 0. C spans the strip
    # band as well, which is how its plot box ends up as tall as D's whole block.
    gs = GridSpec(4, 3, figure=fig,
                  left=M_LEFT / FIG_W, right=1 - M_RIGHT / FIG_W,
                  bottom=M_BOTTOM / FIG_H, top=1 - M_TOP / FIG_H,
                  hspace=0, wspace=0,
                  height_ratios=[ROW_H_B, H_GAP - STRIP_H, STRIP_H, ROW_H_CD],
                  width_ratios=[W_C, W_GAP_CD, W_D])

    axes = {"B": fig.add_subplot(gs[0, :]),
            "C": fig.add_subplot(gs[2:, 0]),
            "D": fig.add_subplot(gs[3, 2])}

    failed = []
    for key, mod in PANELS:
        ax = axes[key]
        rect = ax.get_position().bounds
        try:
            mod.draw(ax)
        except Exception as exc:                                        # noqa: BLE001
            # A placeholder keeps the layout judgeable, but says so loudly: an unlabelled
            # grey box in a manuscript figure would read as a real result.
            failed.append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"PLACEHOLDER panel {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_axis_on()
            ax.set_facecolor("#F0F0F0")
            ax.text(0.5, 0.5, f"panel {key}\n(failed)", ha="center", va="center",
                    fontsize=FS["annot"], transform=ax.transAxes)
        # The one rule every panel module has to keep: it draws into this rectangle and
        # never moves it, which is what makes the boxes line up.
        assert ax.get_position().bounds == rect, f"panel {key} resized its axes"
    return fig, axes, failed


if __name__ == "__main__":
    fig, axes, failed = build()
    w, h = save_figure(fig, OUT_STEM, target_w_in=FIG_W)
    print(f"canvas {w} x {h} in -> {OUT_STEM}.png")
    for key, ax in axes.items():
        p = ax.get_position()
        print(f"  {key}  x0={p.x0 * w:6.3f}  y0={p.y0 * h:6.3f}  "
              f"w={p.width * w:6.3f}  h={p.height * h:6.3f} in")
    # The requirement this layout exists to meet: C's plot box is as tall as D's whole
    # block, strips included, both stand on one baseline, and all three panels start at the
    # same left edge.
    c, d = (axes[k].get_position() for k in ("C", "D"))
    print(f"  strip {STRIP_H:.3f} in -> visible height  C={c.height * h:6.3f}  "
          f"D={d.height * h + STRIP_H:6.3f} in")
    assert round(c.height * h, 4) == round(d.height * h + STRIP_H, 4)
    assert round(c.y0 * h, 4) == round(d.y0 * h, 4)
    assert round(axes["B"].get_position().x0 * w, 4) == round(c.x0 * w, 4)
    if failed:
        print("FAILED PANELS:", *failed, sep="\n  ")
