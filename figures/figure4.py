#!/usr/bin/env python
"""Figure 4 as ONE image: all five panels drawn into one GridSpec.

Each panel module draws into an axes this script places and never moves, so the plot boxes
are the same size by construction instead of being whatever survived each panel's own
legend and colourbar. The inch-valued margins below are the only thing to tune.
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

from figures.fig4 import panel_a, panel_b, panel_c, panel_d, panel_e    # noqa: E402
from figures.figure_style import FS, apply_style, save_figure           # noqa: E402
from figures.ggplot_theme import GG                                     # noqa: E402

apply_style()

OUT_STEM = Path(os.environ["FIG_STD_ROOT"]) / "FIGS/fig4" if (
    os.environ.get("FIG_STD_ROOT")) else _repo / "outputs_std_explore/FIGS/fig4"
FIG_W = 7.0

# Every margin and gap is an explicit size in inches, fitted to the furniture each panel
# draws outside its plot box (measured with Axes.get_tightbbox, not estimated). The gaps are
# spacer rows and columns of the grid itself, so the two row gaps can differ: a single
# hspace would force the short C->D gap to match the tall B->C one and leave a blank band.
M_LEFT = 0.62     # the widest left-hand furniture, panel C's "OD600" and its tick labels
M_RIGHT = 0.64    # panel B's colourbar, its ticks and its rotated "Recall (%)" label
M_TOP = 0.08
M_BOTTOM = 0.57   # panel E's two-line category tick labels plus "Predicted group"

# Each gap is the furniture that lives inside it plus GAP of clear white, so the ink of one
# panel stands the same distance off the ink of the next as in every other figure here.
GAP = GG["panel_gap_in"]
W_GAP = 1.7633 + GAP     # panel A's five-entry legend, panel B's y tick labels and axis title
H_GAP_AC = 0.9133 + GAP  # panel B's 35-degree x tick labels plus panel C's strip titles
H_GAP_CD = 0.3800 + GAP  # panel C's x tick labels and its "Time (h)" title

# Panels A, C and D each carry a y axis title outside a plot box the layout fixes, so their
# titles start wherever their tick labels happen to end and the figure's left edge comes out
# ragged. After drawing, each title is pushed out to the leftmost of the three.
ALIGN_LEFT = ["A", "C", "D"]

# Panel C spans both columns, but its legend ("Nontoxic and natural") is wider than the
# right margin the colourbars need. Its plot box therefore stops this far short of the
# grid's right edge, and the legend fills that strip instead of it being a blank patch.
C_RIGHT = 0.94

COL_W = (FIG_W - M_LEFT - M_RIGHT - W_GAP) / 2

# Square plot boxes, so the two confusion matrices draw square cells here and in Figure 3.
# They fill whatever rectangle the layout hands them -- imshow uses aspect="auto", because an
# equal aspect rewrites the axes position at draw time and breaks the shared rectangle -- so
# the cell shape is decided here, not in the panel. The canvas height follows from the row.
ROW_H = COL_W
FIG_H = 3 * ROW_H + M_TOP + M_BOTTOM + H_GAP_AC + H_GAP_CD


PANELS = [("A", panel_a), ("B", panel_b), ("C", panel_c), ("D", panel_d), ("E", panel_e)]


def _ylabel_axes(fig, ax):
    """The axes carrying ``ax``'s y axis title -- itself, or an inset sub-axes holding it.

    An inset sub-axes is a child of its parent, not a figure-level axes, so the children
    are searched explicitly.
    """
    titled = [a for a in [ax, *ax.child_axes] if a.get_ylabel()]
    return min(titled, key=lambda a: a.get_window_extent().x0) if titled else None


def align_left_ink(fig, axes, keys):
    """Push each named panel's y axis title out until all of them start at the same x.

    Only the titles move: labelpad is measured in points away from the tick labels, so no
    plot box, tick or data mark is touched.
    """
    fig.canvas.draw()
    owners = {k: _ylabel_axes(fig, axes[k]) for k in keys}
    owners = {k: a for k, a in owners.items() if a is not None}
    left = {k: a.get_tightbbox(fig.canvas.get_renderer()).x0 for k, a in owners.items()}
    target = min(left.values())
    for k, a in owners.items():
        a.yaxis.labelpad += (left[k] - target) * 72.0 / fig.dpi
    return {k: v / fig.dpi for k, v in left.items()}


def build():
    """Return (figure, {letter: axes}, failed_panels)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    # Columns are [panel, gap, panel] and rows [panel, gap, panel, gap, panel], sized in
    # inches; wspace/hspace stay 0 because the spacer tracks carry all of the spacing.
    gs = GridSpec(5, 3, figure=fig,
                  left=M_LEFT / FIG_W, right=1 - M_RIGHT / FIG_W,
                  bottom=M_BOTTOM / FIG_H, top=1 - M_TOP / FIG_H,
                  wspace=0, hspace=0,
                  width_ratios=[COL_W, W_GAP, COL_W],
                  height_ratios=[ROW_H, H_GAP_AC, ROW_H, H_GAP_CD, ROW_H])

    # Row 2 is one axes across both columns, placed from the grid's own geometry rather than
    # as a spanning subplot so C_RIGHT can hold its legend back inside the canvas.
    span = gs[2, :].get_position(fig)
    axes = {"A": fig.add_subplot(gs[0, 0]), "B": fig.add_subplot(gs[0, 2]),
            "C": fig.add_axes([span.x0, span.y0, span.width - C_RIGHT / FIG_W, span.height]),
            "D": fig.add_subplot(gs[4, 0]), "E": fig.add_subplot(gs[4, 2])}

    failed = []
    for key, mod in PANELS:
        ax = axes[key]
        try:
            mod.draw(ax)
        except Exception as exc:                                        # noqa: BLE001
            # A placeholder keeps the layout judgeable, but says so loudly: an unlabelled
            # grey box in a manuscript figure would read as a real result.
            failed.append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"PLACEHOLDER panel {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#F0F0F0")
            ax.text(0.5, 0.5, f"panel {key}\n(failed)", ha="center", va="center",
                    fontsize=FS["annot"], transform=ax.transAxes)
    before = align_left_ink(fig, axes, ALIGN_LEFT)
    return fig, axes, failed, before


if __name__ == "__main__":
    fig, axes, failed, before = build()
    w, h = save_figure(fig, OUT_STEM, target_w_in=FIG_W)
    print(f"canvas {w} x {h} in -> {OUT_STEM}.png")
    fig.canvas.draw()
    for k in ALIGN_LEFT:
        a = _ylabel_axes(fig, axes[k])
        now = a.get_tightbbox(fig.canvas.get_renderer()).x0 / fig.dpi
        print(f"  {k}  leftmost ink {before[k]:.3f} -> {now:.3f} in")
    for key, ax in axes.items():
        p = ax.get_position()
        print(f"  {key}  x0={p.x0 * w:6.3f}  y0={p.y0 * h:6.3f}  "
              f"w={p.width * w:6.3f}  h={p.height * h:6.3f} in")
    # The point of the exercise: every single-column box identical, columns sharing an x.
    size = {k: (round(ax.get_position().width * w, 4),
                round(ax.get_position().height * h, 4)) for k, ax in axes.items()}
    assert size["A"] == size["B"] == size["D"] == size["E"], size
    if failed:
        print("FAILED PANELS:", *failed, sep="\n  ")
