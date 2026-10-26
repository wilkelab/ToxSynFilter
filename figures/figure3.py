#!/usr/bin/env python
"""Figure 3 as ONE image: panels b, c, d and e placed on one canvas.

Every panel draws into an axes this script places and never moves, so the four plot boxes are
one identical square by construction rather than whatever survived each panel's own legend and
colourbar. The bottom gutter is one panel's furniture plus the shared inter-panel gap plus the
next panel's furniture. The top row instead pins panel C so its colourbar title finishes level
with panel E's right edge: C carries far less furniture than E does, so giving it the standard
gap too would park it mid-canvas and leave the whole top-right corner white.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

from figures.fig3 import panel_3b, panel_3c, panel_3d, panel_3e        # noqa: E402
from figures.figure_style import FS, apply_style, save_figure           # noqa: E402
from figures.ggplot_theme import GG                                     # noqa: E402

apply_style()

OUT_STEM = _repo / "outputs_std_explore/FIGS/fig3"

# The four plot boxes are one identical square and that square is the fixed point. Every
# other number is derived from the ink a panel draws outside its box and from the clear white
# a composite leaves between two neighbouring panels.
BOX_IN = 1.845          # 1107 px a side at 600 dpi
FIG_W = 7.00            # the placed width shared by every figure in the set
GAP = GG["panel_gap_in"]

# Furniture, in inches off the 600-dpi render: only the sides that decide a gutter are named.
FB_RIGHT, FB_BOTTOM = 0.007, 0.295    # B: its own right border; x tick labels plus "Recall"
FC_LEFT, FC_BOTTOM = 0.648, 0.257     # C: "Actual" plus tick labels; labels plus "Predicted"
FC_RIGHT = 0.646                      # C: colourbar, its labels and the rotated "% Precision"
FD_LEFT, FD_RIGHT = 0.928, 0.646      # D: the same two stacks, and its is the widest left side
FD_TOP = 0.0                          # D: its image runs to the box edge, so nothing above it
FE_LEFT, FE_RIGHT = 0.990, 0.007      # E: two-line stage tick labels and their tick stubs
FE_TOP = 0.008                        # E: the top of its base-rate label

# A side gutter is furniture + GAP + furniture unless pinned; the row gap takes whichever
# column needs more.
W_GAP = FD_RIGHT + GAP + FE_LEFT      # bottom row: D's colourbar against E's stage labels
C_GAP = W_GAP + FE_RIGHT - FC_RIGHT   # top row: C's colourbar title ends level with E's edge
H_GAP = max(FB_BOTTOM + GAP + FD_TOP, FC_BOTTOM + GAP + FE_TOP)
M_TOP, M_BOTTOM = 0.09, 0.72          # C's topmost colourbar label; D's rotated x tick labels
# Canvas edge to the leftmost ink, which is panel D's "Actual". Centring the ink block instead
# would spend D's wide y-label stack on the left margin and start the first plot box a long way
# in, so the left edge gives up a little white to bring that box back towards the right margin.
M_SIDE = 0.25

FIG_H = M_TOP + M_BOTTOM + H_GAP + 2 * BOX_IN
_COL_L = M_SIDE + FD_LEFT             # x of both left-column boxes, in inches
_ROW_T = M_BOTTOM + H_GAP + BOX_IN    # y of both top-row boxes
RECTS = {"B": (_COL_L, _ROW_T), "C": (_COL_L + BOX_IN + C_GAP, _ROW_T),
         "D": (_COL_L, M_BOTTOM), "E": (_COL_L + BOX_IN + W_GAP, M_BOTTOM)}
# C is the one panel no margin pins, so its colourbar and that bar's rotated title are the
# only furniture that can run off the right edge.
assert RECTS["C"][0] + BOX_IN + FC_RIGHT < FIG_W, "panel C's colourbar overruns the canvas"

PANELS = [("B", panel_3b), ("C", panel_3c), ("D", panel_3d), ("E", panel_3e)]


def build():
    """Return (figure, {key: axes}, failed_panels)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    axes = {k: fig.add_axes([x / FIG_W, y / FIG_H, BOX_IN / FIG_W, BOX_IN / FIG_H])
            for k, (x, y) in RECTS.items()}

    failed = []
    for key, mod in PANELS:
        ax = axes[key]
        try:
            mod.draw(ax)
        except Exception as exc:                                        # noqa: BLE001
            # A placeholder keeps the layout judgeable, but says so loudly: an unlabelled grey
            # box in a manuscript figure would read as a real result.
            failed.append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"PLACEHOLDER panel {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#F0F0F0")
            ax.text(0.5, 0.5, f"panel {key}\n(failed)", ha="center", va="center",
                    fontsize=FS["annot"], transform=ax.transAxes)
    return fig, axes, failed


if __name__ == "__main__":
    fig, axes, failed = build()
    w, h = save_figure(fig, OUT_STEM, target_w_in=FIG_W)
    print(f"canvas {w} x {h} in -> {OUT_STEM}.png")
    for key, ax in axes.items():
        p = ax.get_position()
        print(f"  {key}  x0={p.x0 * w:6.3f}  y0={p.y0 * h:6.3f}  "
              f"w={p.width * w:6.3f}  h={p.height * h:6.3f} in")
    # The requirement, asserted rather than eyeballed: one identical square for all four.
    boxes = {k: (round(ax.get_position().width * w, 4), round(ax.get_position().height * h, 4))
             for k, ax in axes.items()}
    assert len(set(boxes.values())) == 1, boxes
    # Against BOX_IN, not just against each other: a panel that resized the axes it was handed
    # would move its box away from the square the margins define, even if all four moved alike.
    assert boxes["B"] == (round(BOX_IN, 4), round(BOX_IN, 4)), (boxes, BOX_IN)
    print(f"all four plot boxes = {BOX_IN:.4f} x {BOX_IN:.4f} in "
          f"= {BOX_IN * 600:.0f} x {BOX_IN * 600:.0f} px at 600 dpi")
    if failed:
        print("FAILED PANELS:", *failed, sep="\n  ")
