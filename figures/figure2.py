#!/usr/bin/env python
"""Figure 2 as ONE image: the stacked-bar panel and the two PCA scatters on one grid.

The row is three identical plot boxes. Panel A occupies the first; panel B is handed a
rectangle spanning the other two and subdivides it itself, so the gap the layout leaves
between the columns has to equal the gap panel B leaves between its sub-axes -- that is the
single equation COL_GAP below solves. The inch-valued margins are the only thing to tune.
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
from matplotlib.gridspec import GridSpec                                # noqa: E402

from figures.fig2 import panel_2a, panel_2b                             # noqa: E402
from figures.figure_style import FS, apply_style, save_figure           # noqa: E402

apply_style()

OUT_STEM = _repo / "outputs_std_explore/FIGS/fig2"
FIG_W = 7.0

# Margins in inches, fitted to the furniture each panel draws outside its plot box
# (measured with Axes.get_tightbbox, not estimated).
M_LEFT = 0.50     # panel A's "100" y tick label and its rotated axis title
M_RIGHT = 0.12    # the last legend is wider than its plot box and overhangs to the right
M_TOP = 0.07      # panel A's "100" y tick label, half of which sits above its box
M_BOTTOM = 0.56   # two-line x tick labels, panel B's axis titles, and the legend strip

# Panel B splits its rectangle into two sub-axes separated by panel_2b.GAP of that
# rectangle's width. Solving g = GAP * (2 * COL_W + g) makes the column gap the layout
# leaves identical to it, which is what puts all three plot boxes on one size and pitch.
_RATIO = 2 * panel_2b.GAP / (1 - panel_2b.GAP)
COL_W = (FIG_W - M_LEFT - M_RIGHT) / (3 + 2 * _RATIO)
COL_GAP = _RATIO * COL_W
# Square plot boxes: three equal columns set the width, and the canvas height follows.
ROW_H = COL_W
FIG_H = M_TOP + ROW_H + M_BOTTOM

LEGEND_PAD = 0.07                  # inches between the deepest tick label and the legends

PANELS = [("A", panel_2a), ("B", panel_2b)]


def _all_axes(fig):
    """Every axes on the figure, including inset sub-axes. A panel that subdivides its
    rectangle with inset_axes puts those children outside fig.axes, so a flat walk of that
    list would miss panel B's two scatters and both of their legends."""
    stack, out = list(fig.axes), []
    while stack:
        ax = stack.pop()
        out.append(ax)
        stack.extend(ax.child_axes)
    return out


def _align_legends(fig):
    """Put every panel's legend on one baseline, centred under its own plot box.

    Each panel anchors its legend a fraction of its own axes height below the box, and those
    fractions differ because the furniture above them does: two-line category labels under
    panel A, a tick row plus an axis title under each of panel B's. The legends therefore
    land at three different depths. They are re-anchored instead to LEGEND_PAD below the
    deepest furniture anywhere in the row, measured with the legends hidden so they cannot
    drive their own baseline. That leaves the three blocks the same height with their tops on
    one line, clear of every panel's labels. Returns their bounding boxes in figure fractions.
    """
    inv = fig.transFigure.inverted()
    legends = [(ax, ax.get_legend()) for ax in _all_axes(fig) if ax.get_legend() is not None]
    if not legends:                     # every panel fell back to a placeholder
        return []

    for _, leg in legends:
        leg.set_visible(False)
    fig.canvas.draw()                   # tight bounding boxes need a renderer
    furniture = min(ax.get_tightbbox().transformed(inv).y0 for ax, _ in legends)
    for _, leg in legends:
        leg.set_visible(True)

    baseline = furniture - LEGEND_PAD / FIG_H
    for ax, leg in legends:
        # In this axes' own coordinates, so the legend rides with it if anything moves the
        # rectangle afterwards -- a figure-coordinate anchor stays where the old layout was.
        p = ax.get_position()
        leg.set_bbox_to_anchor((0.5, (baseline - p.y0) / p.height), transform=ax.transAxes)
    fig.canvas.draw()
    return [leg.get_window_extent().transformed(inv) for _, leg in legends]


def build():
    """Return (figure, {panel key: axes}, failed_panels)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    # Columns are [panel, gap, panel, gap, panel], sized in inches; wspace stays 0 because
    # the spacer columns carry all of the spacing.
    gs = GridSpec(1, 5, figure=fig,
                  left=M_LEFT / FIG_W, right=1 - M_RIGHT / FIG_W,
                  bottom=M_BOTTOM / FIG_H, top=1 - M_TOP / FIG_H,
                  wspace=0, hspace=0,
                  width_ratios=[COL_W, COL_GAP, COL_W, COL_GAP, COL_W])

    # Panel B gets columns 2-4 as one rectangle: its own subdivision then lands on columns
    # 2 and 4, and the gap it leaves between them coincides with spacer column 3.
    span = gs[0, 2:].get_position(fig)
    axes = {"A": fig.add_subplot(gs[0, 0]),
            "B": fig.add_axes([span.x0, span.y0, span.width, span.height])}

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
            ax.set_axis_on()
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#F0F0F0")
            ax.text(0.5, 0.5, f"panel {key}\n(failed)", ha="center", va="center",
                    fontsize=FS["annot"], transform=ax.transAxes)
    # Called here, not under __main__, so an importer gets the figure this script saves. It is
    # absolute: each panel's own LEGEND_DROP_IN anchor holds, and re-running changes nothing.
    _align_legends(fig)
    return fig, axes, failed


if __name__ == "__main__":
    fig, axes, failed = build()
    legend_boxes = _align_legends(fig)
    w, h = save_figure(fig, OUT_STEM, target_w_in=FIG_W)
    print(f"canvas {w} x {h} in -> {OUT_STEM}.png")

    # The point of the exercise: panel A's box and panel B's two sub-axes boxes identical.
    boxes = {"A": axes["A"].get_position(),
             "B-left": axes["B"].child_axes[0].get_position(),
             "B-right": axes["B"].child_axes[1].get_position()}
    for key, p in boxes.items():
        print(f"  box {key:8s} x0={p.x0 * w:6.3f}  y0={p.y0 * h:6.3f}  "
              f"w={p.width * w:6.3f}  h={p.height * h:6.3f} in")
    size = {k: (round(p.width * w, 4), round(p.height * h, 4)) for k, p in boxes.items()}
    assert len(set(size.values())) == 1, size

    for i, b in enumerate(legend_boxes):
        print(f"  legend {i}  y0={b.y0 * h:6.3f}  y1={b.y1 * h:6.3f}  "
              f"h={b.height * h:6.3f} in")
    tops = {round(b.y1 * h, 3) for b in legend_boxes}
    heights = {round(b.height * h, 3) for b in legend_boxes}
    assert len(tops) == 1 and len(heights) == 1, (tops, heights)
    if failed:
        print("FAILED PANELS:", *failed, sep="\n  ")
