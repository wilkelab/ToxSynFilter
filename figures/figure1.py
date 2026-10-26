#!/usr/bin/env python
"""Figure 1 as ONE image: panels B and C drawn into one GridSpec.

Each panel module draws into an axes this script places and never moves, so the two plot
boxes are the same size by construction instead of being whatever survived each panel's own
legend. The inch-valued margins below are the only thing to tune.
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

from figures.fig1 import panel_1b, panel_1c                             # noqa: E402
from figures.figure_style import FS, apply_style, save_figure           # noqa: E402
from figures.ggplot_theme import GG                                     # noqa: E402

apply_style()

OUT_STEM = _repo / "outputs_std_explore/FIGS/fig1"
FIG_W = 7.0

# Margins and gaps in inches; GridSpec takes them as fractions, computed in build(). Each one
# pays for a named piece of furniture, so a future change knows what it trades away.
M_LEFT = 0.40     # panel B's rotated "-log10 adjusted p" title and its two-digit tick labels
M_RIGHT = 1.15    # panel C's two stacked legends, the wider being "Positive control"
M_TOP = 0.06      # air above the plot boxes
M_BOTTOM = 0.38   # both x tick label rows plus the axis titles under them
# Panel B's legend, then the clear white every figure here leaves between two panels, then
# panel C's rotated "OD600" title and its tick labels.
W_GAP = 1.071 + GG["panel_gap_in"] + 0.49

# Square plot boxes: the column width is set by the two legends in the gutter, and the
# canvas height follows from it rather than being chosen separately.
COL_W = (FIG_W - M_LEFT - M_RIGHT - W_GAP) / 2
FIG_H = M_TOP + COL_W + M_BOTTOM

PANELS = [("B", panel_1b), ("C", panel_1c)]


def build():
    """Return (figure, {letter: axes}, failed_panels)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    col_w = COL_W
    gs = GridSpec(1, 2, figure=fig,
                  left=M_LEFT / FIG_W, right=1 - M_RIGHT / FIG_W,
                  bottom=M_BOTTOM / FIG_H, top=1 - M_TOP / FIG_H,
                  wspace=W_GAP / col_w)
    axes = {"B": fig.add_subplot(gs[0, 0]), "C": fig.add_subplot(gs[0, 1])}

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
    return fig, axes, failed


if __name__ == "__main__":
    fig, axes, failed = build()
    w, h = save_figure(fig, OUT_STEM, target_w_in=FIG_W)
    print(f"canvas {w} x {h} in -> {OUT_STEM}.png")
    for key, ax in axes.items():
        p = ax.get_position()
        print(f"  {key}  x0={p.x0 * w:6.3f}  y0={p.y0 * h:6.3f}  "
              f"w={p.width * w:6.3f}  h={p.height * h:6.3f} in")
    # The point of the exercise: B and C share one plot-box height, and one width as well.
    boxes = {k: tuple(round(v, 4) for v in (ax.get_position().width * w,
                                            ax.get_position().height * h))
             for k, ax in axes.items()}
    assert boxes["B"] == boxes["C"], boxes
    if failed:
        print("FAILED PANELS:", *failed, sep="\n  ")
