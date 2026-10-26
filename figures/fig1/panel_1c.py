#!/usr/bin/env python
"""Panel 1c: monoculture OD600 growth curves of the induced arm, one line per clone,
coloured by the clone's NGS read-change class.

Draws into an axes the Figure 1 layout supplies and never moves or resizes it, so the plot
box stays where the layout put it and lines up with the other panels. The data shaping is
imported from the standalone producer rather than copied, so the two cannot drift apart.
"""

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
_mono = _repo / "validation/monoculture/Plotting_monoculture"
sys.path[:0] = [str(_repo), str(_mono)]

import pandas as pd                                   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

import plot_monoculture_growth as G                   # noqa: E402
from figures.figure_style import FS                   # noqa: E402
from figures.ggplot_theme import GG, ggplot_legend, ggplot_panel   # noqa: E402

# Per-well OD readings with the DESeq2 call joined on. Read only -- no model is run here.
TIDY = _mono / "monoculture_od_combined_tidy.csv"

# Settings of the shipped 1c run: plot_monoculture_combined.py --trials 2, which keeps the
# second plate only, with that script's defaults for everything below.
TRIALS = [2]
VALUE, ERROR = "OD600", "sd"
EVERY = 4                 # one error bar every 4th reading, i.e. hourly
LINE_W = GG["data_line"]
EB_W = LINE_W * 0.45
EB_ALPHA = 0.75
Y_PAD = 0.04
# ponytail: cap width in points. The producer sets it in data units (1.2% of the time span),
# which cannot be matched until the layout fixes the box width; raise if the caps look thin.
CAP_PT = 1.2
# Fraction of the axes height between the top of the first legend block and the top of the
# second, i.e. how far apart the two stacked blocks sit.
LEGEND_PITCH = 0.34


def _series():
    """Induced-arm construct and control curves, plus the y range covering both arms."""
    tidy = pd.read_csv(TIDY)
    tidy = tidy[tidy["trial"].astype(int).isin(TRIALS)]
    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)

    g = G.build_means(tidy, VALUE, ERROR)
    # The limits span the uninduced arm as well, as the producer does, so this panel can be
    # read directly against the uninduced companion figure.
    pad = Y_PAD * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))

    constructs, controls = G.split_series(g)
    induced = G.CONDITION_LABEL["M2"]
    return (constructs[constructs["condition"] == induced],
            controls[controls["condition"] == induced], ylim)


def _errorbars(ax, d, color):
    """Replicate spread at every EVERY-th timepoint, so the caps stay readable."""
    keep = sorted(d["time_h"].unique())[::EVERY]
    t = d[d["time_h"].isin(keep)]
    ax.errorbar(t["time_h"], t["od"], yerr=t["err"], fmt="none", ecolor=color,
                elinewidth=EB_W, capsize=CAP_PT, capthick=EB_W, alpha=EB_ALPHA, zorder=1)


def _centre_stack(ax, top, bottom):
    """Anchor both legend blocks just outside the right edge, as one stack straddling the
    plot box's middle. Each block is placed by its own top edge, so the pair has to be
    solved together: the stack runs LEGEND_PITCH plus the lower block's own height.
    """
    h = bottom.get_window_extent().height / ax.get_window_extent().height
    y = (1.0 + LEGEND_PITCH + h) / 2          # top of the upper block, in axes fractions
    for legend, y_top in ((top, y), (bottom, y - LEGEND_PITCH)):
        legend.set_bbox_to_anchor((1.02, y_top))


def draw(ax):
    con, ctl, ylim = _series()

    for _, d in con.groupby("construct_id", observed=True):
        d = d.sort_values("time_h")
        color = G.TOX3_COLORS[d["tox3"].iloc[0]]
        _errorbars(ax, d, color)
        ax.plot(d["time_h"], d["od"], color=color, lw=LINE_W, zorder=2)

    present = [k for k in G.CTRL_ORDER if not ctl[ctl["display"] == k].empty]
    for name in present:
        d = ctl[ctl["display"] == name].sort_values("time_h")
        color = G.CTRL[name]["color"]
        _errorbars(ax, d, color)
        ax.plot(d["time_h"], d["od"], color=color, lw=LINE_W, ls="--", zorder=3)

    ax.set_ylim(ylim)
    ax.set_xlabel("Time (h)", fontsize=FS["axis"])
    ax.set_ylabel("OD$_{600}$", fontsize=FS["axis"])
    ggplot_panel(ax)

    # Two stacked legends, which _centre_stack then anchors outside the right edge as one
    # block centred on the plot box, the way panel 1b's single legend sits. Anchoring them
    # there costs the axes no space, which a legend inside the layout would.
    kw = dict(loc="upper left", alignment="left")
    ctrl_handles = [Line2D([], [], color=G.CTRL[k]["color"], ls="--", lw=LINE_W,
                           label=G.CTRL[k]["label"]) for k in present]
    # Reversed so the best-growing class sits at the top, matching the curves' own order.
    tox_handles = [Line2D([], [], color=G.TOX3_COLORS[k], lw=LINE_W, label=k)
                   for k in reversed(G.TOX3_ORDER)]
    top = ax.add_artist(ggplot_legend(ax, handles=ctrl_handles, title="Control", **kw))
    bottom = ggplot_legend(ax, handles=tox_handles, title=G.TOX3_LEGEND_TITLE, **kw)
    _centre_stack(ax, top, bottom)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from figures.figure_style import (apply_style, save_figure, std_axes, std_size,
                                      std_stem)

    apply_style()
    stem = _repo / "outputs_std_explore/FIGS/panel_1c"
    fig = plt.figure(figsize=std_size() or (4.6, 2.5))
    # The axes is created on the rectangle it will be saved at, so _centre_stack measures
    # the final plot box; measured against a box that is resized afterwards, the stack
    # keeps the old box's centre and rides above the new one.
    ax = std_axes(fig, [0.13, 0.20, 0.50, 0.74])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    print(f"before {before}\nafter  {after}")
    assert np.allclose(before, after), "draw() resized the axes it was given"

    # The two legend blocks must read as one stack centred on the plot box.
    from matplotlib.legend import Legend
    spans = [c.get_window_extent() for c in ax.get_children() if isinstance(c, Legend)]
    stack = (min(s.y0 for s in spans) + max(s.y1 for s in spans)) / 2
    box = ax.get_window_extent()
    print(f"legend stack centre {stack:.1f} px, plot box centre {box.y0 + box.height/2:.1f} px")
    assert abs(stack - (box.y0 + box.height / 2)) < 1, "legend stack is off the box centre"

    save_figure(fig, stem, target_w_in=fig.get_size_inches()[0])
    print(f"wrote {std_stem(stem)}.png")
