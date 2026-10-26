"""Style a matplotlib axes to match this repo's plotnine panels.

Values are plotnine ``theme_bw()`` defaults, plus the two overrides every plotnine panel
here adds (no minor gridlines, no legend-key background), the stroke weight plotnine gives
a data line, and the clear space a composite leaves between panels. Nothing moves an axes.
"""
from __future__ import annotations

from .figure_style import FS

# plotnine theme_bw() + paper_theme(), as measured off figures/main/fig4c_three_datasets_growth.png
# at 600 dpi (1 pt = 8.333 px). Line widths are points.
GG = {
    "panel_bg":     "white",        # theme_bw, not the grey of theme_grey
    "grid":         "#EBEBEB",      # one step lighter than theme_bw, as the matplotlib
                                    # panels in figures/main/ draw their grid
    "grid_lw":      1.0,            # the weight every plotnine panel here renders, 1.006 pt
    "border":       "#7F7F7F",      # all four sides
    "border_lw":    1.0,
    "tick":         "#333333",      # darker than the border, lighter than the labels
    "tick_lw":      1.0,
    "tick_len":     2.75,           # outward
    "tick_pad":     2.3,
    "axis_text":    "#4D4D4D",      # tick labels; axis titles stay black
    "strip_bg":     "#CCCCCC",
    "strip_text":   "#1A1A1A",
    "strip_h_in":   0.218,          # including its 1 pt border, so strips match across panels
    "panel_gap":    0.01,           # between facets *inside* one panel, as a fraction of
                                    # the figure width -- not the key below
    "panel_gap_in": 0.152,          # inches of clear white a composite leaves between the
                                    # ink of two side-by-side panels: one panel's outermost
                                    # ink to the next panel's outermost furniture, whatever
                                    # that furniture is (axis title, tick labels, colourbar)
    "key_len":      1.98,           # 15.84 pt legend key, in multiples of the 8 pt legend text
    "data_line":    1.8,            # curves, growth curves, ROC/PR lines: plotnine draws
                                    # geom_line(size=1.0) at size * sqrt(pi) = 1.77 pt
}

# A confusion matrix's internal cell edges read as a border, so they take the panel border's
# grey; pair this with GG["border_lw"] to match the box around every non-matrix panel.
GG["cell_border"] = GG["border"]


def ggplot_panel(ax, grid="both", border=True):
    """Give ``ax`` the plotnine theme_bw panel: white fill, grey border, grey major grid.

    ``grid`` is "both", "x", "y" or "none" and names the axis the gridlines run *along*,
    matching plotnine's panel_grid_major_x / _y. Returns ``ax``; its position is untouched.
    """
    ax.set_facecolor(GG["panel_bg"])
    for s in ax.spines.values():
        s.set(visible=border, color=GG["border"], linewidth=GG["border_lw"])
    ax.set_axisbelow(True)                       # data over the grid, as in ggplot
    ax.grid(False, which="both")
    for axis in ("x", "y"):
        if grid in ("both", axis):
            ax.grid(True, axis=axis, which="major", color=GG["grid"],
                    linewidth=GG["grid_lw"], linestyle="-")
    ax.tick_params(which="both", direction="out", color=GG["tick"],
                   width=GG["tick_lw"], length=GG["tick_len"], pad=GG["tick_pad"],
                   labelcolor=GG["axis_text"], labelsize=FS["tick"], top=False, right=False)
    return ax


def ggplot_strip(ax, text, h=None):
    """Draw a facet-strip header on top of ``ax`` and return the strip axes.

    The strip is an inset above the rectangle, so ``ax`` keeps the position it was handed.
    ``h`` overrides the strip height, as a fraction of ``ax``; the default is the measured
    physical height so strips line up across panels of different heights.
    """
    if h is None:
        h_in = ax.get_position().height * ax.get_figure().get_size_inches()[1]
        h = GG["strip_h_in"] / h_in
    strip = ax.inset_axes([0.0, 1.0, 1.0, h], facecolor=GG["strip_bg"])
    strip.set_xticks([])
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set(color=GG["border"], linewidth=GG["border_lw"])
    strip.text(0.5, 0.5, text, ha="center", va="center", color=GG["strip_text"],
               fontsize=FS["tick"], transform=strip.transAxes)
    return strip


def below_axes(ax, inches):
    """A ``bbox_to_anchor`` y that sits ``inches`` below ``ax``'s plot box, in axes coordinates.

    The furniture a legend under a box has to clear -- a tick row, an axis title -- is a fixed
    physical height, so a plain axes fraction overprints it on a short box and floats above it
    on a tall one. Call it while drawing, on an axes already at its final rectangle.
    """
    return -inches / (ax.get_position().height * ax.get_figure().get_size_inches()[1])


def ggplot_legend(ax, **kw):
    """Add a legend with plotnine's key size and spacing: no frame, no key background."""
    return ax.legend(**{"frameon": False, "fontsize": FS["legend"],
                        "title_fontsize": FS["legend"], "handlelength": GG["key_len"],
                        "handletextpad": 0.1, "labelspacing": 0.26,
                        "borderpad": 0.0, "borderaxespad": 0.0, **kw})


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(3.5, 2.5), dpi=600)
    ax = fig.add_axes([0.2, 0.2, 0.5, 0.6])
    rect = ax.get_position().bounds
    ax.plot([0, 2], [0.4, 0.4], color="#FC434F", lw=GG["data_line"], label="series")
    ggplot_panel(ax)
    ggplot_strip(ax, "facet")
    ggplot_legend(ax, loc="center left", bbox_to_anchor=(1.02, 0.5))
    assert ax.get_position().bounds == rect, "styling moved the axes"

    # The styled panel must put the measured colours on screen, not merely ask for them.
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    want = {k: tuple(int(GG[k][i:i + 2], 16) for i in (1, 3, 5))
            for k in ("grid", "border", "tick", "strip_bg")}
    for name, rgb in want.items():
        assert np.all(a == np.array(rgb), axis=-1).any(), f"{name} {GG[name]} not rendered"
    assert GG["cell_border"] == GG["border"], "CM cell edges drifted off the panel border"

    # The data line must land on screen at the weight asked for, within one antialiased
    # edge pixel of it, so a panel cannot quietly render thinner than the plotnine panels.
    hit = np.all(a == np.array((252, 67, 79)), axis=-1).sum(axis=0)
    core_pt = float(np.median(hit[hit > 0])) / (fig.dpi / 72)
    assert abs(core_pt - GG["data_line"]) < 0.3, f"data_line rendered {core_pt:.2f} pt"
    print(f"ggplot_theme self-check OK; rendered {', '.join(want)}; "
          f"data line {core_pt:.2f} pt at lw={GG['data_line']}")
