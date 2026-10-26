"""Shared plotnine typography and export at manuscript column widths.

Use paper_theme() and save_plotnine(); matplotlib rcParams do not style plotnine.
"""
from __future__ import annotations
import os
import warnings

import plotnine as pln

from .figure_style import FS, WIDTHS, data_axes, union_box  # one source of truth for sizes


def paper_theme(base=None, figure_size=None):
    """Return a plotnine theme carrying the manuscript typography hierarchy.

    The plot title is 9 pt; axis titles, tick labels, legend and facet strips are 8 pt.
    Add on top of an existing theme_* (e.g. ``theme_minimal() + paper_theme()``); this
    only overrides text sizes and (optionally) figure_size, not the visual theme.
    """
    t = pln.theme(
        text=pln.element_text(family="DejaVu Sans", size=FS["tick"]),
        plot_title=pln.element_text(size=FS["subtitle"]),
        axis_title=pln.element_text(size=FS["axis"]),
        axis_text=pln.element_text(size=FS["tick"]),
        legend_title=pln.element_text(size=FS["legend"]),
        legend_text=pln.element_text(size=FS["legend"]),
        strip_text=pln.element_text(size=FS["tick"]),
    )
    if figure_size is not None:
        t = t + pln.theme(figure_size=figure_size)
    return t


def legend_inside(x=0.98, y=0.98, xj=1.0, yj=1.0, box=True):
    """Anchor a legend at panel-relative (x, y), using box justification (xj, yj).

    box adds a light background. Apply after paper_theme() to override placement.
    """
    kw = dict(
        legend_position="inside",
        legend_position_inside=(x, y),
        legend_justification_inside=(xj, yj),
    )
    if box:
        kw["legend_background"] = pln.element_rect(fill="white", color="#BBBBBB", size=0.4)
    return pln.theme(**kw)


def _fit_panel(p, w, h, rect, dpi=600, iters=3, tol=0.002):
    """Draw ``p`` on a ``w`` x ``h`` inch canvas with its data panel on ``rect``.

    ``rect`` is (left, bottom, width, height) in inches from the canvas bottom-left, so
    panels assembled side by side share one internal plot box. On a faceted plot the block
    of facets lands on the rectangle and plotnine divides it. The rectangle is reached by
    solving plotnine's four plot margins rather than by repositioning the axes afterwards:
    plotnine draws axis titles and legends as figure-level artists, not axes children, so
    moving the axes leaves every one of them behind. One correction lands a panel whose
    furniture is a fixed size; a continuous axis that re-ticks as the panel resizes moves
    the target and needs the next one. Warns and clamps when a panel's furniture needs
    more room than the rectangle leaves, in which case the panel lands short of the
    requested size, and a locked panel aspect must be dropped by the caller because it
    re-solves the panel size where ``get_position`` cannot see it. The layout runs at the
    dpi the figure will be saved at, because plotnine fixes a colourbar's size in pixels
    while laying out, so a mismatch shrinks the bar by the ratio of the two.
    """
    import matplotlib.pyplot as plt
    left, bottom, pw, ph = rect
    m = dict.fromkeys(("plot_margin_left", "plot_margin_right",
                       "plot_margin_bottom", "plot_margin_top"), 0.0)
    fig = None
    for _ in range(iters):
        if fig is not None:
            plt.close(fig)
        fig = (p + pln.theme(figure_size=(w, h), dpi=dpi, **m)).draw()
        # Not canvas.draw(): that one does not run plotnine's layout engine, which leaves
        # every panel and figure text at the (0, 0) it was created with.
        fig.draw_without_rendering()
        box = union_box(fig)   # the facet block, not whichever facet was drawn first
        x0, x1, y0, y1 = box.x0 * w, box.x1 * w, box.y0 * h, box.y1 * h
        if max(abs(x0 - left), abs(y0 - bottom),
               abs(x1 - x0 - pw), abs(y1 - y0 - ph)) < tol:
            break
        # Every plot margin is a fraction of the figure WIDTH, the vertical pair included.
        m = dict(plot_margin_left=m["plot_margin_left"] + (left - x0) / w,
                 plot_margin_right=m["plot_margin_right"] - (left + pw - x1) / w,
                 plot_margin_bottom=m["plot_margin_bottom"] + (bottom - y0) / w,
                 plot_margin_top=m["plot_margin_top"] - (bottom + ph - y1) / w)
        short = {k: v for k, v in m.items() if v < 0}
        if short:
            warnings.warn("FIG_STD_PANEL does not fit: " + ", ".join(
                f"{k.removeprefix('plot_margin_')} furniture needs {-v * w:.3f} in more"
                for k, v in sorted(short.items())), stacklevel=3)
            m = {k: max(0.0, v) for k, v in m.items()}
    return fig


def save_plotnine(p, path_stem, width_class=None, width_in=None, aspect=0.72,
                  dpi=600, formats=("png",), bbox_inches=None):
    """Save at an explicit physical size, defaulting to 600-dpi PNG.

    Returns (width_in, height_in). formats selects exports; bbox_inches="tight"
    crops to content, so the saved width can differ from the requested width.
    """
    from .figure_style import std_stem, std_size, std_panel, emit_audit
    std = std_size()
    if std is not None:
        w, h = std                     # exploration override; ignores width_class and aspect
    else:
        w = WIDTHS[width_class] if width_in is None else width_in
        h = w * aspect
    stem = std_stem(path_stem)  # non-destructive redirect if FIG_STD_ROOT is set
    stem.parent.mkdir(parents=True, exist_ok=True)

    if std_panel() is not None:
        # p.save() cannot reposition anything, so draw and write the figure out here.
        # bbox_inches is skipped: cropping would move the panel off its rectangle.
        import matplotlib.pyplot as plt
        fig = _fit_panel(p, w, h, std_panel(), dpi=dpi)
        emit_audit(fig, stem)
        for ext in formats:
            d = 600 if ext in ("pdf", "svg") else dpi
            fig.savefig(str(stem.with_suffix(f".{ext}")), dpi=d)
        plt.close(fig)
        return (round(w, 3), round(h, 3))

    if os.environ.get("FIG_AUDIT"):
        import matplotlib.pyplot as plt
        fig = (p + pln.theme(figure_size=(w, h))).draw()
        emit_audit(fig, stem)
        plt.close(fig)

    save_kw = {"bbox_inches": bbox_inches} if bbox_inches is not None else {}
    for ext in formats:
        d = 600 if ext in ("pdf", "svg") else dpi  # dpi ignored for vector but required arg
        p.save(str(stem.with_suffix(f".{ext}")), width=w, height=h, units="in",
               dpi=d, verbose=False, **save_kw)
    return (round(w, 3), round(h, 3))


if __name__ == "__main__":
    import pandas as pd, tempfile, os
    df = pd.DataFrame({"x": range(10), "y": [i * i for i in range(10)], "g": ["a", "b"] * 5})
    p = (pln.ggplot(df, pln.aes("x", "y", color="g"))
         + pln.geom_point()
         + pln.labs(title="demo", x="x label", y="y label", color="grp")
         + pln.theme_minimal() + paper_theme())
    stem = os.path.join(tempfile.gettempdir(), "plotnine_selftest")
    size = save_plotnine(p, stem, width_class="one_col")
    print("saved one_col size (in):", size, "-> expect width ~3.425")
    print("files:", [os.path.basename(stem) + ".png"])

    # _fit_panel: the data panel must land on the requested rectangle, and must do so for
    # a legend-bearing plot, whose legend is what the margins have to be solved around.
    rect = (1.1, 0.75, 1.25, 1.25)
    for name, plot in (("no legend", p + pln.theme(legend_position="none")), ("legend", p)):
        fig = _fit_panel(plot, 3.5, 2.5, rect)
        b = fig.axes[0].get_position()
        got = [round(v, 3) for v in (b.x0 * 3.5, b.y0 * 2.5, b.width * 3.5, b.height * 2.5)]
        assert got == [round(v, 3) for v in rect], (name, got)
        print(f"_fit_panel self-check OK ({name}):", got)

    # Faceted: it is the block of facets that has to land on the rectangle. Solving the
    # first facet alone would aim one third of the width at a target meant for all of it.
    fig = _fit_panel(p + pln.facet_wrap("~g"), 3.5, 2.5, rect)
    assert len(data_axes(fig)) == 2, len(data_axes(fig))
    u = union_box(fig)
    got = [round(v, 3) for v in (u.x0 * 3.5, u.y0 * 2.5, u.width * 3.5, u.height * 2.5)]
    assert got == [round(v, 3) for v in rect], got
    print("_fit_panel self-check OK (2 facets):", got)
