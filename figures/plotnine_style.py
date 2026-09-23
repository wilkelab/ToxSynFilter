"""Shared plotnine typography and export at manuscript column widths.

Use paper_theme() and save_plotnine(); matplotlib rcParams do not style plotnine.
"""
from __future__ import annotations
import os
from pathlib import Path

import plotnine as pln

from .figure_style import FS, WIDTHS  # single source of truth for sizes


def paper_theme(base=None, figure_size=None):
    """Return a plotnine theme carrying the manuscript typography hierarchy.

    axis/panel title 9 | axis label 8 | tick 8 | legend text+title 8 | strip 8.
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


def figure_size_for(width_class=None, width_in=None, aspect=0.72):
    """(width_in, height_in) for a width class. height = width * aspect (aspect preserved
    downstream by save_plotnine, which passes these to plotnine)."""
    if width_in is None:
        width_in = WIDTHS[width_class]
    return (width_in, width_in * aspect)


def save_plotnine(p, path_stem, width_class=None, width_in=None, aspect=0.72,
                  dpi=600, formats=("png",), bbox_inches=None):
    """Save at an explicit physical size, defaulting to 600-dpi PNG.

    Returns (width_in, height_in). formats selects exports; bbox_inches="tight"
    crops to content, so the saved width can differ from the requested width.
    """
    from .figure_style import std_stem
    w, h = figure_size_for(width_class=width_class, width_in=width_in, aspect=aspect)
    stem = std_stem(path_stem)  # non-destructive redirect if FIG_STD_ROOT is set
    stem.parent.mkdir(parents=True, exist_ok=True)

    if os.environ.get("FIG_AUDIT"):
        import matplotlib.pyplot as plt
        from .figure_style import emit_audit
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
