"""Shared plotnine confusion-matrix sizes and theme.

Consumers supply counts, palettes, and class labels. Text sizes are in points.
"""
from __future__ import annotations
import plotnine as pln

from .figure_style import FS, WIDTHS
from .plotnine_style import paper_theme

CM_COUNT_SIZE = FS["cell"]   # the count drawn in each matrix cell
CM_PCT_SIZE = FS["annot"]    # the percentage drawn under it


def cm_figure_size(width_class="one_col"):
    """Square canvas for a confusion matrix at the given width class (inches)."""
    w = WIDTHS[width_class]
    return (w, w)


def cm_style(width_class="one_col"):
    """Theme add-on for confusion matrices: manuscript typography + square canvas.
    Use as:  ... + pln.theme_minimal() + cm_style("one_col")
    (append AFTER theme_minimal so it overrides text sizes)."""
    return paper_theme(figure_size=cm_figure_size(width_class))
