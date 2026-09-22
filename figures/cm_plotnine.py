"""Shared confusion-matrix typography for the plotnine CM renderers.

Used by the ToxFilter trainer and crosscheck, both NatFilter trainers, combined
inference, Leah inference, and figures/scripts/render_confusion_matrices.py.
Each consumer constructs its own matrix and chooses its colormap, axis labels and
class names; these shared constants and ``cm_style()`` supply cell sizes and theme.
This module does not enforce styling in scripts that do not import it.

Calibration: in plotnine 0.15, geom_text ``size`` maps 1:1 to matplotlib points, so
CM_COUNT_SIZE / CM_PCT_SIZE are plain point values.
"""
from __future__ import annotations
import plotnine as pln

from .figure_style import FS, WIDTHS
from .plotnine_style import paper_theme

CM_COUNT_SIZE = FS["cell"]   # 8 pt — count label
CM_PCT_SIZE = FS["annot"]    # 8 pt — percentage label


def cm_figure_size(width_class="one_col"):
    """Square canvas for a confusion matrix at the given width class (inches)."""
    w = WIDTHS[width_class]
    return (w, w)


def cm_style(width_class="one_col"):
    """Theme add-on for CMs: manuscript typography + square figure size.
    Use as:  ... + pln.theme_minimal() + cm_style("one_col")
    (append AFTER theme_minimal so it overrides text sizes)."""
    return paper_theme(figure_size=cm_figure_size(width_class))
