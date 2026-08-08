"""Shared confusion-matrix typography for the plotnine CM renderers.

The repo has three near-identical ``make_cm_plot`` copies (04_predict_leah,
01b_crosscheck_toxfilter, aux_matched_hyperparam_comparison) plus CM code in
eval_natfilter_3class and 02_train_natfilter_5class. Rather than merge them (their
cmaps / axis labels / class names differ and a merge risks changing appearance), each
keeps its own construction but imports these shared constants + ``cm_style()`` so the
cell text and theme are identical everywhere.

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
