"""Shared figure-typography / dimension package for the ToxicityFilter manuscript.

Consuming scripts (which live one level under the repo root) wire this in with:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
    from figures.figure_style import apply_style, FS, panel_label, save_figure
    from figures.plotnine_style import paper_theme, save_plotnine
"""
