"""Shared figure-typography / dimension package for the ToxSynFilter manuscript.

Consuming scripts locate the repo by its marker files, independently of script depth:

    import sys
    from pathlib import Path
    here = Path(__file__).resolve()
    repo = next(p for p in here.parents
                if (p / "data_paths.py").exists() and (p / "colors.py").exists())
    sys.path.insert(0, str(repo))
    from figures.figure_style import apply_style, FS, panel_label, save_figure
    from figures.plotnine_style import paper_theme, save_plotnine
"""
