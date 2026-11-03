#!/usr/bin/env python
"""Supplemental volcano_30k_T2_M1_vs_M2: the metagenomic library on the T2 M1-vs-M2 contrast.

Calls Figure 1c's own draw(), pointed at the 30k table, so the supplemental and the
manuscript panel cannot drift apart in typography, palette or point scale.

    python paper/figures/scripts/supp_volcano_meta.py
"""
from __future__ import annotations

from data_paths import REPO as _repo

import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

from figures.fig1.panel_1c import (HIGHLIGHT_IDS_META, RESULTS_CSV_META,  # noqa: E402
                                   draw)
from figures.figure_style import apply_style, save_figure               # noqa: E402
from figures.ggplot_theme import GG                                     # noqa: E402

STEM = _repo / "paper/figures/_renders/volcano_30k_T2_M1_vs_M2"

# Figure 1c's plot box and legend gutter, so this panel sits beside it unscaled. The
# margins pay for the rotated y title and its two-digit ticks, and for the four-key legend.
BOX_W = BOX_H = 1.868
M_LEFT, M_BOTTOM, M_TOP = 0.40, 0.38, 0.06
M_RIGHT = 1.071 + GG["panel_gap_in"]
FIG_W = M_LEFT + BOX_W + M_RIGHT
FIG_H = M_TOP + BOX_H + M_BOTTOM


def main():
    apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([M_LEFT / FIG_W, M_BOTTOM / FIG_H, BOX_W / FIG_W, BOX_H / FIG_H])
    draw(ax, results_csv=RESULTS_CSV_META, highlight_ids=HIGHLIGHT_IDS_META)
    print("saved", save_figure(fig, STEM, target_w_in=FIG_W), "in ->", STEM)


if __name__ == "__main__":
    main()
