"""
Fig 5 (CAR-T transfer) — Panel A: cross-system evaluation schematic.

A minimal boxes-and-arrows diagram making explicit that the model and its threshold were
FROZEN on bacterial data and never retrained or tuned on CAR-T outcomes:

    E. coli pooled        Frozen BindCraft        CAR-T construct-        MPNN-designed
    fitness assay   -->   ToxFilter (P75,   -->   recovery dataset  -->   / non-MPNN-
                          no CAR-T tuning)        (Kosonocky et al.)      designed subsets

This is a schematic stub intended to be redrawn/replaced in the figure deck; it exists so the
panel can be laid out at the correct physical width with consistent typography. No data.
"""
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from colors import GENERATED, NATURAL

DEF_OUT = _REPO / "figures/fig5_cart/panels"

BOXES = [
    ("E. coli pooled\nfitness assay", "#EDEDED"),
    ("Frozen BindCraft\nToxFilter (P75)\nno CAR-T tuning", "#DCE7F1"),
    ("CAR-T construct\nrecovery dataset\n(Kosonocky et al.)", "#EDEDED"),
]
LEAVES = [("MPNN-designed", GENERATED), ("non-MPNN-\ndesigned", NATURAL)]


def _box(ax, cx, cy, w, h, text, face):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.6, edgecolor="#555555", facecolor=face, alpha=0.85))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=FS["annot"])


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
        linewidth=0.8, color="#555555", shrinkA=1, shrinkB=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--stem", default="panel_A_schematic")
    args = ap.parse_args()

    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 1.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs = [0.12, 0.38, 0.64]
    w, h, cy = 0.20, 0.5, 0.55
    for x, (text, face) in zip(xs, BOXES):
        _box(ax, x, cy, w, h, text, face)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        _arrow(ax, x0 + w / 2, cy, x1 - w / 2, cy)

    # split into MPNN / non-MPNN leaves
    lx = 0.90
    ly = [0.78, 0.30]
    for (text, color), y in zip(LEAVES, ly):
        _box(ax, lx, y, 0.17, 0.34, text, "#FFFFFF")
        ax.add_patch(plt.Rectangle((lx - 0.085, y - 0.17), 0.012, 0.34, color=color, alpha=0.9))
        _arrow(ax, xs[-1] + w / 2, cy, lx - 0.085, y)

    out = Path(args.output_dir) / args.stem
    size = save_figure(fig, str(out), width_class=args.width_class)
    plt.close(fig)
    print(f"[panel A] schematic (no data)  saved {out}.pdf/.png at {size} in")


if __name__ == "__main__":
    main()
