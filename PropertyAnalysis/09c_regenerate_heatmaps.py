"""
PropertyAnalysis/09c_regenerate_heatmaps.py

Regenerate the PC-property heatmaps using a signed RdYlBu_r colorscale
from the existing pc_property_correlations.csv files.

Reads, per filter:
  outputs_shap_pc_property_0611/seed_<S>/<FILTER>/pc_property_correlations.csv

Writes:
  outputs_shap_pc_property_0611/seed_<S>/<FILTER>/pc_property_heatmap_top<rows>x<cols>.png
  Defaults: seed 5132030, filters BC/META/NAT_dscore, at most 10 PCs x 10 properties.
  The supplemental collector takes the BC and NAT_dscore top10x10 PNGs.

Usage:
    python PropertyAnalysis/09c_regenerate_heatmaps.py
    python PropertyAnalysis/09c_regenerate_heatmaps.py --filters BC NAT_dscore
    python PropertyAnalysis/09c_regenerate_heatmaps.py --top-n-pcs 10 --top-n-props 10
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from PropertyAnalysis._metrics_lib import METRIC_COLS  # noqa: F401
from figures.figure_style import apply_style, FS, WIDTHS, format_colorbar, save_figure  # noqa: E402

apply_style()


DEFAULT_SEED = 5132030
DEFAULT_FILTERS = ["BC", "META", "NAT_dscore"]
DEFAULT_ROOT = Path(__file__).resolve().parent / "outputs_shap_pc_property_0611"

# Width class for the shipped panel. See the note in regenerate() -- one_col is too
# narrow for a 10-column grid carrying in-cell values at the axis-label size.
WIDTH_CLASS = "intermediate"


def regenerate(
    filter_dir: Path,
    top_n_pcs: int = 10,
    top_n_props: int = 10,
    annot_threshold: float = 0.5,
):
    csv = filter_dir / "pc_property_correlations.csv"

    if not csv.exists():
        print(f"  Skip {filter_dir.name}: {csv} missing")
        return

    df = pd.read_csv(csv)

    required_cols = {"pc", "metric", "spearman_rho"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"{csv} is missing required columns: {missing_cols}")

    # Top PCs by first appearance in the long-form CSV.
    # This preserves the SHAP-importance ordering from the original script.
    pc_order = list(dict.fromkeys(df["pc"].tolist()))[:top_n_pcs]

    pivot = df.pivot(index="pc", columns="metric", values="spearman_rho")
    pivot = pivot.reindex(index=pc_order)

    # Rank physicochemical properties by strongest absolute correlation
    # across the selected top PCs, then keep only top_n_props.
    metric_order = (
        pivot.abs()
        .max(axis=0)
        .sort_values(ascending=False)
        .head(top_n_props)
        .index
        .tolist()
    )

    pivot = pivot.loc[:, metric_order]

    n_rows, n_cols = pivot.shape

    # Annotation labels:
    # gate on |rho| > annot_threshold, but print the SIGNED value. The fill and the
    # colorbar carry signed rho (RdYlBu_r, -1..+1, centred at 0), so annotating the
    # absolute value put a positive-looking number on every negatively-correlated cell
    # -- 8 of the 17 annotated cells across the two shipped panels, worst case
    # PC1 x ratio_K at rho = -0.807 printed as "0.81". Fixed 2026-09-06.
    # Fixed 2-dp formatting also keeps the labels the same width ("0.6" -> "0.60").
    abs_vals = pivot.abs()
    annot_labels = pd.DataFrame(
        np.where(
            abs_vals > annot_threshold,
            pivot.map(lambda v: f"{v:.2f}"),
            "",
        ),
        index=pivot.index,
        columns=pivot.columns,
    )

    # Build at the FINAL physical width. save_figure() scales a figure uniformly to hit
    # the width class, but matplotlib text is sized in points and does not scale with it
    # -- so laying out at 4.8 in and then shrinking to one_col (3.425 in) inflated every
    # label by ~40% relative to the panel. That is what made the cell annotations spill
    # across neighbouring cells ("0.810.680.67") and clipped "PC13" to "C13". Laying out
    # at the final width means tight_layout() sees the text at the size it will ship at.
    #
    # INTERMEDIATE, not one_col: at 8.7 cm, ten columns plus a colorbar leave ~0.25 in
    # per cell, and a 4-character rho at the axis-label size (8 pt) is wider than that --
    # the PC1 row overlapped into a single unreadable run. 11.4 cm gives ~0.32 in cells,
    # which fits the annotation with margin. Shrinking the annotation instead would break
    # the "cell text matches the axis labels" rule this panel is built on.
    fig, ax = plt.subplots(
        figsize=(WIDTHS[WIDTH_CLASS], max(3.0, n_rows * 0.30 + 1.5))
    )

    sns.heatmap(
        pivot,
        ax=ax,
        cmap="RdYlBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        xticklabels=True,
        yticklabels=True,
        annot=annot_labels,
        fmt="",
        # In-cell rho values at the axis-label size, matching the tick labels around the
        # panel (FS["axis"] and FS["tick"] are both 8 pt).
        annot_kws={"fontsize": FS["axis"]},
        cbar_kws={
            "label": "Spearman ρ",
            "shrink": 0.7,
            "pad": 0.02,
        },
        linewidths=0,
    )

    # Diagonal, matching 09_shap_pc_property_analysis.py. Vertical labels forced a
    # tall dead band under the panel and still clipped the long metric names.
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=FS["tick"],
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
        fontsize=FS["tick"],
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    format_colorbar(ax.collections[0].colorbar)  # label and ticks use the shared 8 pt roles

    # One black box around the heatmap itself. seaborn hides all four spines; re-enable
    # them so the grid reads as a single bounded panel. The colorbar is a separate axes
    # and is deliberately left unboxed.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    # No title: the filter and the top-N are stated in the caption and in the filename
    # (pc_property_heatmap_top10x10.png), so the title only cost panel height.

    plt.tight_layout()

    out_stem = filter_dir / f"pc_property_heatmap_top{n_rows}x{n_cols}"
    save_figure(fig, out_stem, width_class=WIDTH_CLASS)
    plt.close()

    print(f"  Saved: {out_stem}.png")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--filters", nargs="+", default=DEFAULT_FILTERS)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)

    ap.add_argument("--top-n-pcs", type=int, default=10)
    ap.add_argument("--top-n-props", type=int, default=10)

    ap.add_argument(
        "--annot-threshold",
        type=float,
        default=0.5,
        help="Only annotate cells with abs(Spearman rho) greater than this value.",
    )

    args = ap.parse_args()

    seed_root = args.root / f"seed_{args.seed}"
    print(f"Seed root: {seed_root}")

    for filt in args.filters:
        d = seed_root / filt
        print(f"\n{filt}:")
        regenerate(
            d,
            top_n_pcs=args.top_n_pcs,
            top_n_props=args.top_n_props,
            annot_threshold=args.annot_threshold,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()