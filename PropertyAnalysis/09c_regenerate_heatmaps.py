"""
PropertyAnalysis/09c_regenerate_heatmaps.py

Regenerate the PC-property heatmaps using a signed RdYlBu_r colorscale
from the existing pc_property_correlations.csv files.

Reads, per filter:
  outputs_shap_pc_property/seed_<S>/<FILTER>/pc_property_correlations.csv

Writes:
  outputs_shap_pc_property/seed_<S>/<FILTER>/pc_property_heatmap_top10x10.png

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
from figures.figure_style import apply_style, FS, format_colorbar, save_figure  # noqa: E402

apply_style()


DEFAULT_SEED = 5132030
DEFAULT_FILTERS = ["BC", "META", "NAT_dscore"]
DEFAULT_ROOT = Path(__file__).resolve().parent / "outputs_shap_pc_property_0611"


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
    # show absolute rho values only when |rho| > annot_threshold.
    abs_vals = pivot.abs()
    annot_labels = pd.DataFrame(
        np.where(
            abs_vals > annot_threshold,
            abs_vals.round(2).astype(str),
            "",
        ),
        index=pivot.index,
        columns=pivot.columns,
    )

    fig, ax = plt.subplots(
        figsize=(4.8, max(3, n_rows * 0.42))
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
        annot_kws={"fontsize": FS["cell"]},
        cbar_kws={
            "label": "Spearman ρ",
            "shrink": 0.7,
            "pad": 0.02,
        },
        linewidths=0,
    )

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=90,
        ha="center",
        fontsize=FS["tick"],
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
        fontsize=FS["tick"],
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    format_colorbar(ax.collections[0].colorbar)  # cbar label 8 pt, ticks 7 pt

    ax.set_title(
        f"{filter_dir.name} — top {n_rows} PCs × top {n_cols} properties",
        fontsize=FS["subtitle"],
        pad=8,
    )

    plt.tight_layout()

    out_stem = filter_dir / f"pc_property_heatmap_top{n_rows}x{n_cols}"
    save_figure(fig, out_stem, width_class="one_col")
    plt.close()

    print(f"  Saved: {out_stem}.pdf / .png")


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