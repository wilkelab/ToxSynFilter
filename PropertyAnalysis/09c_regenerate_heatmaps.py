"""
PropertyAnalysis/09c_regenerate_heatmaps.py

Regenerate the PC-property heatmaps using a signed RdYlBu_r colorscale
(rather than |rho| viridis) from the existing pc_property_correlations.csv
files produced by 09_shap_pc_property_analysis.py and 09b_shap_nat_decisionfunction.py.

Reads (per filter):
  outputs_shap_pc_property/seed_<S>/<FILTER>/pc_property_correlations.csv

Writes alongside the originals:
  outputs_shap_pc_property/seed_<S>/<FILTER>/pc_property_heatmap_signed.png

Original heatmaps (|rho| viridis) are not modified.

Usage:
    python PropertyAnalysis/09c_regenerate_heatmaps.py
    python PropertyAnalysis/09c_regenerate_heatmaps.py --filters BC NAT_dscore
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import METRIC_COLS

DEFAULT_SEED    = 5132027
DEFAULT_FILTERS = ["BC", "META", "NAT_dscore"]
DEFAULT_ROOT    = Path(__file__).resolve().parent / "outputs_shap_pc_property"


def regenerate(filter_dir: Path, top_n: int = 10):
    csv = filter_dir / "pc_property_correlations.csv"
    if not csv.exists():
        print(f"  Skip {filter_dir.name}: {csv} missing")
        return

    df = pd.read_csv(csv)
    # Preserve top-N PC ordering — same logic as the original scripts:
    # PCs are already in row-importance order in this CSV (importance from SHAP),
    # but the CSV is long-form, so we recover order from first appearance.
    pc_order = list(dict.fromkeys(df["pc"].tolist()))[:top_n]

    pivot = df.pivot(index="pc", columns="metric", values="spearman_rho")
    pivot = pivot.reindex(index=pc_order)

    # Order metric columns by max |rho| across the top PCs (most informative left)
    metric_order = pivot.abs().max(axis=0).sort_values(ascending=False).index.tolist()
    pivot = pivot[metric_order]

    n_rows, n_cols = pivot.shape
    fig, ax = plt.subplots(figsize=(max(10, n_cols * 0.30), max(3, n_rows * 0.45)))
    sns.heatmap(
        pivot.values, ax=ax,
        cmap="RdYlBu_r", vmin=-1, vmax=1, center=0,
        xticklabels=pivot.columns, yticklabels=pivot.index,
        cbar_kws={"label": "Spearman ρ", "shrink": 0.7},
        linewidths=0,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.set_title(
        f"{filter_dir.name} — signed Spearman ρ, top {n_rows} PCs × {n_cols} properties",
        fontsize=10, pad=10,
    )
    plt.tight_layout()
    out_path = filter_dir / "pc_property_heatmap_signed.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--filters", nargs="+", default=DEFAULT_FILTERS)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    seed_root = args.root / f"seed_{args.seed}"
    print(f"Seed root: {seed_root}")
    for filt in args.filters:
        d = seed_root / filt
        print(f"\n{filt}:")
        regenerate(d, top_n=args.top_n)
    print("\nDone.")


if __name__ == "__main__":
    main()
