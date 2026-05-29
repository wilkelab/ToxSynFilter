"""
PropertyAnalysis/08_crossseed_confusion_props_bc_tox.py

Compare physicochemical properties across the BC ToxFilter confusion-matrix cells
(TP / FP / FN / TN) on the Bindcraft test split, averaged over the 5 training seeds.

Outputs
-------
outputs_confusion_props_bc_tox/
  cell_counts_per_seed.csv
  seed_<S>/
    metrics_with_groups.csv
    stats_TPvsFN.csv  stats_TNvsFP.csv  stats_TPvsFP.csv  stats_FNvsTN.csv
    violin_all_groups_<comparison>.png    # top-N metrics, 4-group violin
  aggregate/
    <comparison>_perseed.csv        # one row per (metric, seed)
    <comparison>_aggregated.csv     # one row per metric, mean ± SD across seeds
    <comparison>_top_metrics.png    # per-seed dots + mean±SD error bar
    <comparison>_violin_all_groups.png   # 4-group violin averaged stats, pooled seqs
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as pln

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import (
    METRIC_COLS, compute_metrics, compare_groups,
)
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
DEFAULT_SEED_ROOT = _REPO / "ToxNatFilterPipeline" / "outputs_0513"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_confusion_props_bc_tox"

def _hex6(c: str) -> str:
    """Normalise a CSS hex colour to a 6-char string (drop 8-digit alpha)."""
    c = c.strip()
    if c.startswith("#") and len(c) == 9:
        return c[:7]
    return c

CELL_COLORS = {
    "TP": _hex6(TOXIC),
    "FP": "#F4A261",   # orange
    "FN": "#E9C46A",   # yellow
    "TN": _hex6(NONTOXIC),
}

COMPARISONS = [
    ("TP", "FN", "TP", "FN"),
    ("TN", "FP", "TN", "FP"),
    ("TP", "FP", "TP", "FP"),
    ("FN", "TN", "FN", "TN"),
]

TOP_N = 20


# ---------------------------------------------------------------------------
# Per-seed helpers
# ---------------------------------------------------------------------------

def load_seed(seed: int, seed_root: Path) -> pd.DataFrame:
    """Load BC/Bindcraft predictions for one seed and attach sequences."""
    seed_dir = seed_root / f"seed_{seed}"
    cc = pd.read_csv(seed_dir / "outputs_01b_crosscheck_toxfilters" / "crosscheck_predictions.csv")
    bc = cc[(cc["model"] == "BC") & (cc["split"] == "Bindcraft")].copy()

    tc = pd.read_csv(
        seed_dir / "outputs_03_DoubleFilter_inference" / "test_combined_all_predictions.csv",
        usecols=["ID", "sequence"],
    )
    bc = bc.merge(tc, on="ID", how="left")
    if bc["sequence"].isna().any():
        raise ValueError(f"seed {seed}: {bc['sequence'].isna().sum()} rows missing sequence after join")
    return bc


def assign_cells(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    conditions = [
        (df["prediction"] == 1) & (df["label"] == 1),
        (df["prediction"] == 1) & (df["label"] == 0),
        (df["prediction"] == 0) & (df["label"] == 1),
        (df["prediction"] == 0) & (df["label"] == 0),
    ]
    choices = ["TP", "FP", "FN", "TN"]
    df["cell"] = np.select(conditions, choices, default="unknown")
    return df


def plot_pairwise(df: pd.DataFrame, stats_df: pd.DataFrame, group_col: str,
                  group_a: str, group_b: str, top_n: int, out_path: Path):
    """Pairwise violin+box for top_n significant metrics between two cells."""
    sig = stats_df[stats_df["significant"]].head(top_n)
    if sig.empty:
        print(f"    No significant metrics for {group_a} vs {group_b} — skipping plot")
        return
    top = sig["metric"].tolist()
    sub = df[df[group_col].isin([group_a, group_b])][["ID", group_col] + top].copy()
    n_a = (sub[group_col] == group_a).sum()
    n_b = (sub[group_col] == group_b).sum()
    label_a = f"{group_a}\n(n={n_a})"
    label_b = f"{group_b}\n(n={n_b})"
    sub[group_col] = sub[group_col].map({group_a: label_a, group_b: label_b})
    sub[group_col] = pd.Categorical(sub[group_col], categories=[label_a, label_b])
    long = sub.melt(id_vars=["ID", group_col], value_vars=top, var_name="metric", value_name="value")
    long["metric"] = pd.Categorical(long["metric"], categories=top)
    color_vals = {label_a: CELL_COLORS[group_a], label_b: CELL_COLORS[group_b]}
    (
        pln.ggplot(long, pln.aes(x=group_col, y="value", fill=group_col))
        + pln.geom_violin(alpha=0.75, trim=True)
        + pln.geom_boxplot(width=0.08, outlier_shape="", fill="white", color="#333333")
        + pln.scale_fill_manual(values=color_vals)
        + pln.facet_wrap("~ metric", scales="free_y", ncol=4)
        + pln.labs(x="", y="", fill="",
                   title=f"{group_a} vs {group_b}  (top {len(top)} FDR<0.05)")
        + pln.theme_minimal()
        + pln.theme(
            figure_size=(16, max(4, len(top) // 4 * 3.5)),
            axis_text_x=pln.element_text(size=8),
            strip_text=pln.element_text(size=7.5),
            legend_position="top",
        )
    ).save(out_path, dpi=200, verbose=False)
    print(f"    Saved: {out_path}")


def violin_4group(df: pd.DataFrame, top_metrics: list, out_path: Path, title: str, n_per_cell: dict):
    """4-group violin for the given top_metrics list, using all cells."""
    sub = df[df["cell"].isin(["TP", "FP", "FN", "TN"])][["ID", "cell"] + top_metrics].copy()
    # annotate labels with n
    cell_labels = {c: f"{c}\n(n={n_per_cell.get(c, 0)})" for c in ["TP", "FP", "FN", "TN"]}
    sub["cell"] = sub["cell"].map(cell_labels)
    cell_order = [cell_labels[c] for c in ["TP", "FP", "FN", "TN"]]
    sub["cell"] = pd.Categorical(sub["cell"], categories=cell_order)

    long = sub.melt(id_vars=["ID", "cell"], value_vars=top_metrics, var_name="metric", value_name="value")
    long["metric"] = pd.Categorical(long["metric"], categories=top_metrics)

    color_vals = {cell_labels[c]: CELL_COLORS[c] for c in CELL_COLORS}

    (
        pln.ggplot(long, pln.aes(x="cell", y="value", fill="cell"))
        + pln.geom_violin(alpha=0.75, trim=True)
        + pln.geom_boxplot(width=0.07, outlier_shape="", fill="white", color="#333333")
        + pln.scale_fill_manual(values=color_vals)
        + pln.facet_wrap("~ metric", scales="free_y", ncol=4)
        + pln.labs(x="", y="", fill="", title=title)
        + pln.theme_minimal()
        + pln.theme(
            figure_size=(18, max(4, len(top_metrics) // 4 * 3.5)),
            axis_text_x=pln.element_text(size=7, angle=0),
            strip_text=pln.element_text(size=7.5),
            legend_position="top",
        )
    ).save(out_path, dpi=200, verbose=False)
    print(f"    Saved: {out_path}")


def run_seed(seed: int, seed_root: Path, out_root: Path, top_n: int) -> dict:
    """Run one seed. Returns {comparison_key: stats_df}."""
    print(f"\n=== Seed {seed} ===")
    seed_out = out_root / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    df = load_seed(seed, seed_root)
    df = assign_cells(df)

    print(f"  Cell counts: {df['cell'].value_counts().to_dict()}")
    df_metrics = compute_metrics(df, seq_col="sequence")
    df_metrics.to_csv(seed_out / "metrics_with_groups.csv", index=False)

    n_per_cell = df_metrics["cell"].value_counts().to_dict()

    # Collect union of top metrics across all comparisons for the 4-group violin
    top_union: list[str] = []
    stats_results = {}

    for group_a, group_b, label_a, label_b in COMPARISONS:
        key = f"{group_a}vs{group_b}"
        print(f"  Comparing {group_a} vs {group_b} ...")
        stats = compare_groups(df_metrics, METRIC_COLS, "cell", group_a, group_b)
        if stats.empty:
            print(f"    No results (too few sequences in one cell)")
            stats_results[key] = stats
            continue
        stats["seed"] = seed
        stats.to_csv(seed_out / f"stats_{key}.csv", index=False)
        stats_results[key] = stats

        # Pairwise violin (top N significant)
        plot_pairwise(
            df_metrics, stats, "cell", group_a, group_b,
            top_n, seed_out / f"violin_{key}.png",
        )

        # Accumulate top metrics for 4-group violin
        sig = stats[stats["significant"]].head(top_n)["metric"].tolist()
        for m in sig:
            if m not in top_union:
                top_union.append(m)

    # 4-group violin for union of top metrics
    if top_union:
        violin_4group(
            df_metrics,
            top_union[:top_n],  # cap to avoid enormous figure
            seed_out / "violin_all_groups.png",
            title=f"Seed {seed} — BC ToxFilter (Bindcraft): TP / FP / FN / TN",
            n_per_cell=n_per_cell,
        )

    return stats_results, df_metrics


# ---------------------------------------------------------------------------
# Cross-seed aggregation
# ---------------------------------------------------------------------------

def aggregate(all_stats: dict[str, list], all_metrics: dict[int, pd.DataFrame],
              out_root: Path, top_n: int):
    """
    all_stats: {comparison_key: [stats_df_seed1, stats_df_seed2, ...]}
    """
    agg_out = out_root / "aggregate"
    agg_out.mkdir(parents=True, exist_ok=True)

    for key, dfs in all_stats.items():
        nonempty = [d for d in dfs if not d.empty]
        if not nonempty:
            print(f"  Aggregate {key}: no data across seeds, skipping.")
            continue

        perseed = pd.concat(nonempty, ignore_index=True)
        perseed.to_csv(agg_out / f"{key}_perseed.csv", index=False)

        agg = (
            perseed.groupby("metric")
            .agg(
                mean_cohens_d=("cohens_d", "mean"),
                std_cohens_d=("cohens_d", "std"),
                mean_abs_cohens_d=("abs_cohens_d", "mean"),
                std_abs_cohens_d=("abs_cohens_d", "std"),
                mean_auc=("auc_single_feature", "mean"),
                std_auc=("auc_single_feature", "std"),
                n_seeds_significant=("significant", "sum"),
                n_seeds=("seed", "count"),
            )
            .reset_index()
            .sort_values("mean_abs_cohens_d", ascending=False)
        )
        agg.to_csv(agg_out / f"{key}_aggregated.csv", index=False)
        print(f"  Aggregate {key}: {len(agg)} metrics, top = {agg['metric'].iloc[0] if len(agg) else 'n/a'}")

        # Error-bar plot (mean ± SD Cohen's d per metric, top N)
        top = agg.head(top_n)["metric"].tolist()
        if not top:
            continue
        plot_df = perseed[perseed["metric"].isin(top)].copy()
        plot_df["metric"] = pd.Categorical(plot_df["metric"], categories=top)
        agg_sub = agg[agg["metric"].isin(top)].copy()
        agg_sub["metric"] = pd.Categorical(agg_sub["metric"], categories=top)

        (
            pln.ggplot()
            + pln.geom_jitter(
                pln.aes(x="metric", y="cohens_d"),
                data=plot_df, alpha=0.5, size=1.5, width=0.2, color="#888888",
            )
            + pln.geom_pointrange(
                pln.aes(x="metric", y="mean_cohens_d",
                        ymin="mean_cohens_d - std_cohens_d",
                        ymax="mean_cohens_d + std_cohens_d"),
                data=agg_sub, size=0.8, color="#222222",
            )
            + pln.geom_hline(yintercept=0, linetype="dashed", color="#aaaaaa")
            + pln.labs(
                x="", y="Cohen's d (positive = group_a > group_b)",
                title=f"{key} — BC ToxFilter (Bindcraft): mean ± SD across {len(nonempty)} seeds",
            )
            + pln.theme_minimal()
            + pln.theme(
                figure_size=(max(10, len(top) * 0.55), 5),
                axis_text_x=pln.element_text(angle=45, ha="right", size=8),
            )
        ).save(agg_out / f"{key}_top_metrics.png", dpi=200, verbose=False)
        print(f"    Saved: {agg_out / f'{key}_top_metrics.png'}")

    # 4-group aggregate violin: pool sequences across all seeds (noting caveat),
    # take top-N metrics by mean |Cohen's d| from TP-vs-FN (primary comparison)
    primary_key = "TPvsFN"
    if primary_key in all_stats:
        nonempty = [d for d in all_stats[primary_key] if not d.empty]
        if nonempty:
            agg_primary = pd.concat(nonempty, ignore_index=True).groupby("metric")["abs_cohens_d"].mean()
            top_primary = agg_primary.nlargest(top_n).index.tolist()

            # Pool cached per-seed metric DataFrames (no re-computation)
            pool_frames = []
            for seed, df_m in all_metrics.items():
                slim = df_m[["ID", "cell"] + [c for c in METRIC_COLS if c in df_m.columns]].copy()
                slim["seed"] = seed
                pool_frames.append(slim)
            if pool_frames:
                pooled = pd.concat(pool_frames, ignore_index=True)
                n_per_cell = pooled["cell"].value_counts().to_dict()
                violin_4group(
                    pooled,
                    [m for m in top_primary if m in pooled.columns],
                    agg_out / f"{primary_key}_violin_all_groups_pooled.png",
                    title=f"BC ToxFilter (Bindcraft): TP / FP / FN / TN — pooled {len(pool_frames)} seeds (caution: different models)",
                    n_per_cell=n_per_cell,
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="BC ToxFilter confusion-cell physicochemical analysis (cross-seed)")
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--seed-root", type=Path, default=DEFAULT_SEED_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {args.out_dir}")
    print(f"Seeds: {args.seeds}")
    print(f"Seed root: {args.seed_root}")

    all_stats: dict[str, list] = {f"{a}vs{b}": [] for a, b, *_ in COMPARISONS}
    all_metrics: dict[int, pd.DataFrame] = {}
    cell_count_rows = []

    for seed in args.seeds:
        stats_results, df_metrics = run_seed(seed, args.seed_root, args.out_dir, args.top_n)
        for key, st in stats_results.items():
            all_stats[key].append(st)
        all_metrics[seed] = df_metrics

        for cell, cnt in df_metrics["cell"].value_counts().items():
            cell_count_rows.append({"seed": seed, "cell": cell, "n": cnt})

    pd.DataFrame(cell_count_rows).to_csv(args.out_dir / "cell_counts_per_seed.csv", index=False)
    print(f"\nCell counts saved: {args.out_dir / 'cell_counts_per_seed.csv'}")

    print("\nAggregating across seeds ...")
    aggregate(all_stats, all_metrics, args.out_dir, args.top_n)

    print("\nDone.")


if __name__ == "__main__":
    main()
