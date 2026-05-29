"""
PropertyAnalysis/08_crossseed_confusion_props_natfilter.py

Compare physicochemical properties across the 9 cells of the NatFilter 3×3
confusion matrix (actual source class × predicted source class) on the test set,
averaged over the 5 training seeds.

Data source: test_combined_all_predictions.csv (test-set NatFilter predictions,
NOT OOF training predictions — no per-sequence OOF file exists in outputs_02_natfilter_OOF/).

Cell naming convention: "<actual>_<predicted>", e.g. "bc_bc" = BindCraft actual,
BindCraft predicted.

Paper-relevant comparisons:
  1. meta_bc  vs bc_bc   — metagenomics that look like BC vs true BC (why does meta look designed?)
  2. bc_meta  vs meta_meta — BC sequences that look natural vs true natural (what makes 5 BC seqs pass?)
  3. bc_bc    vs meta_meta — diagonal: correctly classified BC vs correctly classified meta (main separation)
  4. uniref_meta vs meta_meta — UniRef that passes naturalness vs true metagenomic
  5. meta_uniref vs uniref_uniref — metagenomic classified as UniRef vs true UniRef

All cells are kept regardless of n (small off-diagonals are the focus; Mann-Whitney handles small n).
Cell counts are logged per seed.

Outputs
-------
outputs_confusion_props_natfilter_test/
  cell_counts_per_seed.csv
  seed_<S>/
    metrics_with_groups.csv
    stats_<comparison>.csv  (for each comparison)
    violin_<comparison>.png
    violin_all_groups.png   (top-N across comparisons; 4-group subset if applicable)
  aggregate/
    <comparison>_perseed.csv
    <comparison>_aggregated.csv
    <comparison>_top_metrics.png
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
from colors import GENERATED, NATURAL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
DEFAULT_SEED_ROOT = _REPO / "ToxNatFilterPipeline" / "outputs_0513"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_confusion_props_natfilter_test"


def _hex6(c: str) -> str:
    c = c.strip()
    if c.startswith("#") and len(c) == 9:
        return c[:7]
    return c


# Colors for cells: actual class drives hue, predicted drives shade
_CELL_COLORS = {
    "bindcraft_bindcraft":        _hex6(GENERATED),  # true BC — salmon
    "bindcraft_metagenomic":      "#F7CAC9",          # BC predicted as meta — light salmon
    "bindcraft_uniref":           "#FADBD8",          # BC predicted as uniref
    "metagenomic_bindcraft":      "#A8D8EA",          # meta predicted as BC — light teal
    "metagenomic_metagenomic":    _hex6(NATURAL),     # true meta — teal
    "metagenomic_uniref":         "#C7EBF0",          # meta predicted as uniref
    "uniref_bindcraft":           "#DDA0DD",          # uniref predicted as BC
    "uniref_metagenomic":         "#C3B1E1",          # uniref predicted as meta
    "uniref_uniref":              "#E8E8E8",          # true uniref — grey
}

# Paper-relevant pairwise comparisons: (cell_a, cell_b, short_label)
# Cell names use full class names: metagenomic/bindcraft/uniref
COMPARISONS = [
    ("metagenomic_bindcraft",  "bindcraft_bindcraft",         "meta_bc_vs_bc_bc"),
    ("bindcraft_metagenomic",  "metagenomic_metagenomic",     "bc_meta_vs_meta_meta"),
    ("bindcraft_bindcraft",    "metagenomic_metagenomic",     "bc_bc_vs_meta_meta"),
    ("uniref_metagenomic",     "metagenomic_metagenomic",     "uniref_meta_vs_meta_meta"),
    ("metagenomic_uniref",     "uniref_uniref",               "meta_uniref_vs_uniref_uniref"),
]

TOP_N = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_seed(seed: int, seed_root: Path) -> pd.DataFrame:
    """Load NatFilter test-set predictions for one seed."""
    seed_dir = seed_root / f"seed_{seed}"
    tc = pd.read_csv(
        seed_dir / "outputs_03_DoubleFilter_inference" / "test_combined_all_predictions.csv",
        usecols=["ID", "sequence", "source_class", "pred_nat_str"],
    )
    tc["cell"] = tc["source_class"].str.lower() + "_" + tc["pred_nat_str"].str.lower()
    return tc


def plot_pairwise(df: pd.DataFrame, stats_df: pd.DataFrame,
                  cell_a: str, cell_b: str, top_n: int, out_path: Path):
    sig = stats_df[stats_df["significant"]].head(top_n)
    if sig.empty:
        print(f"    No significant metrics for {cell_a} vs {cell_b} — skipping plot")
        return
    top = sig["metric"].tolist()
    sub = df[df["cell"].isin([cell_a, cell_b])][["ID", "cell"] + top].copy()
    n_a = (sub["cell"] == cell_a).sum()
    n_b = (sub["cell"] == cell_b).sum()
    la = f"{cell_a}\n(n={n_a})"
    lb = f"{cell_b}\n(n={n_b})"
    sub["cell"] = sub["cell"].map({cell_a: la, cell_b: lb})
    sub["cell"] = pd.Categorical(sub["cell"], categories=[la, lb])
    long = sub.melt(id_vars=["ID", "cell"], value_vars=top, var_name="metric", value_name="value")
    long["metric"] = pd.Categorical(long["metric"], categories=top)
    color_a = _CELL_COLORS.get(cell_a, "#888888")
    color_b = _CELL_COLORS.get(cell_b, "#aaaaaa")
    (
        pln.ggplot(long, pln.aes(x="cell", y="value", fill="cell"))
        + pln.geom_violin(alpha=0.75, trim=True)
        + pln.geom_boxplot(width=0.08, outlier_shape="", fill="white", color="#333333")
        + pln.scale_fill_manual(values={la: color_a, lb: color_b})
        + pln.facet_wrap("~ metric", scales="free_y", ncol=4)
        + pln.labs(x="", y="", fill="", title=f"{cell_a} vs {cell_b}  (top {len(top)} FDR<0.05)")
        + pln.theme_minimal()
        + pln.theme(
            figure_size=(16, max(4, len(top) // 4 * 3.5)),
            axis_text_x=pln.element_text(size=8),
            strip_text=pln.element_text(size=7.5),
            legend_position="top",
        )
    ).save(out_path, dpi=200, verbose=False)
    print(f"    Saved: {out_path}")


def violin_multigroup(df: pd.DataFrame, cells: list, top_metrics: list,
                      out_path: Path, title: str):
    """Violin for an arbitrary set of cells, showing top_metrics."""
    present = [c for c in cells if c in df["cell"].unique()]
    if not present:
        return
    sub = df[df["cell"].isin(present)][["ID", "cell"] + top_metrics].copy()
    n_per = sub["cell"].value_counts().to_dict()
    cell_labels = {c: f"{c}\n(n={n_per.get(c, 0)})" for c in present}
    sub["cell"] = sub["cell"].map(cell_labels)
    sub["cell"] = pd.Categorical(sub["cell"], categories=[cell_labels[c] for c in present])
    long = sub.melt(id_vars=["ID", "cell"], value_vars=top_metrics, var_name="metric", value_name="value")
    long["metric"] = pd.Categorical(long["metric"], categories=top_metrics)
    color_vals = {cell_labels[c]: _CELL_COLORS.get(c, "#888888") for c in present}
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
            axis_text_x=pln.element_text(size=7),
            strip_text=pln.element_text(size=7.5),
            legend_position="top",
        )
    ).save(out_path, dpi=200, verbose=False)
    print(f"    Saved: {out_path}")


def run_seed(seed: int, seed_root: Path, out_root: Path, top_n: int):
    print(f"\n=== Seed {seed} ===")
    seed_out = out_root / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    df = load_seed(seed, seed_root)
    print(f"  Cell counts:\n{df['cell'].value_counts().to_string()}")

    df_metrics = compute_metrics(df, seq_col="sequence")
    df_metrics.to_csv(seed_out / "metrics_with_groups.csv", index=False)

    top_union: list[str] = []
    stats_results = {}

    for cell_a, cell_b, key in COMPARISONS:
        print(f"  Comparing {cell_a} vs {cell_b} ...")
        n_a = (df_metrics["cell"] == cell_a).sum()
        n_b = (df_metrics["cell"] == cell_b).sum()
        print(f"    n_{cell_a}={n_a}, n_{cell_b}={n_b}")

        stats = compare_groups(df_metrics, METRIC_COLS, "cell", cell_a, cell_b)
        if stats.empty:
            print(f"    No results (n<5 in at least one cell)")
            stats_results[key] = stats
            continue
        stats["seed"] = seed
        stats["n_a"] = n_a
        stats["n_b"] = n_b
        stats.to_csv(seed_out / f"stats_{key}.csv", index=False)
        stats_results[key] = stats

        plot_pairwise(df_metrics, stats, cell_a, cell_b,
                      top_n, seed_out / f"violin_{key}.png")

        for m in stats[stats["significant"]].head(top_n)["metric"].tolist():
            if m not in top_union:
                top_union.append(m)

    # All 3 diagonal cells in one overview violin (top-N union of significant)
    if top_union:
        violin_multigroup(
            df_metrics,
            cells=["bindcraft_bindcraft", "metagenomic_metagenomic", "uniref_uniref"],
            top_metrics=top_union[:top_n],
            out_path=seed_out / "violin_diagonal_cells.png",
            title=f"Seed {seed} — NatFilter diagonals: correctly classified sequences",
        )

    return stats_results, df_metrics


# ---------------------------------------------------------------------------
# Cross-seed aggregation
# ---------------------------------------------------------------------------

def aggregate(all_stats: dict, all_metrics: dict, out_root: Path, top_n: int):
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

        top = agg.head(top_n)["metric"].tolist()
        if not top:
            continue
        plot_df = perseed[perseed["metric"].isin(top)].copy()
        plot_df["metric"] = pd.Categorical(plot_df["metric"], categories=top)
        agg_sub = agg[agg["metric"].isin(top)].copy()
        agg_sub["metric"] = pd.Categorical(agg_sub["metric"], categories=top)

        (
            pln.ggplot()
            + pln.geom_jitter(pln.aes(x="metric", y="cohens_d"),
                               data=plot_df, alpha=0.5, size=1.5, width=0.2, color="#888888")
            + pln.geom_pointrange(
                pln.aes(x="metric", y="mean_cohens_d",
                        ymin="mean_cohens_d - std_cohens_d",
                        ymax="mean_cohens_d + std_cohens_d"),
                data=agg_sub, size=0.8, color="#222222",
            )
            + pln.geom_hline(yintercept=0, linetype="dashed", color="#aaaaaa")
            + pln.labs(
                x="", y="Cohen's d",
                title=f"{key} — NatFilter: mean ± SD across {len(nonempty)} seeds",
            )
            + pln.theme_minimal()
            + pln.theme(
                figure_size=(max(10, len(top) * 0.55), 5),
                axis_text_x=pln.element_text(angle=45, ha="right", size=8),
            )
        ).save(agg_out / f"{key}_top_metrics.png", dpi=200, verbose=False)
        print(f"    Saved: {agg_out / f'{key}_top_metrics.png'}")

    # Aggregate diagonal violin (primary comparison: bc_bc vs meta_meta)
    primary_key = "bc_bc_vs_meta_meta"
    if primary_key in all_stats:
        nonempty = [d for d in all_stats[primary_key] if not d.empty]
        if nonempty:
            agg_primary = pd.concat(nonempty, ignore_index=True).groupby("metric")["abs_cohens_d"].mean()
            top_primary = agg_primary.nlargest(top_n).index.tolist()

            pool_frames = []
            for seed, df_m in all_metrics.items():
                slim = df_m[["ID", "cell"] + [c for c in METRIC_COLS if c in df_m.columns]].copy()
                slim["seed"] = seed
                pool_frames.append(slim)
            if pool_frames:
                pooled = pd.concat(pool_frames, ignore_index=True)
                violin_multigroup(
                    pooled,
                    cells=["bindcraft_bindcraft", "metagenomic_metagenomic", "uniref_uniref"],
                    top_metrics=[m for m in top_primary if m in pooled.columns],
                    out_path=agg_out / "diagonal_violin_pooled.png",
                    title=f"NatFilter diagonals — pooled {len(pool_frames)} seeds (caution: different models)",
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="NatFilter 3x3 confusion-cell physicochemical analysis (cross-seed)")
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--seed-root", type=Path, default=DEFAULT_SEED_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {args.out_dir}")
    print(f"Seeds: {args.seeds}")

    all_stats = {key: [] for _, _, key in COMPARISONS}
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
