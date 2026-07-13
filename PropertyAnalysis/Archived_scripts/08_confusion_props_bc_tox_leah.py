"""
PropertyAnalysis/08_confusion_props_bc_tox_leah.py

Compare physicochemical properties across the BC ToxFilter confusion-matrix cells
(TP / FP / FN / TN) on the Leah (MPNN) dataset.

Adapted from 08_crossseed_confusion_props_bc_tox.py for the single-directory Leah
predictions. The Leah `predictions.csv` already carries the `sequence` column and
the BC prediction as `pred_BC`, so there is no crosscheck join and no cross-seed
aggregation here.

Input
-----
<leah-dir>/predictions.csv  with columns:
  global_id, sequence, label, pred_BC, score_toxic_BC, threshold_BC,
  pred_META, score_toxic_META, threshold_META

Outputs
-------
<leah-dir>/confusion_props_bc_tox/
  cell_counts.csv
  metrics_with_groups.csv
  stats_TPvsFN.csv  stats_TNvsFP.csv  stats_TPvsFP.csv  stats_FNvsTN.csv
  violin_<comparison>.png    # top-N significant metrics, pairwise violin
  violin_all_groups.png      # top-N metrics, 4-group violin
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as pln

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from PropertyAnalysis._metrics_lib import (
    METRIC_COLS, compute_metrics, compare_groups,
)
from colors import TOXIC, NONTOXIC

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_LEAH_DIR = (
    _REPO / "ToxNatFilterPipeline" / "outputs_0513" / "seed_5132027"
    / "outputs_04_LEAH_mpnn"
)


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
# Data loading / cell assignment
# ---------------------------------------------------------------------------

def load_leah(leah_dir: Path) -> pd.DataFrame:
    """Load BC ToxFilter predictions + sequences from the Leah predictions.csv."""
    pred = pd.read_csv(
        leah_dir / "predictions.csv",
        usecols=["global_id", "sequence", "label", "pred_BC"],
    )
    # Drop any rows without a ground-truth label or a BC prediction.
    pred = pred.dropna(subset=["label", "pred_BC"]).copy()
    pred["label"] = pred["label"].astype(int)
    pred["pred_BC"] = pred["pred_BC"].astype(int)
    return pred


def assign_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Assign TP/FP/FN/TN from BC prediction (pred_BC) vs ground-truth label.

    label=1 / pred_BC=1 = TP (toxic correctly flagged)
    label=0 / pred_BC=1 = FP
    label=1 / pred_BC=0 = FN
    label=0 / pred_BC=0 = TN
    """
    df = df.copy()
    conditions = [
        (df["pred_BC"] == 1) & (df["label"] == 1),
        (df["pred_BC"] == 1) & (df["label"] == 0),
        (df["pred_BC"] == 0) & (df["label"] == 1),
        (df["pred_BC"] == 0) & (df["label"] == 0),
    ]
    choices = ["TP", "FP", "FN", "TN"]
    df["cell"] = np.select(conditions, choices, default="unknown")
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_pairwise(df: pd.DataFrame, stats_df: pd.DataFrame, group_col: str,
                  group_a: str, group_b: str, top_n: int, out_path: Path):
    """Pairwise violin+box for top_n significant metrics between two cells."""
    sig = stats_df[stats_df["significant"]].head(top_n)
    if sig.empty:
        print(f"    No significant metrics for {group_a} vs {group_b} — skipping plot")
        return
    top = sig["metric"].tolist()
    sub = df[df[group_col].isin([group_a, group_b])][["global_id", group_col] + top].copy()
    n_a = (sub[group_col] == group_a).sum()
    n_b = (sub[group_col] == group_b).sum()
    label_a = f"{group_a}\n(n={n_a})"
    label_b = f"{group_b}\n(n={n_b})"
    sub[group_col] = sub[group_col].map({group_a: label_a, group_b: label_b})
    sub[group_col] = pd.Categorical(sub[group_col], categories=[label_a, label_b])
    long = sub.melt(id_vars=["global_id", group_col], value_vars=top,
                    var_name="metric", value_name="value")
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


def violin_4group(df: pd.DataFrame, top_metrics: list, out_path: Path,
                  title: str, n_per_cell: dict):
    """4-group violin for the given top_metrics list, using all cells."""
    sub = df[df["cell"].isin(["TP", "FP", "FN", "TN"])][["global_id", "cell"] + top_metrics].copy()
    cell_labels = {c: f"{c}\n(n={n_per_cell.get(c, 0)})" for c in ["TP", "FP", "FN", "TN"]}
    sub["cell"] = sub["cell"].map(cell_labels)
    cell_order = [cell_labels[c] for c in ["TP", "FP", "FN", "TN"]]
    sub["cell"] = pd.Categorical(sub["cell"], categories=cell_order)

    long = sub.melt(id_vars=["global_id", "cell"], value_vars=top_metrics,
                    var_name="metric", value_name="value")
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="BC ToxFilter confusion-cell physicochemical analysis (Leah MPNN dataset)"
    )
    ap.add_argument("--leah-dir", type=Path, default=DEFAULT_LEAH_DIR,
                    help="Directory containing predictions.csv")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output dir (default: <leah-dir>/confusion_props_bc_tox)")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    out_dir = args.out_dir or (args.leah_dir / "confusion_props_bc_tox")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Leah dir:   {args.leah_dir}")
    print(f"Output dir: {out_dir}")

    df = load_leah(args.leah_dir)
    df = assign_cells(df)
    print(f"Cell counts: {df['cell'].value_counts().to_dict()}")

    df_metrics = compute_metrics(df, seq_col="sequence")
    df_metrics.to_csv(out_dir / "metrics_with_groups.csv", index=False)

    n_per_cell = df_metrics["cell"].value_counts().to_dict()
    pd.DataFrame(
        [{"cell": c, "n": n} for c, n in n_per_cell.items()]
    ).to_csv(out_dir / "cell_counts.csv", index=False)

    top_union: list[str] = []
    for group_a, group_b, _la, _lb in COMPARISONS:
        key = f"{group_a}vs{group_b}"
        print(f"  Comparing {group_a} vs {group_b} ...")
        stats = compare_groups(df_metrics, METRIC_COLS, "cell", group_a, group_b)
        if stats.empty:
            print(f"    No results (too few sequences in one cell)")
            continue
        stats.to_csv(out_dir / f"stats_{key}.csv", index=False)

        plot_pairwise(
            df_metrics, stats, "cell", group_a, group_b,
            args.top_n, out_dir / f"violin_{key}.png",
        )

        sig = stats[stats["significant"]].head(args.top_n)["metric"].tolist()
        for m in sig:
            if m not in top_union:
                top_union.append(m)

    if top_union:
        violin_4group(
            df_metrics,
            top_union[:args.top_n],
            out_dir / "violin_all_groups.png",
            title="Leah (MPNN) — BC ToxFilter: TP / FP / FN / TN",
            n_per_cell=n_per_cell,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
