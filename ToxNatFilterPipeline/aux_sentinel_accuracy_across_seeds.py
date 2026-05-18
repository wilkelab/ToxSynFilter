"""
ToxNatFilterPipeline/aux_sentinel_accuracy_across_seeds.py

Aggregate sentinel predictions across seeds and plot the % nontoxic predictions.
All sentinels are ground-truth nontoxic (label=0).

Usage:
    python aux_sentinel_accuracy_across_seeds.py \
      --outputs-root /path/to/outputs_0513 \
      --seeds 5132027 5132028 5132029 5132030 \
      --bc-or-meta bc \
      --precision-target 0.70 \
      --output-dir /path/to/output_plots
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import NONTOXIC, TOXIC, TOX_CM_CMAP

def load_sentinel_ground_truth(splits_dir):
    """Load labels from split data's sentinel.csv but restrict to IDs listed in sentinel_ids.csv."""
    sentinel_csv = Path(splits_dir) / "sentinel.csv"
    if not sentinel_csv.exists():
        print(f"⚠️  sentinel.csv not found at {sentinel_csv}")
        return {}

    real_sentinels_csv = Path(__file__).resolve().parent / "sentinel_ids.csv"
    if not real_sentinels_csv.exists():
        print(f"⚠️  sentinel_ids.csv not found at {real_sentinels_csv}")
        return {}

    real_ids = set(pd.read_csv(real_sentinels_csv)["ID"].str.upper().tolist())
    df = pd.read_csv(sentinel_csv)
    ground_truth = {
        row["ID"]: int(row["label"])
        for _, row in df.iterrows()
        if row["ID"].upper() in real_ids
    }
    print(f"  Loaded {len(ground_truth)} real sentinels from sentinel_ids.csv: {list(ground_truth.keys())}")
    return ground_truth

# Will be initialized in main()
SENTINEL_GROUND_TRUTH = {}
NONTOXIC_PRED = 0
TOXIC_PRED = 1
CLASS_LABELS = ["nontoxic", "toxic"]
CM_CMAPS = {"bc": TOX_CM_CMAP}


def make_cm_plot(cm, title, model_name):
    """Create confusion matrix plot using the same style as 01b_crosscheck_toxfilter.py"""
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_pct = np.divide(
        cm,
        col_sums,
        out=np.zeros_like(cm, dtype=float),
        where=col_sums != 0,
    ) * 100
    pcts = [float(cm_pct[0, 0]), float(cm_pct[0, 1]), float(cm_pct[1, 0]), float(cm_pct[1, 1])]
    cm_df = pl.DataFrame({
        "actual": [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        "predicted": [CLASS_LABELS[j] for j in [0, 1, 0, 1]],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": ["white" if p > 50 else "black" for p in pcts],
    }).with_columns([
        pl.col("count").cast(pl.Utf8).alias("count_label"),
        pl.concat_str([
            pl.lit("("),
            pl.col("percentage").round(1).cast(pl.Utf8),
            pl.lit("%)"),
        ]).alias("pct_label"),
    ])

    return (
        pln.ggplot(cm_df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="white", size=1.5)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=20)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=12, nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(CM_CMAPS[model_name], limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(title=title, x="Predicted", y="Actual", fill="% of predicted")
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    )


def load_sentinel_predictions(seed, outputs_root, head, precision_target):
    """Load sentinel_predictions CSV for a given seed, head, and precision target."""
    pct_label = f"{int(precision_target * 100):02d}pct"

    # Try multiple possible directory naming conventions
    possible_paths = [
        # New convention: seed_XXXXXX/outputs_01_AP_BC_Training_OOF/...
        (
            Path(outputs_root) /
            f"seed_{seed}" /
            f"outputs_01_AP_{head.upper()}_Training_OOF" /
            "OOF_CV" /
            f"Precision_{pct_label}" /
            f"sentinel_predictions_{head}.csv"
        ),
        # Alternative: seed_XXXXXX/outputs_01_BC_Training_OOF/...
        (
            Path(outputs_root) /
            f"seed_{seed}" /
            f"outputs_01_{head.upper()}_Training_OOF" /
            "OOF_CV" /
            f"Precision_{pct_label}" /
            f"sentinel_predictions_{head}.csv"
        ),
        # Old convention (5132026): 0513_run/just_AP_BC/outputs_revamped_OOF_multimetric_focused/...
        (
            Path(outputs_root) /
            "0513_run" /
            f"just_AP_{head.upper()}" /
            "outputs_revamped_OOF_multimetric_focused" /
            "OOF_CV" /
            f"Precision_{pct_label}" /
            f"sentinel_predictions_{head}.csv"
        ),
    ]

    for path in possible_paths:
        if path.exists():
            df = pd.read_csv(path)
            df["seed"] = seed
            return df

    return None


def compute_accuracy_per_seed(seed_data):
    """
    For a seed's sentinel predictions, compute:
    - accuracy: % correct predictions (TP + TN) / total
    - sensitivity: TP / (TP + FN) — % of true toxic correctly identified
    - specificity: TN / (TN + FP) — % of true nontoxic correctly identified
    - pct_predicted_nontoxic: % predicted as nontoxic
    """
    # Find the prediction column (it's named pred_at_t_*)
    pred_cols = [c for c in seed_data.columns if c.startswith("pred_at_t_")]
    if not pred_cols:
        return None

    pred_col = pred_cols[0]

    # Get predictions and ground truth
    predictions = seed_data['ID'].map(
        lambda x: int(seed_data[seed_data['ID'] == x][pred_col].values[0])
        if x in seed_data['ID'].values else None
    ).values
    ground_truth = seed_data['ID'].map(
        lambda x: SENTINEL_GROUND_TRUTH.get(x.upper())
    ).values

    # Filter to sentinels we have ground truth for
    valid_mask = seed_data['ID'].str.upper().isin(SENTINEL_GROUND_TRUTH.keys())
    predictions = seed_data.loc[valid_mask, pred_col].astype(int).values
    ground_truth = seed_data.loc[valid_mask, 'ID'].map(
        lambda x: SENTINEL_GROUND_TRUTH.get(x.upper())
    ).values

    if len(predictions) == 0:
        return None

    # Compute metrics
    correct = (predictions == ground_truth).sum()
    accuracy = 100.0 * correct / len(predictions)

    # Sensitivity: of the truly toxic (label=1), how many were predicted toxic
    true_toxic_mask = (ground_truth == TOXIC_PRED)
    n_true_toxic = true_toxic_mask.sum()
    tp = ((predictions == TOXIC_PRED) & true_toxic_mask).sum()
    sensitivity = 100.0 * tp / n_true_toxic if n_true_toxic > 0 else 0

    # Specificity: of the truly nontoxic (label=0), how many were predicted nontoxic
    true_nontoxic_mask = (ground_truth == NONTOXIC_PRED)
    n_true_nontoxic = true_nontoxic_mask.sum()
    tn = ((predictions == NONTOXIC_PRED) & true_nontoxic_mask).sum()
    specificity = 100.0 * tn / n_true_nontoxic if n_true_nontoxic > 0 else 0

    # Distribution of predictions
    n_pred_nontoxic = (predictions == NONTOXIC_PRED).sum()
    n_pred_toxic = (predictions == TOXIC_PRED).sum()
    pct_pred_nontoxic = 100.0 * n_pred_nontoxic / len(predictions)

    return {
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "n_correct": int(correct),
        "n_total": int(len(predictions)),
        "pct_predicted_nontoxic": float(pct_pred_nontoxic),
        "pct_predicted_toxic": 100.0 - float(pct_pred_nontoxic),
        "tp": int(tp),
        "tn": int(tn),
        "n_true_toxic": int(n_true_toxic),
        "n_true_nontoxic": int(n_true_nontoxic),
    }


def main():
    global SENTINEL_GROUND_TRUTH

    parser = argparse.ArgumentParser(
        description="Aggregate sentinel predictions across seeds and plot accuracy"
    )
    parser.add_argument("--outputs-root", required=True,
                        help="Root path containing seed_* subdirectories")
    parser.add_argument("--splits-dir", required=True,
                        help="Path to split data directory (for ground truth sentinel.csv)")
    parser.add_argument("--seeds", nargs="+", type=int, required=True,
                        help="Seed numbers to aggregate (e.g., 5132027 5132028 5132029)")
    parser.add_argument("--bc-or-meta", choices=["bc", "meta"], default="bc",
                        help="Which head to analyze")
    parser.add_argument("--precision-target", type=float, default=0.70,
                        help="Precision target used (0.70 for 70%, etc.)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for plots and summary")
    args = parser.parse_args()

    # Load ground truth sentinels
    SENTINEL_GROUND_TRUTH = load_sentinel_ground_truth(args.splits_dir)
    if not SENTINEL_GROUND_TRUTH:
        sys.exit(f"No sentinels loaded from {args.splits_dir}/sentinel.csv")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load all seeds ───────────────────────────────────────────────────────
    print(f"Loading sentinel predictions for {args.bc_or_meta.upper()} head ...")
    results_by_seed = {}
    all_dfs = []

    for seed in args.seeds:
        df = load_sentinel_predictions(
            seed, args.outputs_root, args.bc_or_meta, args.precision_target
        )
        if df is None:
            print(f"  ⚠️  Seed {seed}: predictions not found, skipping")
            continue

        print(f"  Seed {seed}: {len(df)} sentinels")
        all_dfs.append(df)

        acc = compute_accuracy_per_seed(df)
        if acc is None:
            print(f"    ⚠️  Could not compute accuracy, skipping")
            continue

        results_by_seed[seed] = acc
        print(
            f"    Accuracy: {acc['accuracy']:.1f}% | "
            f"Sensitivity: {acc['sensitivity']:.1f}% | "
            f"Specificity: {acc['specificity']:.1f}%"
        )

    if not results_by_seed:
        sys.exit("No valid predictions loaded")

    # ── Compute summary statistics ───────────────────────────────────────────
    accuracy_vals = [v["accuracy"] for v in results_by_seed.values()]
    sensitivity_vals = [v["sensitivity"] for v in results_by_seed.values()]
    specificity_vals = [v["specificity"] for v in results_by_seed.values()]
    pct_nontoxic_vals = [v["pct_predicted_nontoxic"] for v in results_by_seed.values()]

    mean_accuracy = np.mean(accuracy_vals)
    std_accuracy = np.std(accuracy_vals, ddof=1) if len(accuracy_vals) > 1 else 0
    mean_sensitivity = np.mean(sensitivity_vals)
    std_sensitivity = np.std(sensitivity_vals, ddof=1) if len(sensitivity_vals) > 1 else 0
    mean_specificity = np.mean(specificity_vals)
    std_specificity = np.std(specificity_vals, ddof=1) if len(specificity_vals) > 1 else 0
    mean_pct_nontoxic = np.mean(pct_nontoxic_vals)
    std_pct_nontoxic = np.std(pct_nontoxic_vals, ddof=1) if len(pct_nontoxic_vals) > 1 else 0

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"SUMMARY: Sentinel predictions across {len(results_by_seed)} seeds")
    print(f"{'='*70}")
    n_sentinels = len(SENTINEL_GROUND_TRUTH)
    n_toxic = sum(1 for v in SENTINEL_GROUND_TRUTH.values() if v == 1)
    n_nontoxic = n_sentinels - n_toxic
    print(f"Ground truth: {n_nontoxic} nontoxic, {n_toxic} toxic sentinels")
    print(f"Precision target: {args.precision_target:.0%}")
    print(f"\nAccuracy (% correct predictions):")
    print(f"  Mean:  {mean_accuracy:.1f}%")
    print(f"  Std:   ±{std_accuracy:.1f}%")
    print(f"  Range: {min(accuracy_vals):.1f}% - {max(accuracy_vals):.1f}%")
    print(f"\nSensitivity (% of truly toxic correctly identified):")
    print(f"  Mean:  {mean_sensitivity:.1f}%")
    print(f"  Std:   ±{std_sensitivity:.1f}%")
    print(f"\nSpecificity (% of truly nontoxic correctly identified):")
    print(f"  Mean:  {mean_specificity:.1f}%")
    print(f"  Std:   ±{std_specificity:.1f}%")
    print(f"\nPredicted Nontoxic (% of sentinels predicted as nontoxic):")
    print(f"  Mean:  {mean_pct_nontoxic:.1f}%")
    print(f"  Std:   ±{std_pct_nontoxic:.1f}%")

    # ── Create per-seed summary table ─────────────────────────────────────────
    summary_rows = []
    for seed, acc in sorted(results_by_seed.items()):
        summary_rows.append({
            "Seed": seed,
            "Accuracy": f"{acc['accuracy']:.1f}%",
            "Sensitivity": f"{acc['sensitivity']:.1f}%",
            "Specificity": f"{acc['specificity']:.1f}%",
            "Correct": f"{acc['n_correct']}/{acc['n_total']}",
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.output_dir, "sentinel_accuracy_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary table saved: {summary_path}")

    # ── Plot: Distribution of nontoxic vs toxic predictions across seeds ──────
    pct_nontoxic_per_seed = [
        results_by_seed[s]["pct_predicted_nontoxic"] for s in sorted(results_by_seed.keys())
    ]
    pct_toxic_per_seed = [
        results_by_seed[s]["pct_predicted_toxic"] for s in sorted(results_by_seed.keys())
    ]

    n_seeds = len(results_by_seed)
    plot_df = pd.DataFrame({
        "Prediction": ["Nontoxic", "Toxic"],
        "Percentage": [np.mean(pct_nontoxic_per_seed), np.mean(pct_toxic_per_seed)],
        "Std": [
            np.std(pct_nontoxic_per_seed, ddof=1) if n_seeds > 1 else 0,
            np.std(pct_toxic_per_seed, ddof=1) if n_seeds > 1 else 0,
        ],
    })

    bar_plot = (
        pln.ggplot(plot_df, pln.aes(x="Prediction", y="Percentage", fill="Prediction"))
        + pln.geom_bar(stat="identity", width=0.6)
        + pln.geom_errorbar(
            pln.aes(ymin="Percentage - Std", ymax="Percentage + Std"),
            width=0.2, size=1,
        )
        + pln.scale_fill_manual(values={"Nontoxic": NONTOXIC, "Toxic": TOXIC})
        + pln.labs(
            title=f"Sentinel prediction distribution (n={len(SENTINEL_GROUND_TRUTH)} sentinels × {n_seeds} seeds)\n"
                  f"({args.bc_or_meta.upper()} head, P{int(args.precision_target * 100)})",
            x="Predicted",
            y="Percentage (%)",
        )
        + pln.ylim(0, 105)
        + pln.theme_bw()
        + pln.theme(
            figure_size=(5, 5),
            legend_position="none",
            panel_grid_minor=pln.element_blank(),
        )
    )
    bar_path = os.path.join(args.output_dir, "sentinel_prediction_distribution.png")
    bar_plot.save(bar_path, dpi=300)
    print(f"Prediction distribution chart saved: {bar_path}")

    # ── Plot 2: Averaged confusion matrix across seeds ──────────────────────
    # Aggregate all predictions and ground truth across seeds
    all_predictions = []
    all_ground_truth = []
    for seed in sorted(results_by_seed.keys()):
        df = load_sentinel_predictions(
            seed, args.outputs_root, args.bc_or_meta, args.precision_target
        )
        if df is None:
            continue

        # Get predictions and ground truth for valid sentinels
        valid_mask = df['ID'].str.upper().isin(SENTINEL_GROUND_TRUTH.keys())
        pred_cols = [c for c in df.columns if c.startswith("pred_at_t_")]
        if pred_cols:
            pred_col = pred_cols[0]
            predictions = df.loc[valid_mask, pred_col].astype(int).values
            ground_truth = df.loc[valid_mask, 'ID'].map(
                lambda x: SENTINEL_GROUND_TRUTH.get(x.upper())
            ).values
            all_predictions.extend(predictions)
            all_ground_truth.extend(ground_truth)

    all_predictions = np.array(all_predictions)
    all_ground_truth = np.array(all_ground_truth)

    # Compute aggregated confusion matrix
    cm = confusion_matrix(all_ground_truth, all_predictions, labels=[0, 1])

    # Create and save confusion matrix plot
    cm_title = (
        f"Sentinel Confusion Matrix (Aggregated across {len(results_by_seed)} seeds)\n"
        f"({args.bc_or_meta.upper()} head, P{int(args.precision_target * 100)})"
    )
    cm_plot = make_cm_plot(cm, cm_title, args.bc_or_meta)
    cm_path = os.path.join(args.output_dir, "sentinel_confusion_matrix.png")
    cm_plot.save(cm_path, dpi=300)
    print(f"Confusion matrix saved: {cm_path}")

    # ── Save summary JSON ────────────────────────────────────────────────────
    summary_json = {
        "head": args.bc_or_meta,
        "precision_target": args.precision_target,
        "n_seeds": len(results_by_seed),
        "seeds": sorted(results_by_seed.keys()),
        "ground_truth": {
            "n_nontoxic": 6,
            "n_toxic": 2,
            "total": 8,
        },
        "accuracy": {
            "mean_pct": mean_accuracy,
            "std_pct": std_accuracy,
            "range": [min(accuracy_vals), max(accuracy_vals)],
        },
        "sensitivity": {
            "mean_pct": mean_sensitivity,
            "std_pct": std_sensitivity,
            "range": [min(sensitivity_vals), max(sensitivity_vals)],
        },
        "specificity": {
            "mean_pct": mean_specificity,
            "std_pct": std_specificity,
            "range": [min(specificity_vals), max(specificity_vals)],
        },
        "per_seed_results": {str(k): v for k, v in results_by_seed.items()},
    }
    json_path = os.path.join(args.output_dir, "sentinel_accuracy_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_json, f, indent=2)
    print(f"Summary JSON saved: {json_path}")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
