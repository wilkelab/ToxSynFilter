"""
holdoutDoubleFilter_revamped/02_seed_sensitivity.py

Runs the full 00 → 01 pipeline across 5 seeds to show conclusion stability.
Results are logged per seed; the summary shows median ± IQR for key metrics.

Do NOT use this to pick a seed. If IQR > 0.1 for precision at locked threshold,
the validation set may be too small and Option B (OOF) becomes the preferred result.

Usage:
    python 02_seed_sensitivity.py
    python 02_seed_sensitivity.py --splits-base /tmp/sens_splits --output-dir outputs_seed_sensitivity
"""

# ==================== CONFIGURATION ====================
SEEDS = [4152026, 4152027, 4152028, 4152029, 4152030]
INPUT_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
UNIREF_CSV  = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"
SPLITS_BASE = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_sens"
MODELS_BASE = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_sens"
OUTPUT_DIR  = "outputs_seed_sensitivity"
# =======================================================

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC

_parser = argparse.ArgumentParser()
_parser.add_argument("--seeds",       nargs="+", type=int, default=SEEDS)
_parser.add_argument("--splits-base", default=SPLITS_BASE)
_parser.add_argument("--models-base", default=MODELS_BASE)
_parser.add_argument("--output-dir",  default=OUTPUT_DIR)
_args, _ = _parser.parse_known_args()
SEEDS       = _args.seeds
SPLITS_BASE = _args.splits_base
MODELS_BASE = _args.models_base
OUTPUT_DIR  = _args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)

THIS_DIR = Path(__file__).resolve().parent


def run_seed(seed):
    splits_dir = f"{SPLITS_BASE}_seed{seed}"
    models_dir = f"{MODELS_BASE}_seed{seed}"
    out_dir_a  = os.path.join(OUTPUT_DIR, f"optionA_seed{seed}")
    os.makedirs(out_dir_a, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    print(f"\n{'#'*60}\nSEED {seed}\n{'#'*60}")

    # Step 1: cluster + split
    split_cmd = [
        sys.executable, str(THIS_DIR / "00_cluster_and_split.py"),
        "--output-dir", splits_dir,
        "--seed", str(seed),
        "--input", INPUT_CSV,
        "--uniref", UNIREF_CSV,
    ]
    print(f"  Running 00_cluster_and_split.py ...")
    result = subprocess.run(split_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR in 00_cluster_and_split.py (seed={seed}):")
        print(result.stderr[-2000:])
        return None
    print(result.stdout[-1000:])

    # Step 2: train Option A
    train_cmd = [
        sys.executable, str(THIS_DIR / "01_train_toxfilter_optionA.py"),
        "--splits-dir", splits_dir,
        "--output-dir", out_dir_a,
        "--models-dir", models_dir,
        "--seed", str(seed),
    ]
    print(f"  Running 01_train_toxfilter_optionA.py ...")
    result = subprocess.run(train_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR in 01_train_toxfilter_optionA.py (seed={seed}):")
        print(result.stderr[-2000:])
        return None
    print(result.stdout[-500:])

    # Read test eval summary
    summary_path = os.path.join(out_dir_a, "test_eval_summary.csv")
    if not os.path.exists(summary_path):
        print(f"  WARNING: test_eval_summary.csv not found for seed {seed}")
        return None
    df = pd.read_csv(summary_path)
    df["seed"] = seed

    # Read sentinel scores
    sentinel_rows = []
    for split_name in ["metagenomic", "bindcraft"]:
        sent_path = os.path.join(out_dir_a, f"sentinel_scores_{split_name}.csv")
        if os.path.exists(sent_path):
            s = pd.read_csv(sent_path)
            s["split_name"] = split_name
            s["seed"] = seed
            sentinel_rows.append(s)

    return {"eval": df, "sentinel": pd.concat(sentinel_rows) if sentinel_rows else pd.DataFrame()}


# ── Run all seeds ──────────────────────────────────────────────────────────────
all_eval   = []
all_sent   = []

for seed in SEEDS:
    result = run_seed(seed)
    if result is None:
        print(f"  Skipping seed {seed} due to errors.")
        continue
    all_eval.append(result["eval"])
    if not result["sentinel"].empty:
        all_sent.append(result["sentinel"])

if not all_eval:
    sys.exit("No seeds completed successfully.")

eval_df = pd.concat(all_eval, ignore_index=True)
eval_df.to_csv(os.path.join(OUTPUT_DIR, "all_seeds_eval.csv"), index=False)

# ── Summary: median ± IQR ─────────────────────────────────────────────────────
key_metrics = ["precision", "recall", "f05", "mcc", "avg_precision", "roc_auc", "threshold"]
summary_rows = []
for trained_on in eval_df["trained_on"].unique():
    for thresh_label in eval_df["threshold_label"].unique():
        sub = eval_df[(eval_df["trained_on"] == trained_on) & (eval_df["threshold_label"] == thresh_label)]
        row = {"trained_on": trained_on, "threshold_label": thresh_label, "n_seeds": len(sub)}
        for m in key_metrics:
            if m not in sub.columns:
                continue
            vals = sub[m].dropna().values
            row[f"{m}_median"] = float(np.median(vals))
            row[f"{m}_iqr"]    = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "seed_sensitivity_summary.csv"), index=False)

print(f"\n{'='*60}\nSEED SENSITIVITY SUMMARY\n{'='*60}")
locked_summary = summary_df[summary_df["threshold_label"] == "locked"]
if len(locked_summary) > 0:
    print(locked_summary[["trained_on", "n_seeds", "precision_median", "precision_iqr",
                            "recall_median", "recall_iqr", "threshold_median", "threshold_iqr"]].to_string(index=False))
    for _, row in locked_summary.iterrows():
        if row.get("precision_iqr", 0) > 0.1:
            print(f"\n  *** WARNING: precision IQR > 0.1 for {row['trained_on']} "
                  f"({row['precision_iqr']:.3f}). Consider using Option B (OOF) as primary result. ***")

# Sentinel count distribution
if all_sent:
    sent_df = pd.concat(all_sent, ignore_index=True)
    sent_df.to_csv(os.path.join(OUTPUT_DIR, "all_seeds_sentinel.csv"), index=False)
    print(f"\n  Sentinel retained count (pred@default=0 = nontoxic) per seed × split:")
    for split_name in sent_df["split_name"].unique():
        sub = sent_df[sent_df["split_name"] == split_name]
        retained_per_seed = sub.groupby("seed")["pred_0.5"].apply(lambda x: (x == 0).sum())
        print(f"    {split_name}: median={retained_per_seed.median():.1f}  "
              f"IQR={retained_per_seed.quantile(0.75)-retained_per_seed.quantile(0.25):.1f}")

# Threshold distribution plot
locked_all = eval_df[eval_df["threshold_label"] == "locked"]
if len(locked_all) > 0:
    (
        pln.ggplot(pl.from_pandas(locked_all), pln.aes(x="threshold", fill="trained_on"))
        + pln.geom_histogram(binwidth=0.02, position="dodge", alpha=0.7)
        + pln.scale_fill_manual(values={"metagenomic": NONTOXIC, "bindcraft": TOXIC})
        + pln.labs(title="Locked threshold distribution across seeds",
                   x="Threshold", y="Count", fill="Trained on")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(os.path.join(OUTPUT_DIR, "threshold_distribution.png"), dpi=300)

print(f"\nDone. Results saved to {OUTPUT_DIR}")
