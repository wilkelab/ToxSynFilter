"""
holdoutDoubleFilter_revamped/02_seed_sensitivity.py

Runs the full 00 → 01 pipeline across multiple seeds to show conclusion stability.
Results are logged per seed; the summary shows median ± IQR per precision target.

Do NOT use this to pick a seed. High IQR (> 0.1) for precision at a given target
threshold suggests that target may be unreliable and a different target should be
preferred, or that training data is too small for a robust threshold.

Usage:
    python 02_seed_sensitivity.py
    python 02_seed_sensitivity.py --seeds 4152026 4152027 --head bc
    python 02_seed_sensitivity.py --splits-base /tmp/sens_splits --output-dir outputs_seed_sensitivity
"""

# ==================== CONFIGURATION ====================
SEEDS       = [4152026, 4152027, 4152028, 4152029, 4152030]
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
_parser.add_argument("--head",        default="bc", choices=["bc", "meta", "both"],
                     help="Which head(s) to train per seed.")
_parser.add_argument("--include-metagenomic", action="store_true",
                     help="Shorthand for --head both.")
_parser.add_argument("--splits-base", default=SPLITS_BASE)
_parser.add_argument("--models-base", default=MODELS_BASE)
_parser.add_argument("--output-dir",  default=OUTPUT_DIR)
_args, _ = _parser.parse_known_args()
SEEDS       = _args.seeds
SPLITS_BASE = _args.splits_base
MODELS_BASE = _args.models_base
OUTPUT_DIR  = _args.output_dir

_head = _args.head
if _args.include_metagenomic:
    _head = "both"

os.makedirs(OUTPUT_DIR, exist_ok=True)

THIS_DIR = Path(__file__).resolve().parent


def run_seed(seed):
    splits_dir = f"{SPLITS_BASE}_seed{seed}"
    models_dir = f"{MODELS_BASE}_seed{seed}"
    out_dir    = os.path.join(OUTPUT_DIR, f"oof_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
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

    # Step 2: OOF training
    train_cmd = [
        sys.executable, str(THIS_DIR / "01_train_toxfilter_oof.py"),
        "--splits-dir", splits_dir,
        "--output-dir", out_dir,
        "--models-dir", models_dir,
        "--seed",       str(seed),
        "--head",       _head,
    ]
    print(f"  Running 01_train_toxfilter_oof.py ...")
    result = subprocess.run(train_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR in 01_train_toxfilter_oof.py (seed={seed}):")
        print(result.stderr[-2000:])
        return None
    print(result.stdout[-500:])

    # Collect thresholds_summary per head
    label_map = {"bc": "bindcraft", "meta": "metagenomic", "both": "both"}
    heads_run = ["bindcraft", "metagenomic"] if _head == "both" else \
                [{"bc": "bindcraft", "meta": "metagenomic"}[_head]]
    short_map = {"bindcraft": "bc", "metagenomic": "meta"}

    thresh_dfs = []
    sent_dfs   = []
    for head_name in heads_run:
        short = short_map[head_name]
        summary_path = os.path.join(out_dir, "OOF_CV", f"thresholds_summary_{short}.csv")
        if not os.path.exists(summary_path):
            print(f"  WARNING: thresholds_summary_{short}.csv not found for seed {seed}")
            continue
        df = pd.read_csv(summary_path)
        df["seed"]      = seed
        df["head"]      = head_name
        thresh_dfs.append(df)

        # Sentinel scores (BC head only)
        sent_path = os.path.join(out_dir, "OOF_CV", f"sentinel_scores_{short}.csv")
        if os.path.exists(sent_path):
            s = pd.read_csv(sent_path)
            s["seed"] = seed
            s["head"] = head_name
            sent_dfs.append(s)

    if not thresh_dfs:
        return None
    return {
        "thresh": pd.concat(thresh_dfs, ignore_index=True),
        "sentinel": pd.concat(sent_dfs) if sent_dfs else pd.DataFrame(),
    }


# ── Run all seeds ──────────────────────────────────────────────────────────────
all_thresh = []
all_sent   = []

for seed in SEEDS:
    result = run_seed(seed)
    if result is None:
        print(f"  Skipping seed {seed} due to errors.")
        continue
    all_thresh.append(result["thresh"])
    if not result["sentinel"].empty:
        all_sent.append(result["sentinel"])

if not all_thresh:
    sys.exit("No seeds completed successfully.")

thresh_df = pd.concat(all_thresh, ignore_index=True)
thresh_df.to_csv(os.path.join(OUTPUT_DIR, "all_seeds_thresholds.csv"), index=False)

# ── Summary: median ± IQR per precision target × head ─────────────────────────
key_metrics = ["t_p", "oof_prec", "oof_rec", "oof_n_pred", "test_prec", "test_rec", "test_n_pred"]
summary_rows = []

for head_name in thresh_df["head"].unique():
    for target_p in sorted(thresh_df["target_p"].unique()):
        sub = thresh_df[(thresh_df["head"] == head_name) & (thresh_df["target_p"] == target_p)]
        row = {
            "head": head_name, "target_p": target_p,
            "n_seeds": len(sub),
            "n_unreachable": int(sub["unreachable"].sum()),
        }
        for m in key_metrics:
            if m not in sub.columns:
                continue
            vals = sub[m].dropna().values
            row[f"{m}_median"] = float(np.median(vals)) if len(vals) else float("nan")
            row[f"{m}_iqr"]    = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) > 1 else float("nan")
        summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUTPUT_DIR, "seed_sensitivity_summary.csv"), index=False)

print(f"\n{'='*60}\nSEED SENSITIVITY SUMMARY\n{'='*60}")
for head_name in summary_df["head"].unique():
    sub = summary_df[summary_df["head"] == head_name]
    print(f"\n  Head: {head_name}")
    cols_to_show = ["target_p", "n_seeds", "n_unreachable",
                    "t_p_median", "t_p_iqr", "test_prec_median", "test_prec_iqr"]
    cols_present = [c for c in cols_to_show if c in sub.columns]
    print(sub[cols_present].to_string(index=False))
    # Warn on high IQR
    for _, row in sub.iterrows():
        if row.get("test_prec_iqr", 0) > 0.1:
            print(f"  *** WARNING: test_prec IQR > 0.1 for {head_name} @ {row['target_p']:.0%} "
                  f"({row['test_prec_iqr']:.3f}). This precision target may be unstable. ***")

# Threshold distribution plot — faceted by precision target
thresh_reachable = thresh_df[~thresh_df["unreachable"]]
if len(thresh_reachable) > 0:
    thresh_reachable = thresh_reachable.copy()
    thresh_reachable["target_label"] = thresh_reachable["target_p"].apply(lambda x: f"{x:.0%}")
    (
        pln.ggplot(pl.from_pandas(thresh_reachable),
                   pln.aes(x="t_p", fill="head"))
        + pln.geom_histogram(binwidth=0.02, position="dodge", alpha=0.7)
        + pln.facet_wrap("target_label", ncol=3)
        + pln.scale_fill_manual(values={"bindcraft": TOXIC, "metagenomic": NONTOXIC})
        + pln.labs(title="OOF threshold distribution across seeds (per precision target)",
                   x="Threshold (t_p)", y="Count", fill="Head")
        + pln.theme_bw()
        + pln.theme(figure_size=(10, 8))
    ).save(os.path.join(OUTPUT_DIR, "threshold_distribution.png"), dpi=300)

# Sentinel retention — count pred=0 (nontoxic) per (seed, head) from sentinel_scores
# (raw scores; per-precision filtering is done separately if needed)
if all_sent:
    sent_df = pd.concat(all_sent, ignore_index=True)
    sent_df.to_csv(os.path.join(OUTPUT_DIR, "all_seeds_sentinel_scores.csv"), index=False)
    print(f"\n  Sentinel scores concatenated across {len(SEEDS)} seeds.")
    print(f"  (Per-precision sentinel predictions are in each seed's OOF_CV/Precision_*/ dirs)")

print(f"\nDone. Results saved to {OUTPUT_DIR}")
