"""
PropertyAnalysis/05c_groundtruth_library_analysis.py

Ground-truth physicochemical toxicity analysis using actual Acr screen labels.

Loads the full bc + meta libraries (train + test), filters to labeled rows,
and runs the same Cohen's d / FDR ranking as 05b — but on ground-truth labels
instead of model predictions.

  - bindcraft:   ~737 sequences, ~737 labeled (all bc have labels)
  - metagenomic: ~2173 sequences, ~2135 labeled

Outputs (in OUTPUT_DIR):
  metrics_groundtruth_bindcraft.csv
  metrics_groundtruth_metagenomic.csv
  stats_groundtruth_all_bc.csv
  stats_groundtruth_all_meta.csv
  top_metrics_groundtruth_all_bc.png
  top_metrics_groundtruth_all_meta.png

Usage (from repo root):
    python PropertyAnalysis/05c_groundtruth_library_analysis.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513_seed5132026"
OUTPUT_DIR = "PropertyAnalysis/outputs_physicochemical_groundtruth_GSAF"
TOP_N      = 20
# =======================================================

import os
import sys
from pathlib import Path

import polars as pl
import pandas as pd

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from PropertyAnalysis._metrics_lib import compute_metrics, compare_groups, plot_top, METRIC_COLS

OUTPUT_DIR = str(_repo_root / OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _load_library(source: str) -> pd.DataFrame:
    parts = []
    for split in ["Train", "Test"]:
        path = os.path.join(SPLITS_DIR, f"{split}_{source}.csv")
        parts.append(pl.read_csv(path).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    labeled = df["label"].notna().sum()
    print(f"  {source}: {len(df):,} total, {labeled} labeled")
    return df


print("Loading libraries ...")
bc_df   = _load_library("bindcraft")
meta_df = _load_library("metagenomic")

# Filter to labeled rows and add label_str
bc_df   = bc_df[bc_df["label"].notna()].copy()
meta_df = meta_df[meta_df["label"].notna()].copy()
bc_df["label_str"]   = bc_df["label"].astype(int).map({0: "nontoxic", 1: "toxic"})
meta_df["label_str"] = meta_df["label"].astype(int).map({0: "nontoxic", 1: "toxic"})

print(f"\nBindcraft  labeled: {len(bc_df):,}  "
      f"(toxic={( bc_df['label_str']=='toxic').sum()}, "
      f"nontoxic={(bc_df['label_str']=='nontoxic').sum()})")
print(f"Metagenomic labeled: {len(meta_df):,}  "
      f"(toxic={(meta_df['label_str']=='toxic').sum()}, "
      f"nontoxic={(meta_df['label_str']=='nontoxic').sum()})")

for source, df, tag in [
    ("bindcraft",   bc_df,   "all_bc"),
    ("metagenomic", meta_df, "all_meta"),
]:
    print(f"\n{'='*60}\n{source.upper()}  (ground truth)\n{'='*60}")

    print(f"\nComputing metrics for {len(df):,} {source} sequences ...")
    df = compute_metrics(df)

    csv_out = os.path.join(OUTPUT_DIR, f"metrics_groundtruth_{source}.csv")
    df[["ID", "sequence", "label", "label_str"] + METRIC_COLS].to_csv(csv_out, index=False)
    print(f"Saved: {csv_out}")

    stats_df = compare_groups(df, METRIC_COLS, "label_str", "toxic", "nontoxic")
    n_sig = stats_df["significant"].sum()
    print(f"\n  {n_sig}/{len(stats_df)} metrics significant (FDR<0.05)")
    top5 = stats_df[stats_df["significant"]].head(5)
    for _, row in top5.iterrows():
        print(f"    {row['metric']:30s}  d={row['cohens_d']:+.2f}  "
              f"AUC={row['auc_single_feature']:.3f}  FDR={row['p_fdr']:.2e}")

    stats_csv = os.path.join(OUTPUT_DIR, f"stats_groundtruth_{tag}.csv")
    stats_df.to_csv(stats_csv, index=False)
    print(f"  Saved: {stats_csv}")

    plot_top(df, stats_df, "label_str", "toxic", "nontoxic",
             "Toxic", "Nontoxic",
             TOP_N, os.path.join(OUTPUT_DIR, f"top_metrics_groundtruth_{tag}.png"))

print("\nDone.")
