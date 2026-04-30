"""
PropertyAnalysis/05b_full_library_analysis.py

Same physicochemical comparison as 05_, but run on the FULL libraries
(train + test combined) for better statistical power:
  - bcmodel  predictions on ALL bindcraft  sequences (592 train + 145 test = 737)
  - natmodel predictions on ALL metagenomic sequences (1736 train + 437 test = 2173)

Note: model predictions on training data are not held-out, so this is purely
for characterising physicochemical properties of sequences the model calls
toxic vs nontoxic — not for evaluating model accuracy.

Outputs (in OUTPUT_DIR):
  metrics_all_bc.csv               — 737 bc sequences + metrics + predictions
  metrics_all_meta.csv             — 2173 meta sequences + metrics + predictions
  stats_bcmodel_all_bc.csv         — ranked metrics: toxic vs nontoxic (bc)
  stats_natmodel_all_meta.csv      — ranked metrics: toxic vs nontoxic (meta)
  top_metrics_all_bc.png
  top_metrics_all_meta.png

Point 06_figure_model_comparison.py at the two stats CSVs above.

Usage (from repo root):
    python PropertyAnalysis/05b_full_library_analysis.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR  = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_30pct"
MODELS_DIR  = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
OUTPUT_DIR  = "PropertyAnalysis/outputs_physicochemical_groundTruth"
TOP_N       = 20
N_PCA       = 20
N_EMBED     = 960
# =======================================================

import os
import pickle
import sys
from pathlib import Path

import polars as pl
import pandas as pd

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))
from colors import NATURAL, GENERATED
from PropertyAnalysis._metrics_lib import compute_metrics, compare_groups, plot_top, METRIC_COLS

OUTPUT_DIR = str(_repo_root / OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_cols = [f"column_{i}" for i in range(N_EMBED)]

# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------

def _load(name):
    with open(os.path.join(MODELS_DIR, name), "rb") as f:
        return pickle.load(f)

print("Loading models ...")
tox_bc  = _load(f"toxfilter_bindcraft_pca20.pkl")
tox_nat = _load(f"toxfilter_metagenomic_pca20.pkl")

def _predict(bundle, X):
    return bundle["clf"].predict(bundle["pca"].transform(X))

# ---------------------------------------------------------------------------
# Load and concatenate train + test per library
# ---------------------------------------------------------------------------

def _load_library(source: str) -> pd.DataFrame:
    parts = []
    for split in ["Train", "Test"]:
        path = os.path.join(SPLITS_DIR, f"{split}_{source}.csv")
        parts.append(pl.read_csv(path).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    print(f"  {source}: {len(df):,} sequences  "
          f"(labeled: {df['label'].notna().sum()})")
    return df

print("\nLoading libraries ...")
bc_df   = _load_library("bindcraft")
meta_df = _load_library("metagenomic")

# Run predictions
print("\nRunning predictions ...")
bc_df["pred_tox_bcmodel"]  = _predict(tox_bc,  bc_df[feature_cols].values)
meta_df["pred_tox_natmodel"] = _predict(tox_nat, meta_df[feature_cols].values)

bc_df["pred_label"]   = bc_df["pred_tox_bcmodel"].map({0: "nontoxic", 1: "toxic"})
meta_df["pred_label"] = meta_df["pred_tox_natmodel"].map({0: "nontoxic", 1: "toxic"})



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

for label, df, pred_col, tag in [
    ("bindcraft",   bc_df,   "pred_label", "bcmodel_all_bc"),
    ("metagenomic", meta_df, "pred_label", "natmodel_all_meta"),
]:
    print(f"\n{'='*60}\n{label.upper()}  ({tag})\n{'='*60}")
    n_tox  = (df[pred_col] == "toxic").sum()
    n_ntox = (df[pred_col] == "nontoxic").sum()
    print(f"  Predicted toxic: {n_tox:,}  |  nontoxic: {n_ntox:,}")

    print(f"\nComputing metrics for {len(df):,} {label} sequences ...")
    df = compute_metrics(df)

    csv_out = os.path.join(OUTPUT_DIR, f"metrics_all_{label}.csv")
    df.to_csv(csv_out, index=False)
    print(f"Saved: {csv_out}")

    # Update the df back
    if label == "bindcraft":
        bc_df = df
    else:
        meta_df = df

    stats_df = compare_groups(df, METRIC_COLS, pred_col, "toxic", "nontoxic")
    n_sig = stats_df["significant"].sum()
    print(f"\n  {n_sig}/{len(stats_df)} metrics significant (FDR<0.05)")
    top5 = stats_df[stats_df["significant"]].head(5)
    for _, row in top5.iterrows():
        print(f"    {row['metric']:30s}  d={row['cohens_d']:+.2f}  "
              f"AUC={row['auc_single_feature']:.3f}  FDR={row['p_fdr']:.2e}")

    stats_csv = os.path.join(OUTPUT_DIR, f"stats_{tag}.csv")
    stats_df.to_csv(stats_csv, index=False)
    print(f"  Saved: {stats_csv}")

    plot_top(df, stats_df, pred_col, "toxic", "nontoxic",
             "Toxic", "Nontoxic",
             TOP_N, os.path.join(OUTPUT_DIR, f"top_metrics_{tag}.png"))

print(f"\nDone. Now update STATS_BC / STATS_META in 06_figure_model_comparison.py:")
print(f"  STATS_BC   = 'PropertyAnalysis/outputs_physicochemical_groundTruth/stats_bcmodel_all_bc.csv'")
print(f"  STATS_META = 'PropertyAnalysis/outputs_physicochemical_groundTruth/stats_natmodel_all_meta.csv'")
print(f"  OUTPUT_PNG = 'PropertyAnalysis/outputs_physicochemical_groundTruth/figure_model_comparison_full.png'")
print(f"  OUTPUT_PDF = 'PropertyAnalysis/outputs_physicochemical_groundTruth/figure_model_comparison_full.pdf'")
