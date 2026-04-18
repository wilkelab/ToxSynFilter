"""
Toxicity Rate Analysis
======================
Compares predicted toxic/nontoxic rates (all prediction folders combined)
against the true rate in the training data.

Outputs:
OUTPUT_DIR = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/milestone2_2_1/outputs" #change to own directory; I did this to prevent large embedding data storage on Github
Change accordingly, since embeddings folder is large

"""

import os
import glob
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH
import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

# ==================== CONFIGURATION ====================

DATA_DIR = "data"
OUTPUT_DIR = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/milestone2_2_1/outputs" #change to own directory; I did this to prevent large embedding data storage on Github
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "predictions")
ANALYSIS_DIR = os.path.join(OUTPUT_DIR, "analysis")

os.makedirs(ANALYSIS_DIR, exist_ok=True)

# ==================== TRUE DATA RATE ====================

print("Loading true data...")
true_data = pl.read_csv(os.path.join(DATA_DIR, "Round1AcrToxData.csv"))

true_data = true_data.with_columns(
    pl.when((pl.col("padj") < 0.05) & (pl.col("log2FoldChange") < -1))
    .then(pl.lit(1))
    .otherwise(pl.lit(0))
    .alias("label")
)

n_true_total = len(true_data)
n_true_toxic = true_data["label"].sum()
n_true_nontoxic = n_true_total - n_true_toxic
rate_true_toxic = n_true_toxic / n_true_total

print(f"\nTrue data ({n_true_total} sequences):")
print(f"  Toxic:    {n_true_toxic} ({rate_true_toxic:.1%})")
print(f"  Nontoxic: {n_true_nontoxic} ({1 - rate_true_toxic:.1%})")

# ==================== PREDICTED RATES (all folders combined) ====================

print("\nLoading predictions...")
combined_csvs = sorted(glob.glob(os.path.join(PREDICTIONS_DIR, "*", "combined.csv")))

if not combined_csvs:
    raise FileNotFoundError(
        f"No combined.csv files found under {PREDICTIONS_DIR}/. "
        "Run batch_predict_tox.py first."
    )

all_preds = pd.concat(
    [pd.read_csv(f) for f in combined_csvs],
    ignore_index=True
)

# Track which folder each row came from
for f in combined_csvs:
    folder_name = os.path.basename(os.path.dirname(f))
    print(f"  Loaded: {folder_name}/combined.csv ({len(pd.read_csv(f))} rows)")

n_pred_total = len(all_preds)
n_pred_toxic = (all_preds["prediction"] == 1).sum()
n_pred_nontoxic = n_pred_total - n_pred_toxic
rate_pred_toxic = n_pred_toxic / n_pred_total

print(f"\nPredicted data ({n_pred_total} sequences, all folders combined):")
print(f"  Toxic:    {n_pred_toxic} ({rate_pred_toxic:.1%})")
print(f"  Nontoxic: {n_pred_nontoxic} ({1 - rate_pred_toxic:.1%})")

# ==================== SUMMARY CSV ====================

summary = pd.DataFrame({
    "dataset": ["True data", "Predicted (all folders)"],
    "n_total": [n_true_total, n_pred_total],
    "n_toxic": [n_true_toxic, n_pred_toxic],
    "n_nontoxic": [n_true_nontoxic, n_pred_nontoxic],
    "pct_toxic": [round(rate_true_toxic * 100, 2), round(rate_pred_toxic * 100, 2)],
    "pct_nontoxic": [round((1 - rate_true_toxic) * 100, 2), round((1 - rate_pred_toxic) * 100, 2)],
})

summary_path = os.path.join(ANALYSIS_DIR, "tox_rate_summary.csv")
summary.to_csv(summary_path, index=False)
print(f"\nSaved summary: {summary_path}")
print(summary.to_string(index=False))

# ==================== BAR PLOT ====================

plot_data = pd.DataFrame({
    "dataset": ["True data", "True data", "Predicted", "Predicted"],
    "label": ["Toxic", "Nontoxic", "Toxic", "Nontoxic"],
    "percentage": [
        rate_true_toxic * 100,
        (1 - rate_true_toxic) * 100,
        rate_pred_toxic * 100,
        (1 - rate_pred_toxic) * 100,
    ],
    "count": [n_true_toxic, n_true_nontoxic, n_pred_toxic, n_pred_nontoxic],
})

# Add label for plot annotation
plot_data["bar_label"] = (
    plot_data["percentage"].round(1).astype(str) + "%\n(n=" +
    plot_data["count"].astype(str) + ")"
)

plot_data_pl = pl.from_pandas(plot_data)

bar_plot = (
    pln.ggplot(plot_data_pl, pln.aes(x="dataset", y="percentage", fill="label"))
    + pln.geom_col(position="dodge", width=0.6)
    + pln.geom_text(
        pln.aes(label="bar_label"),
        position=pln.position_dodge(width=0.6),
        va="bottom",
        size=8,
    )
    + pln.scale_fill_manual(values={"Toxic": TOX_CM_HIGH, "Nontoxic": TOX_CM_LOW})
    + pln.scale_y_continuous(
        limits=[0, 105],
        labels=lambda l: [f"{v:.0f}%" for v in l]
    )
    + pln.labs(
        x="Dataset",
        y="Percentage of sequences",
        fill="Prediction",
        title="Toxic vs Nontoxic Rate: True Data vs Predictions"
    )
    + pln.theme_bw()
    + pln.theme(figure_size=(6, 4))
)

plot_path = os.path.join(ANALYSIS_DIR, "tox_rate_plot.png")
bar_plot.save(plot_path, dpi=300)
print(f"Saved plot: {plot_path}")

print("\nDone.")