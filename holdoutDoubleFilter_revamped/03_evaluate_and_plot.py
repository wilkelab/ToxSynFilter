"""
holdoutDoubleFilter_revamped/03_evaluate_and_plot.py

Reads Option A and Option B results and produces manuscript-ready figures.

Panels:
  B — CV model comparison (PR-AUC / AP) bar chart
  C — Threshold sweep on validation (both heads)
  D — Test confusion matrices at 0.5 vs locked threshold (both heads × both options)
  E — Sentinel score scatter at both thresholds

Run AFTER 01_train_toxfilter_optionA.py and 01b_train_toxfilter_optionB_oof.py.

Usage:
    python 03_evaluate_and_plot.py
"""

# ==================== CONFIGURATION ====================
OUTPUT_DIR_A = "outputs_revamped_optionA"
OUTPUT_DIR_B = "outputs_revamped_optionB"
OUTPUT_DIR   = "outputs_revamped_figures"
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_0501"
MODELS_DIR   = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped"
# =======================================================

import glob
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

from sklearn.metrics import precision_recall_curve, roc_curve

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Panel B: CV model comparison ──────────────────────────────────────────────
for split_name in ["metagenomic", "bindcraft"]:
    cv_path = os.path.join(OUTPUT_DIR_A, f"cv_results_{split_name}.csv")
    if not os.path.exists(cv_path):
        print(f"  Skipping CV plot for {split_name} — {cv_path} not found")
        continue
    cv_df = pd.read_csv(cv_path)
    cv_df["ymin"] = cv_df["CV AP (mean)"] - cv_df["CV AP (std)"]
    cv_df["ymax"] = cv_df["CV AP (mean)"] + cv_df["CV AP (std)"]
    cv_pl = pl.from_pandas(cv_df)
    (
        pln.ggplot(cv_pl, pln.aes(x="Model", y="CV AP (mean)", fill="Model"))
        + pln.geom_col()
        + pln.geom_errorbar(
            pln.aes(ymin="ymin", ymax="ymax"),
            width=0.3,
        )
        + pln.labs(title=f"CV Average Precision [{split_name}]",
                   x="Model", y="Average Precision (toxic class)", fill="")
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 4), axis_text_x=pln.element_text(angle=30, ha="right"),
                    legend_position="none")
    ).save(os.path.join(OUTPUT_DIR, f"panel_B_cv_ap_{split_name}.png"), dpi=300)

# ── Panel C: threshold sweep (already saved by 01; copy to figures dir) ───────
import shutil
for split_name in ["metagenomic", "bindcraft"]:
    src = os.path.join(OUTPUT_DIR_A, f"threshold_sweep_val_{split_name}.png")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUTPUT_DIR, f"panel_C_threshold_sweep_{split_name}.png"))

# ── Panel D: confusion matrices ────────────────────────────────────────────────
for split_name in ["metagenomic", "bindcraft"]:
    for label in ["default_0.5", "locked"]:
        src = os.path.join(OUTPUT_DIR_A, f"cm_test_{split_name}_{label}.png")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUTPUT_DIR, f"panel_D_cm_{split_name}_{label}.png"))
        src_b = os.path.join(OUTPUT_DIR_B, f"cm_test_{split_name}_optionB_{label}.png")
        if os.path.exists(src_b):
            shutil.copy(src_b, os.path.join(OUTPUT_DIR, f"panel_D_cm_{split_name}_optionB_{label}.png"))

# ── Panel E: sentinel score scatter ──────────────────────────────────────────
sent_rows = []
for split_name in ["metagenomic", "bindcraft"]:
    for option in ["A", "B"]:
        out_dir = OUTPUT_DIR_A if option == "A" else OUTPUT_DIR_B
        sent_path = os.path.join(out_dir, f"sentinel_scores_{split_name}.csv")
        if os.path.exists(sent_path):
            s = pd.read_csv(sent_path)
            s["model"] = split_name
            s["option"] = option
            sent_rows.append(s)

if sent_rows:
    sent_df = pd.concat(sent_rows, ignore_index=True)
    sent_df.to_csv(os.path.join(OUTPUT_DIR, "sentinel_scores_all.csv"), index=False)

    if "score" in sent_df.columns and "ID" in sent_df.columns:
        # Load locked thresholds from bundles
        thresh_lines = []
        for split_name in ["metagenomic", "bindcraft"]:
            for option in ["A", "B"]:
                pattern = os.path.join(MODELS_DIR, f"toxfilter_{split_name}_pca*_option{option}.pkl")
                matches = glob.glob(pattern)
                if matches:
                    with open(sorted(matches)[-1], "rb") as f:
                        bundle = pickle.load(f)
                    thresh_lines.append({
                        "model": split_name, "option": option,
                        "threshold": bundle["threshold"],
                    })
        thresh_df = pd.DataFrame(thresh_lines)

        sent_pl = pl.from_pandas(sent_df)
        thresh_pl = pl.from_pandas(thresh_df) if len(thresh_df) > 0 else None

        (
            pln.ggplot(sent_pl, pln.aes(x="ID", y="score", color="model", shape="option"))
            + pln.geom_point(size=4)
            + pln.geom_hline(yintercept=0.5, linetype="dashed", color="gray")
            + pln.labs(title="Sentinel functional nontoxic proteins — predicted toxicity scores",
                       x="Sentinel ID", y="Predicted toxicity score",
                       color="ToxFilter head", shape="Option")
            + pln.scale_color_manual(values={"metagenomic": NONTOXIC, "bindcraft": TOXIC})
            + pln.ylim(0, 1)
            + pln.theme_bw()
            + pln.theme(figure_size=(7, 4), axis_text_x=pln.element_text(angle=30, ha="right"))
        ).save(os.path.join(OUTPUT_DIR, "panel_E_sentinel_scores.png"), dpi=300)

# ── PR curves for both heads × both options ────────────────────────────────────
N_EMBED_DIMS = 960
feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

for split_name in ["metagenomic", "bindcraft"]:
    test_path = Path(SPLITS_DIR) / f"Test_{split_name}.csv"
    if not test_path.exists():
        continue
    df_test = pl.read_csv(test_path)
    X_test  = df_test.select(feature_cols).to_numpy()
    y_test  = df_test["label"].to_numpy()

    pr_rows = []
    for option in ["A", "B"]:
        pattern = os.path.join(MODELS_DIR, f"toxfilter_{split_name}_pca*_option{option}.pkl")
        matches = glob.glob(pattern)
        if not matches:
            continue
        with open(sorted(matches)[-1], "rb") as f:
            bundle = pickle.load(f)
        proba = bundle["pipeline"].predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba, pos_label=1)
        for p, r in zip(prec, rec):
            pr_rows.append({"precision": float(p), "recall": float(r), "option": option})

    if pr_rows:
        pr_pl = pl.from_pandas(pd.DataFrame(pr_rows))
        (
            pln.ggplot(pr_pl, pln.aes(x="recall", y="precision", color="option"))
            + pln.geom_line(size=1)
            + pln.scale_color_manual(values={"A": TOXIC, "B": NONTOXIC})
            + pln.labs(title=f"PR Curve — {split_name} ToxFilter",
                       x="Recall", y="Precision", color="Option")
            + pln.xlim(0, 1) + pln.ylim(0, 1)
            + pln.theme_bw()
            + pln.theme(figure_size=(5, 4))
        ).save(os.path.join(OUTPUT_DIR, f"pr_curve_{split_name}.png"), dpi=300)

print(f"Figures saved to {OUTPUT_DIR}")
