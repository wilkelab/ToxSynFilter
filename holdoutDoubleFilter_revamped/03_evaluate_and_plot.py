"""
holdoutDoubleFilter_revamped/03_evaluate_and_plot.py

Reads OOF pipeline outputs and produces manuscript-ready figures.

Run AFTER 01_train_toxfilter_oof.py.

Panels:
  B — CV model comparison bar chart (Stage 1 + Stage 2 AP, per head)
  C — PR curves (OOF + Test overlay with precision-target annotations)
  D — Faceted CM grid (rows = precision target, cols = OOF | Test)
  E — Sentinel score scatter with vertical threshold lines per target

Usage:
    python 03_evaluate_and_plot.py
    python 03_evaluate_and_plot.py --oof-dir outputs_revamped_OOF --head bc
"""

# ==================== CONFIGURATION ====================
OOF_DIR    = "outputs_revamped_OOF"
OUTPUT_DIR = "outputs_revamped_figures"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped_OOF"
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0507"
# =======================================================

import argparse
import glob
import os
import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

_parser = argparse.ArgumentParser()
_parser.add_argument("--oof-dir",    default=OOF_DIR)
_parser.add_argument("--output-dir", default=OUTPUT_DIR)
_parser.add_argument("--models-dir", default=MODELS_DIR)
_parser.add_argument("--splits-dir", default=SPLITS_DIR)
_parser.add_argument("--head",       default="bc", choices=["bc", "meta", "both"])
_parser.add_argument("--include-metagenomic", action="store_true")
_args, _ = _parser.parse_known_args()
OOF_DIR    = _args.oof_dir
OUTPUT_DIR = _args.output_dir
MODELS_DIR = _args.models_dir
SPLITS_DIR = _args.splits_dir

_head = _args.head
if _args.include_metagenomic:
    _head = "both"
HEADS = {"bc": ["bc"], "meta": ["meta"], "both": ["bc", "meta"]}[_head]
HEAD_NAMES = {"bc": "bindcraft", "meta": "metagenomic"}

OOF_CV_DIR = os.path.join(OOF_DIR, "OOF_CV")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def oof_cv_path(*parts):
    return os.path.join(OOF_CV_DIR, *parts)


# ── Panel B: CV model comparison ──────────────────────────────────────────────
print("Panel B: CV model comparison ...")
for short in HEADS:
    cv_path = oof_cv_path(f"cv_results_{short}.csv")
    if not os.path.exists(cv_path):
        print(f"  Skipping {short} — {cv_path} not found")
        continue
    cv_df = pd.read_csv(cv_path)
    cv_df["ymin"] = cv_df["CV AP (mean)"] - cv_df["CV AP (std)"]
    cv_df["ymax"] = cv_df["CV AP (mean)"] + cv_df["CV AP (std)"]
    # Annotate stage if present
    stage_label = "stage" in cv_df.columns
    if stage_label:
        cv_df["Model_Stage"] = cv_df["Model"] + " (S" + cv_df["stage"].astype(str) + ")"
        x_col = "Model_Stage"
    else:
        x_col = "Model"
    cv_pl = pl.from_pandas(cv_df)
    (
        pln.ggplot(cv_pl, pln.aes(x=x_col, y="CV AP (mean)", fill=x_col))
        + pln.geom_col()
        + pln.geom_errorbar(pln.aes(ymin="ymin", ymax="ymax"), width=0.3)
        + pln.labs(title=f"CV Average Precision [{HEAD_NAMES.get(short, short)}]",
                   x="Model", y="Average Precision (toxic class)", fill="")
        + pln.theme_bw()
        + pln.theme(figure_size=(8, 4), axis_text_x=pln.element_text(angle=35, ha="right"),
                    legend_position="none")
    ).save(os.path.join(OUTPUT_DIR, f"panel_B_cv_ap_{short}.png"), dpi=300)

# ── Panel C: PR curves ────────────────────────────────────────────────────────
print("Panel C: PR curves ...")
for short in HEADS:
    pr_path = oof_cv_path(f"pr_curves_{short}.csv")
    if not os.path.exists(pr_path):
        print(f"  Skipping PR curve for {short} — {pr_path} not found")
        continue
    # Copy from OOF_CV (already has annotations baked in from training script)
    src = oof_cv_path(f"pr_curves_{short}.png")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUTPUT_DIR, f"panel_C_pr_curves_{short}.png"))
    # Also rebuild with plotnine for consistency
    pr_df = pd.read_csv(pr_path)
    pr_pl = pl.from_pandas(pr_df)
    (
        pln.ggplot(pr_pl, pln.aes(x="recall", y="precision", color="curve"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values={"OOF (train)": TOXIC, "Test": NONTOXIC})
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(title=f"PR Curves — {HEAD_NAMES.get(short, short)} ToxFilter",
                   x="Recall", y="Precision", color="")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(os.path.join(OUTPUT_DIR, f"panel_C_pr_curves_{short}_rebuilt.png"), dpi=300)

# ── Panel D: CM grid across precision targets ─────────────────────────────────
print("Panel D: confusion matrix grid ...")
for short in HEADS:
    thresh_path = oof_cv_path(f"thresholds_summary_{short}.csv")
    if not os.path.exists(thresh_path):
        print(f"  Skipping CM grid for {short} — thresholds_summary not found")
        continue
    thresh_df = pd.read_csv(thresh_path)

    reachable = thresh_df[~thresh_df["unreachable"]]
    for _, row in reachable.iterrows():
        p_target  = row["target_p"]
        pct_label = f"{int(p_target * 100):02d}pct"
        prec_dir  = oof_cv_path(f"Precision_{pct_label}")

        for split_tag in ["oof", "test"]:
            src = os.path.join(prec_dir, f"cm_{split_tag}_{short}.png")
            if os.path.exists(src):
                dst = os.path.join(OUTPUT_DIR, f"panel_D_cm_{split_tag}_{short}_{pct_label}.png")
                shutil.copy(src, dst)

    n_reachable = len(reachable)
    n_total     = len(thresh_df)
    print(f"  {short}: {n_reachable}/{n_total} precision targets reachable, CMs copied.")

# ── Panel E: sentinel score scatter ──────────────────────────────────────────
print("Panel E: sentinel scores ...")
sent_rows = []
for short in HEADS:
    sent_path = oof_cv_path(f"sentinel_scores_{short}.csv")
    if os.path.exists(sent_path):
        s = pd.read_csv(sent_path)
        s["head"] = HEAD_NAMES.get(short, short)
        sent_rows.append(s)

if sent_rows:
    sent_df = pd.concat(sent_rows, ignore_index=True)
    sent_df.to_csv(os.path.join(OUTPUT_DIR, "panel_E_sentinel_scores_all.csv"), index=False)

    if "score" in sent_df.columns and "ID" in sent_df.columns:
        sent_pl = pl.from_pandas(sent_df)

        # Collect reachable thresholds for BC head to draw vertical lines
        thresh_lines = []
        bc_thresh_path = oof_cv_path("thresholds_summary_bc.csv")
        if os.path.exists(bc_thresh_path):
            tdf = pd.read_csv(bc_thresh_path)
            for _, row in tdf[~tdf["unreachable"]].iterrows():
                thresh_lines.append({
                    "xintercept": row["t_p"],
                    "label": f"{row['target_p']:.0%}",
                })
        thresh_line_pl = pl.from_pandas(pd.DataFrame(thresh_lines)) if thresh_lines else None

        plot = (
            pln.ggplot(sent_pl, pln.aes(x="ID", y="score", color="head"))
            + pln.geom_point(size=4)
            + pln.geom_hline(yintercept=0.5, linetype="dashed", color="gray", size=0.5)
            + pln.scale_color_manual(values={"bindcraft": TOXIC, "metagenomic": NONTOXIC})
            + pln.ylim(0, 1)
            + pln.labs(title="Sentinel nontoxic proteins — predicted toxicity scores",
                       x="Sentinel ID", y="Predicted toxicity score", color="ToxFilter head")
            + pln.theme_bw()
            + pln.theme(figure_size=(7, 4), axis_text_x=pln.element_text(angle=30, ha="right"))
        )
        if thresh_line_pl is not None:
            plot = plot + pln.geom_hline(
                pln.aes(yintercept="xintercept"), data=thresh_line_pl,
                linetype="dotted", color=TOXIC, size=0.4,
            )
        plot.save(os.path.join(OUTPUT_DIR, "panel_E_sentinel_scores.png"), dpi=300)

print(f"\nFigures saved to {OUTPUT_DIR}")
