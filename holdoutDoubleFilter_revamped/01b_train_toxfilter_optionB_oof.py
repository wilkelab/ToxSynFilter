"""
holdoutDoubleFilter_revamped/01b_train_toxfilter_optionB_oof.py

Option 3 (OOF supplement): Reuses hyperparameters from Option A bundles, then generates
out-of-fold predictions on the Development set (train + validation) via cross_val_predict,
selects threshold from pooled OOF predictions, and refits on all development data.

This gives a threshold estimate from more positives than the single 15% validation slice,
providing a robustness check for the Option A threshold.

Run AFTER 01_train_toxfilter_optionA.py.

Usage:
    python 01b_train_toxfilter_optionB_oof.py
    python 01b_train_toxfilter_optionB_oof.py --splits-dir /path/to/splits
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_0501"
MODELS_DIR_A = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped"
OUTPUT_DIR   = "outputs_revamped_optionB"
MODELS_DIR_B = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped"
SEED         = 4152026
N_CV_FOLDS   = 5
N_EMBED_DIMS = 960
PREC_TARGET  = 0.80
MIN_SUPPORT  = 20
# =======================================================

import glob
import os
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
import argparse

from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

_parser = argparse.ArgumentParser()
_parser.add_argument("--splits-dir",   default=SPLITS_DIR)
_parser.add_argument("--models-dir-a", default=MODELS_DIR_A)
_parser.add_argument("--output-dir",   default=OUTPUT_DIR)
_parser.add_argument("--models-dir-b", default=MODELS_DIR_B)
_parser.add_argument("--seed",         type=int, default=SEED)
_parser.add_argument("--prec-target",  type=float, default=PREC_TARGET)
_parser.add_argument("--min-support",  type=int, default=MIN_SUPPORT)
_args, _ = _parser.parse_known_args()
SPLITS_DIR   = _args.splits_dir
MODELS_DIR_A = _args.models_dir_a
OUTPUT_DIR   = _args.output_dir
MODELS_DIR_B = _args.models_dir_b
SEED         = _args.seed
PREC_TARGET  = _args.prec_target
MIN_SUPPORT  = _args.min_support

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR_B, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def load_split(path):
    df = pl.read_csv(path)
    X      = df.select(feature_cols).to_numpy()
    y      = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return df, X, y, groups


def load_option_a_bundle(split_name):
    pattern = os.path.join(MODELS_DIR_A, f"toxfilter_{split_name}_pca*_optionA.pkl")
    matches = glob.glob(pattern)
    if not matches:
        sys.exit(f"No Option A bundle found for {split_name} at {pattern}. "
                 f"Run 01_train_toxfilter_optionA.py first.")
    if len(matches) > 1:
        print(f"  Multiple Option A bundles found for {split_name}, using most recent: {sorted(matches)[-1]}")
    path = sorted(matches)[-1]
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  Loaded Option A bundle: {path}")
    print(f"  Model: {bundle['model_name']}  |  n_pca: {bundle['n_pca']}  |  threshold_A: {bundle['threshold']:.3f}")
    return bundle


def select_threshold(proba, y, target_prec, min_support):
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thresh = None
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        n_pred = int(y_pred.sum())
        if n_pred < min_support:
            continue
        prec = precision_score(y, y_pred, zero_division=0)
        if prec >= target_prec:
            best_thresh = float(t)
            break
    if best_thresh is None:
        f05_scores = [
            fbeta_score(y, (proba >= t).astype(int), beta=0.5, zero_division=0)
            for t in thresholds
        ]
        best_thresh = float(thresholds[np.argmax(f05_scores)])
        print(f"  WARNING: No threshold achieved precision >= {target_prec:.0%} with "
              f"n >= {min_support}. Falling back to F0.5 threshold = {best_thresh:.3f}")
    return best_thresh


def compute_metrics(y_true, proba, threshold, tag):
    y_pred = (proba >= threshold).astype(int)
    ap   = average_precision_score(y_true, proba, pos_label=1)
    auc  = roc_auc_score(y_true, proba)
    mcc  = matthews_corrcoef(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    f05  = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
    spec = float((y_pred[y_true == 0] == 0).sum()) / max((y_true == 0).sum(), 1)
    cm   = confusion_matrix(y_true, y_pred)
    print(f"  [{tag}] threshold={threshold:.3f}  "
          f"prec={prec:.3f}  rec={rec:.3f}  f05={f05:.3f}  "
          f"mcc={mcc:.3f}  AP={ap:.3f}  AUC={auc:.3f}")
    return {
        "tag": tag, "threshold": threshold,
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": f1, "f05": f05, "mcc": mcc, "roc_auc": auc, "avg_precision": ap,
        "n_predicted_toxic": int(y_pred.sum()), "n_false_pos": int(cm[0, 1]),
        "cm": cm,
    }


def save_cm_plot(cm, title, fname, cmap=TOX_CM_CMAP, norm="col"):
    # norm="col": color = % of predicted class (precision for toxic column)
    # norm="row": color = % of actual class   (recall, standard convention)
    col0, col1 = int(cm[:, 0].sum()), int(cm[:, 1].sum())
    row0, row1 = int(cm[0].sum()),    int(cm[1].sum())
    if norm == "col":
        denoms     = [col0, col1, col0, col1]
        fill_label = "% of predicted"
    else:
        denoms     = [row0, row0, row1, row1]
        fill_label = "% of actual"

    def _pct(c, d): return 100 * c / d if d > 0 else 0.0

    entries = [
        ("nontoxic", "nontoxic", int(cm[0, 0]), denoms[0]),
        ("nontoxic", "toxic",    int(cm[0, 1]), denoms[1]),
        ("toxic",    "nontoxic", int(cm[1, 0]), denoms[2]),
        ("toxic",    "toxic",    int(cm[1, 1]), denoms[3]),
    ]
    cm_data = [
        {"Actual": a, "Predicted": p, "Count": c,
         "Percentage": _pct(c, d), "Pct": f"({_pct(c,d):.1f}%)"}
        for a, p, c, d in entries
    ]
    for r in cm_data:
        r["text_color"] = "white" if r["Percentage"] > 50 else "black"
    cm_df = pl.DataFrame(cm_data).with_columns(pl.col("Count").cast(pl.Utf8).alias("count_label"))
    (
        pln.ggplot(cm_df, pln.aes(x="Predicted", y="Actual", fill="Percentage"))
        + pln.geom_tile(color="white", size=1)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=14)
        + pln.geom_text(pln.aes(label="Pct", color="text_color"), size=9, nudge_y=-0.2)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(cmap, limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(title=title, x="Predicted", y="Actual", fill=fill_label)
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    ).save(fname, dpi=300)


def run_oof(split_name, splits_dir):
    cmap = META_CM_CMAP if split_name == "metagenomic" else TOX_CM_CMAP
    splits_dir = Path(splits_dir)
    print(f"\n{'#'*60}\nOOF THRESHOLDING: {split_name.upper()}  [Option B]\n{'#'*60}")

    bundle_a = load_option_a_bundle(split_name)
    pipeline_a = bundle_a["pipeline"]
    threshold_a = bundle_a["threshold"]
    n_pca = bundle_a["n_pca"]

    # Development = train + validation
    _, X_train, y_train, groups_train = load_split(splits_dir / f"Train_{split_name}.csv")
    _, X_val,   y_val,   groups_val   = load_split(splits_dir / f"Validation_{split_name}.csv")
    _, X_test,  y_test,  _            = load_split(splits_dir / f"Test_{split_name}.csv")

    X_dev = np.vstack([X_train, X_val])
    y_dev = np.concatenate([y_train, y_val])
    g_dev = np.concatenate([groups_train, groups_val])

    print(f"  Development set: {len(y_dev):,}  "
          f"({int((y_dev==0).sum()):,} nontoxic / {int((y_dev==1).sum()):,} toxic)")

    # OOF predictions using locked hyperparameters from Option A
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    pipeline_b = clone(pipeline_a)
    print(f"  Running cross_val_predict ({N_CV_FOLDS}-fold StratifiedGroupKFold) for OOF scores ...")
    oof_proba = cross_val_predict(
        pipeline_b, X_dev, y_dev,
        cv=cv_strategy,
        groups=g_dev,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # Select threshold from OOF predictions
    print(f"  Selecting threshold from OOF predictions ...")
    threshold_b = select_threshold(oof_proba, y_dev, PREC_TARGET, MIN_SUPPORT)
    print(f"  OOF threshold (Option B): {threshold_b:.3f}")
    print(f"  Option A threshold:       {threshold_a:.3f}")
    prec_b = precision_score(y_dev, (oof_proba >= threshold_b).astype(int), zero_division=0)
    rec_b  = recall_score(y_dev, (oof_proba >= threshold_b).astype(int))
    print(f"  OOF precision @ threshold_B: {prec_b:.3f}  recall: {rec_b:.3f}")

    # Refit on full development set
    print(f"  Refitting on full development set ...")
    pipeline_b_final = clone(pipeline_a)
    pipeline_b_final.fit(X_dev, y_dev)

    # Test evaluation at OOF-locked threshold
    print(f"\n  Test evaluation (Option B):")
    proba_test = pipeline_b_final.predict_proba(X_test)[:, 1]
    eval_rows = []
    for thresh, label in [
        (0.5,          "default_0.5"),
        (threshold_b,  "oof_locked"),
        (threshold_a,  "optionA_locked"),
    ]:
        r = compute_metrics(y_test, proba_test, thresh, f"Test_{split_name}_B_{label}")
        eval_rows.append({**{k: v for k, v in r.items() if k != "cm"},
                          "trained_on": split_name, "threshold_label": label})
        save_cm_plot(r["cm"], f"Test ({split_name}, B-{label})",
                     os.path.join(OUTPUT_DIR, f"cm_test_{split_name}_optionB_{label}.png"), cmap=cmap)

    # Save comparison row
    test_a = eval_rows[2]  # optionA_locked applied to B's final model (same hyperparams, more train data)
    test_b = eval_rows[1]  # oof_locked
    comparison = {
        "split_name":        split_name,
        "threshold_optionA": threshold_a,
        "threshold_optionB": threshold_b,
        "threshold_delta":   abs(threshold_b - threshold_a),
        "test_prec_A":       test_a["precision"],
        "test_prec_B":       test_b["precision"],
        "test_rec_A":        test_a["recall"],
        "test_rec_B":        test_b["recall"],
        "test_ap_A":         test_a["avg_precision"],
        "test_ap_B":         test_b["avg_precision"],
    }
    print(f"\n  Threshold comparison:")
    print(f"    Option A threshold: {threshold_a:.3f}  |  Option B (OOF) threshold: {threshold_b:.3f}  "
          f"delta={abs(threshold_b - threshold_a):.3f}")

    # Save bundle
    pkl_name = f"toxfilter_{split_name}_pca{n_pca}_optionB.pkl"
    pkl_path = os.path.join(MODELS_DIR_B, pkl_name)
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "pipeline":     pipeline_b_final,
            "threshold":    threshold_b,
            "model_name":   bundle_a["model_name"],
            "best_params":  bundle_a["best_params"],
            "trained_on":   split_name,
            "n_pca":        n_pca,
            "seed":         SEED,
            "prec_target":  PREC_TARGET,
            "option":       "B",
            "threshold_A":  threshold_a,
        }, f)
    print(f"  Saved model bundle: {pkl_path}")

    pd.DataFrame([{k: v for k, v in r.items() if k != "cm"} for r in eval_rows]).to_csv(
        os.path.join(OUTPUT_DIR, f"test_eval_{split_name}_optionB.csv"), index=False,
    )
    return comparison


# ── Main ──────────────────────────────────────────────────────────────────────
splits_dir = Path(SPLITS_DIR)

comparisons = []
comparisons.append(run_oof("metagenomic", splits_dir))
comparisons.append(run_oof("bindcraft",   splits_dir))

comp_df = pd.DataFrame(comparisons)
comp_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_comparison_A_vs_B.csv"), index=False)
print(f"\nSaved threshold_comparison_A_vs_B.csv")
print(comp_df[["split_name", "threshold_optionA", "threshold_optionB",
               "threshold_delta", "test_prec_A", "test_prec_B"]].to_string(index=False))
print(f"\n{'='*60}\nOPTION B COMPLETE\n{'='*60}")
print(f"Output: {OUTPUT_DIR}")
