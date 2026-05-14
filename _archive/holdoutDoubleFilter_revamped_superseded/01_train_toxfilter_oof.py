"""
holdoutDoubleFilter_revamped/01_train_toxfilter_oof.py

OOF-driven precision-sweep ToxFilter training.

Pipeline per head (bc / meta):
  1. Stage-1 GridSearchCV: 5 model families × coarse grid, 5-fold StratifiedGroupKFold.
  2. Stage-2 GridSearchCV: top-2 families from Stage 1 × expanded grid.
  3. cross_val_predict (OOF) on train with Stage-2 winner.
  4. Refit on full train; score test once.
  5. Score sentinel.csv (BC head only).
  6. Sweep precision targets [10..90]% on OOF probas; write per-target outputs.
  7. Save model bundle with all thresholds.

Output layout:
  <output-dir>/OOF_CV/
    cv_results_<head>_stage1.csv
    cv_results_<head>_stage2.csv
    cv_results_<head>.csv           (stage1+2 concatenated, with 'stage' column)
    pr_curves_<head>.png/.csv       (OOF + Test overlaid; reachable t_p annotated)
    thresholds_summary_<head>.csv
    sentinel_scores_bindcraft.csv   (bc head only)
    Precision_10pct/
      cm_oof_<head>.png
      cm_test_<head>.png
      metrics_<head>.csv
      sentinel_predictions_bindcraft.csv
    Precision_20pct/ ...

Usage:
    python 01_train_toxfilter_oof.py
    python 01_train_toxfilter_oof.py --head both
    python 01_train_toxfilter_oof.py --head meta
    python 01_train_toxfilter_oof.py --precision-targets 0.5 0.8 --seed 4152026
"""

# ─── PARALLELISM NOTE ────────────────────────────────────────────────────────
# n_jobs=4 inside GridSearchCV and cross_val_predict (CPU sklearn only).
# No CUDA / GPU calls in this script. ESMC embeddings are read from CSV.
# If a hang or nvidia-smi issue ever appears, this is the spot to revisit.
# ─────────────────────────────────────────────────────────────────────────────

# ==================== CONFIGURATION ====================
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513"
OUTPUT_DIR   = "outputs_0513_newSplit/revamped_OOF"
MODELS_DIR   = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_revamped_OOF"
SEED         = 4152026
N_CV_FOLDS   = 5
N_EMBED_DIMS = 960
N_JOBS       = 4          # ← see PARALLELISM NOTE above
PCA_COMPONENTS   = [40, 60, 80, 100]
PREC_TARGETS_DEFAULT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_SUPPORT  = 20
# =======================================================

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
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    make_scorer, matthews_corrcoef, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--head",               default="bc", choices=["bc", "meta", "both"],
                     help="Which ToxFilter head(s) to train.")
_parser.add_argument("--splits-dir",   default=SPLITS_DIR)
_parser.add_argument("--output-dir",   default=OUTPUT_DIR)
_parser.add_argument("--models-dir",   default=MODELS_DIR)
_parser.add_argument("--seed",         type=int,   default=SEED)
_parser.add_argument("--precision-targets", nargs="+", type=float, default=PREC_TARGETS_DEFAULT)
_parser.add_argument("--min-support",  type=int,   default=MIN_SUPPORT)
_parser.add_argument("--n-jobs",       type=int,   default=N_JOBS)
_args, _ = _parser.parse_known_args()

SPLITS_DIR   = _args.splits_dir
OUTPUT_DIR   = _args.output_dir
MODELS_DIR   = _args.models_dir
SEED         = _args.seed
PREC_TARGETS = sorted(_args.precision_targets)
MIN_SUPPORT  = _args.min_support
N_JOBS       = _args.n_jobs

_head = _args.head
if _args.include_metagenomic:
    _head = "both"
HEADS = {"bc": ["bindcraft"], "meta": ["metagenomic"], "both": ["bindcraft", "metagenomic"]}[_head]

OOF_CV_DIR = os.path.join(OUTPUT_DIR, "OOF_CV")
os.makedirs(OOF_CV_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

np.random.seed(SEED)
random.seed(SEED)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


# ── Data helpers ──────────────────────────────────────────────────────────────
def load_split(path):
    df     = pl.read_csv(path)
    X      = df.select(feature_cols).to_numpy()
    y      = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return df, X, y, groups


# ── Model families ────────────────────────────────────────────────────────────
def make_pipelines_coarse():
    """Stage-1: coarse grids across all 5 families."""
    return {
        "Logistic Regression": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__C": [0.01, 0.1, 1, 10, 100],
             "clf__solver": ["lbfgs", "liblinear"]},
        ),
        "SVM": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", SVC(kernel="rbf", random_state=SEED, probability=True,
                            class_weight="balanced", cache_size=2000)),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__C": [0.1, 1, 10, 100],
             "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": [50, 100, 200],
             "clf__max_depth": [None, 10, 20],
             "clf__min_samples_split": [2, 5]},
        ),
        "Extra Trees": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", ExtraTreesClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": [50, 100, 200],
             "clf__max_depth": [None, 10, 20],
             "clf__min_samples_split": [2, 5]},
        ),
        "MLP": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", MLPClassifier(max_iter=500, random_state=SEED,
                                      early_stopping=True, validation_fraction=0.1)),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
             "clf__alpha": [1e-4, 1e-3, 1e-2],
             "clf__learning_rate_init": [1e-3, 5e-3]},
        ),
    }


def make_pipelines_refined(top_two_names, head_name="bindcraft"):
    """Stage-2: expanded grids for the top-2 families only.

    head_name controls two QC-driven constraints:
      - bindcraft (~4.7k samples): cap RF/ET n_estimators at 400, drop large MLP nets.
      - metagenomic (~20k samples): allow up to 800 trees and larger MLP nets.
    """
    # QC: BC has ~4.7k samples; diminishing returns ~n_samples/10 ≈ 470 trees
    rf_n_est   = [100, 200, 400] if head_name == "bindcraft" else [100, 200, 400, 800]
    # QC: BC has ~940 samples per 5-fold; (256,128) / (128,64,32) risk overfitting
    mlp_hidden = ([(64,), (128,), (256,), (64, 32), (128, 64)]
                  if head_name == "bindcraft"
                  else [(64,), (128,), (256,), (64, 32), (128, 64), (256, 128), (128, 64, 32)])

    all_refined = {
        "Logistic Regression": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
             "clf__solver": ["lbfgs", "liblinear"]},
        ),
        "SVM": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", SVC(kernel="rbf", random_state=SEED, probability=True,
                            class_weight="balanced", cache_size=2000)),
            ]),
            # gamma capped at 0.05 in Stage 2 — QC: gamma=0.1 overfits at PCA<50 dims
            {"pca__n_components": PCA_COMPONENTS,
             "clf__C": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
             "clf__gamma": ["scale", "auto", 0.001, 0.003, 0.01, 0.03, 0.05]},
        ),
        "Random Forest": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            # n_estimators upper bound set per head; see make_pipelines_refined(head_name=...)
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": rf_n_est,
             "clf__max_depth": [None, 5, 10, 15, 25],
             "clf__min_samples_split": [2, 3, 5, 8]},
        ),
        "Extra Trees": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", ExtraTreesClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": rf_n_est,
             "clf__max_depth": [None, 5, 10, 15, 25],
             "clf__min_samples_split": [2, 3, 5, 8]},
        ),
        "MLP": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", MLPClassifier(max_iter=500, random_state=SEED,
                                      early_stopping=True, validation_fraction=0.1)),
            ]),
            # large nets (256,128) and (128,64,32) dropped for bc head — QC: ~940 samples/fold
            {"pca__n_components": PCA_COMPONENTS,
             "clf__hidden_layer_sizes": mlp_hidden,
             "clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
             "clf__learning_rate_init": [5e-4, 1e-3, 3e-3]},
        ),
    }
    return {k: v for k, v in all_refined.items() if k in top_two_names}


# ── GridSearch helper ─────────────────────────────────────────────────────────
def run_gridsearch(pipelines_dict, X_train, y_train, groups_train, tag):
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scoring     = make_scorer(average_precision_score, response_method="predict_proba", pos_label=1)

    print(f"\n{'='*60}")
    print(f"GRIDSEARCHCV [{tag}] — {N_CV_FOLDS}-fold StratifiedGroupKFold  n_jobs={N_JOBS}")
    print(f"{'='*60}")

    cv_results  = []
    best_models = {}

    for name, (pipeline, param_grid) in pipelines_dict.items():
        n_combos = np.prod([len(v) for v in param_grid.values()])
        print(f"\n  {name}  |  grid size: {n_combos} × {N_CV_FOLDS} folds")

        gs = GridSearchCV(
            pipeline, param_grid, cv=cv_strategy, scoring=scoring,
            refit=True, n_jobs=N_JOBS, return_train_score=False, verbose=1,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        best_models[name] = gs.best_estimator_

        extra_cv = cross_validate(
            gs.best_estimator_, X_train, y_train,
            cv=cv_strategy, groups=groups_train,
            scoring={
                "ap":        make_scorer(average_precision_score, response_method="predict_proba", pos_label=1),
                "precision": make_scorer(precision_score, zero_division=0),
                "recall":    make_scorer(recall_score),
                "f05":       make_scorer(fbeta_score, beta=0.5, pos_label=1),
                "mcc":       make_scorer(matthews_corrcoef),
            },
            return_train_score=False, n_jobs=N_JOBS,
        )
        row = {
            "Model":               name,
            "Best Params":         str(gs.best_params_),
            "CV AP (mean)":        extra_cv["test_ap"].mean(),
            "CV AP (std)":         extra_cv["test_ap"].std(),
            "CV Precision (mean)": extra_cv["test_precision"].mean(),
            "CV Precision (std)":  extra_cv["test_precision"].std(),
            "CV Recall (mean)":    extra_cv["test_recall"].mean(),
            "CV Recall (std)":     extra_cv["test_recall"].std(),
            "CV F0.5 (mean)":      extra_cv["test_f05"].mean(),
            "CV F0.5 (std)":       extra_cv["test_f05"].std(),
            "CV MCC (mean)":       extra_cv["test_mcc"].mean(),
            "CV MCC (std)":        extra_cv["test_mcc"].std(),
        }
        cv_results.append(row)
        print(f"  Best params: {gs.best_params_}")
        print(f"  CV AP: {row['CV AP (mean)']:.3f} ± {row['CV AP (std)']:.3f}  "
              f"Prec: {row['CV Precision (mean)']:.3f}  Rec: {row['CV Recall (mean)']:.3f}")

    cv_df = pd.DataFrame(cv_results).sort_values("CV AP (mean)", ascending=False)
    return best_models, cv_df


# ── Metrics ───────────────────────────────────────────────────────────────────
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
    print(f"  [{tag}] thr={threshold:.3f}  prec={prec:.3f}  rec={rec:.3f}  "
          f"f05={f05:.3f}  mcc={mcc:.3f}  AP={ap:.3f}  AUC={auc:.3f}")
    return {
        "tag": tag, "threshold": threshold,
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": f1, "f05": f05, "mcc": mcc, "roc_auc": auc, "avg_precision": ap,
        "n_predicted_toxic": int(y_pred.sum()), "n_false_pos": int(cm[0, 1]),
        "cm": cm,
    }


def save_cm_plot(cm, title, fname, cmap=TOX_CM_CMAP, norm="col"):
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


# ── Per-head training ─────────────────────────────────────────────────────────
def train_head(head_name, splits_dir):
    cmap      = META_CM_CMAP if head_name == "metagenomic" else TOX_CM_CMAP
    label_map = {"bindcraft": "bc", "metagenomic": "meta"}
    short     = label_map[head_name]

    print(f"\n{'#'*60}\nOOF TRAINING: {head_name.upper()}\n{'#'*60}")

    splits_dir = Path(splits_dir)
    _, X_train, y_train, groups_train = load_split(splits_dir / f"Train_{head_name}.csv")
    _, X_test,  y_test,  _            = load_split(splits_dir / f"Test_{head_name}.csv")

    n_tox  = int((y_train == 1).sum())
    n_non  = int((y_train == 0).sum())
    print(f"  Train: {len(y_train):,}  ({n_non:,} nontoxic / {n_tox:,} toxic)")
    print(f"  Test:  {len(y_test):,}  ({int((y_test==0).sum()):,} nontoxic / {int((y_test==1).sum()):,} toxic)")

    # ── Stage 1: coarse grid across all 5 families ────────────────────────────
    print(f"\n  === STAGE 1: coarse grid (all 5 families) ===")
    best_models_s1, cv_df_s1 = run_gridsearch(
        make_pipelines_coarse(), X_train, y_train, groups_train, f"{head_name}_stage1"
    )
    cv_df_s1["stage"] = 1
    cv_df_s1.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}_stage1.csv"), index=False)
    top2_names = cv_df_s1.head(2)["Model"].tolist()
    print(f"\n  Top-2 families for Stage 2: {top2_names}")

    # ── Stage 2: refined grid for top-2 ──────────────────────────────────────
    print(f"\n  === STAGE 2: refined grid ({top2_names}) ===")
    best_models_s2, cv_df_s2 = run_gridsearch(
        make_pipelines_refined(top2_names, head_name=head_name),
        X_train, y_train, groups_train, f"{head_name}_stage2"
    )
    cv_df_s2["stage"] = 2
    cv_df_s2.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}_stage2.csv"), index=False)

    # Concatenate and pick overall winner by Stage-2 AP
    cv_df_all = pd.concat([cv_df_s1, cv_df_s2], ignore_index=True)
    cv_df_all.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}.csv"), index=False)

    best_name     = cv_df_s2.iloc[0]["Model"]
    best_pipeline = best_models_s2[best_name]
    best_params   = cv_df_s2.iloc[0]["Best Params"]
    best_n_pca    = best_pipeline.named_steps["pca"].n_components_
    print(f"\n  Final winner: {best_name}  n_pca={best_n_pca}  params={best_params}")

    # ── OOF probas ────────────────────────────────────────────────────────────
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    pipeline_oof = clone(best_pipeline)
    print(f"\n  Running cross_val_predict ({N_CV_FOLDS}-fold) for OOF scores ... (n_jobs={N_JOBS})")
    oof_proba = cross_val_predict(
        pipeline_oof, X_train, y_train,
        cv=cv_strategy, groups=groups_train,
        method="predict_proba", n_jobs=N_JOBS,
    )[:, 1]

    # ── Refit on full train; score test ───────────────────────────────────────
    print(f"  Refitting on full train ...")
    pipeline_final = clone(best_pipeline)
    pipeline_final.fit(X_train, y_train)
    proba_test = pipeline_final.predict_proba(X_test)[:, 1]

    # ── Sentinel scoring (BC head only) ───────────────────────────────────────
    sent_path = splits_dir / "sentinel.csv"
    sentinel_scores = None
    if head_name == "bindcraft" and sent_path.exists():
        df_sent = pl.read_csv(sent_path)
        if all(c in df_sent.columns for c in feature_cols):
            X_sent        = df_sent.select(feature_cols).to_numpy()
            proba_sent    = pipeline_final.predict_proba(X_sent)[:, 1]
            ids_sent      = df_sent["ID"].to_list() if "ID" in df_sent.columns else list(range(len(df_sent)))
            src_sent      = df_sent["source_class"].to_list() if "source_class" in df_sent.columns else ["unknown"] * len(df_sent)
            sentinel_scores = {"ID": ids_sent, "source_class": src_sent, "score": proba_sent.tolist()}
            pl.DataFrame(sentinel_scores).write_csv(
                os.path.join(OOF_CV_DIR, f"sentinel_scores_{short}.csv")
            )
            print(f"  Sentinel scores saved ({len(ids_sent)} sequences):")
            for sid, score in zip(ids_sent, proba_sent):
                print(f"    {sid}  score={score:.3f}")
    elif head_name == "metagenomic":
        # All sentinels are bindcraft-designed; scoring with the meta head is not meaningful.
        with open(os.path.join(OOF_CV_DIR, f"sentinel_predictions_{short}_SKIPPED.txt"), "w") as f:
            f.write("Sentinel scoring skipped for the metagenomic head.\n"
                    "All 4 sentinel proteins are BindCraft-designed (T0* IDs); "
                    "scoring them with a metagenomic-trained head is not biologically meaningful.\n")

    # ── PR curves (OOF + Test) ────────────────────────────────────────────────
    prec_oof, rec_oof, _ = precision_recall_curve(y_train, oof_proba, pos_label=1)
    prec_tst, rec_tst, _ = precision_recall_curve(y_test,  proba_test, pos_label=1)
    pr_rows = (
        [{"precision": float(p), "recall": float(r), "curve": "OOF (train)"}
         for p, r in zip(prec_oof, rec_oof)]
        + [{"precision": float(p), "recall": float(r), "curve": "Test"}
           for p, r in zip(prec_tst, rec_tst)]
    )
    pr_df = pd.DataFrame(pr_rows)
    pr_df.to_csv(os.path.join(OOF_CV_DIR, f"pr_curves_{short}.csv"), index=False)

    # ── Precision sweep ───────────────────────────────────────────────────────
    thresholds_grid = np.linspace(0.01, 0.99, 99)
    sweep_results   = []          # rows for thresholds_summary
    point_annots    = []          # precision-target annotation points for PR plot

    for p_target in PREC_TARGETS:
        pct_label = f"{int(p_target * 100):02d}pct"
        prec_dir  = os.path.join(OOF_CV_DIR, f"Precision_{pct_label}")
        os.makedirs(prec_dir, exist_ok=True)

        # Find threshold on OOF
        t_p = float("nan")
        for t in thresholds_grid:
            y_pred_oof = (oof_proba >= t).astype(int)
            n_pred_oof = int(y_pred_oof.sum())
            if n_pred_oof < MIN_SUPPORT:
                continue
            if precision_score(y_train, y_pred_oof, zero_division=0) >= p_target:
                t_p = float(t)
                break
        unreachable = np.isnan(t_p)

        if unreachable:
            print(f"  [Precision_{pct_label}] UNREACHABLE — no threshold achieved "
                  f"{p_target:.0%} precision with n_pred >= {MIN_SUPPORT}")
            sweep_row = {
                "target_p": p_target, "t_p": float("nan"), "unreachable": True,
                "oof_prec": float("nan"), "oof_rec": float("nan"), "oof_n_pred": 0,
                "test_prec": float("nan"), "test_rec": float("nan"), "test_n_pred": 0,
            }
            pd.DataFrame([{"split": "OOF", "target_p": p_target, "threshold": float("nan"),
                           "precision": float("nan"), "recall": float("nan"),
                           "f05": float("nan"), "mcc": float("nan"),
                           "avg_precision": float("nan"), "roc_auc": float("nan"),
                           "n_predicted_toxic": 0, "unreachable": True},
                          {"split": "Test", "target_p": p_target, "threshold": float("nan"),
                           "precision": float("nan"), "recall": float("nan"),
                           "f05": float("nan"), "mcc": float("nan"),
                           "avg_precision": float("nan"), "roc_auc": float("nan"),
                           "n_predicted_toxic": 0, "unreachable": True}]
                         ).to_csv(os.path.join(prec_dir, f"metrics_{short}.csv"), index=False)
            sweep_results.append(sweep_row)
            continue

        # OOF metrics
        m_oof  = compute_metrics(y_train, oof_proba,  t_p, f"OOF  {p_target:.0%}")
        m_test = compute_metrics(y_test,  proba_test, t_p, f"Test {p_target:.0%}")

        sweep_row = {
            "target_p":   p_target, "t_p": t_p, "unreachable": False,
            "oof_prec":   m_oof["precision"],  "oof_rec":   m_oof["recall"],
            "oof_n_pred": m_oof["n_predicted_toxic"],
            "test_prec":  m_test["precision"], "test_rec":  m_test["recall"],
            "test_n_pred": m_test["n_predicted_toxic"],
        }
        sweep_results.append(sweep_row)

        point_annots.append({"recall": m_oof["recall"],  "precision": m_oof["precision"],
                              "label": f"{p_target:.0%}", "curve": "OOF (train)"})
        point_annots.append({"recall": m_test["recall"], "precision": m_test["precision"],
                              "label": f"{p_target:.0%}", "curve": "Test"})

        # CMs
        save_cm_plot(m_oof["cm"],
                     f"OOF confusion matrix — {head_name} @ {p_target:.0%} prec (thr={t_p:.3f})",
                     os.path.join(prec_dir, f"cm_oof_{short}.png"), cmap=cmap)
        save_cm_plot(m_test["cm"],
                     f"Test confusion matrix — {head_name} @ {p_target:.0%} prec (thr={t_p:.3f})",
                     os.path.join(prec_dir, f"cm_test_{short}.png"), cmap=cmap)

        # Metrics CSV
        pd.DataFrame([
            {**{k: v for k, v in m_oof.items()  if k != "cm"}, "split": "OOF",  "target_p": p_target, "unreachable": False},
            {**{k: v for k, v in m_test.items() if k != "cm"}, "split": "Test", "target_p": p_target, "unreachable": False},
        ]).to_csv(os.path.join(prec_dir, f"metrics_{short}.csv"), index=False)

        # Sentinel predictions at this threshold (BC head only)
        if sentinel_scores is not None:
            sent_preds = {
                "ID":          sentinel_scores["ID"],
                "source_class": sentinel_scores["source_class"],
                "score":       sentinel_scores["score"],
                f"pred_at_t_{t_p:.3f}": [int(s >= t_p) for s in sentinel_scores["score"]],
                "target_p":    [p_target] * len(sentinel_scores["ID"]),
                "unreachable": [False] * len(sentinel_scores["ID"]),
            }
            pl.DataFrame(sent_preds).write_csv(
                os.path.join(prec_dir, f"sentinel_predictions_{short}.csv")
            )

    # ── Thresholds summary ────────────────────────────────────────────────────
    pd.DataFrame(sweep_results).to_csv(
        os.path.join(OOF_CV_DIR, f"thresholds_summary_{short}.csv"), index=False
    )

    # ── PR curve plot with annotated target points ─────────────────────────────
    pr_pl     = pl.from_pandas(pr_df)
    annot_pl  = pl.from_pandas(pd.DataFrame(point_annots)) if point_annots else None
    pr_plot = (
        pln.ggplot(pr_pl, pln.aes(x="recall", y="precision", color="curve"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values={"OOF (train)": TOXIC, "Test": NONTOXIC})
        + pln.xlim(0, 1) + pln.ylim(0, 1)
        + pln.labs(title=f"PR Curves — {head_name} ToxFilter",
                   x="Recall", y="Precision", color="")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    )
    if annot_pl is not None:
        pr_plot = (
            pr_plot
            + pln.geom_point(pln.aes(x="recall", y="precision", color="curve"),
                             data=annot_pl, size=3, shape="o")
            + pln.geom_text(pln.aes(x="recall", y="precision", label="label"),
                            data=annot_pl, size=7, nudge_y=0.03)
        )
    pr_plot.save(os.path.join(OOF_CV_DIR, f"pr_curves_{short}.png"), dpi=300)

    # ── Save bundle ───────────────────────────────────────────────────────────
    thresholds_dict = {row["target_p"]: row["t_p"] for row in sweep_results}
    pkl_name = f"toxfilter_{short}_pca{best_n_pca}_oof.pkl"
    pkl_path = os.path.join(MODELS_DIR, pkl_name)
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "pipeline":        pipeline_final,
            "thresholds":      thresholds_dict,
            # PLACEHOLDER — update threshold to a chosen precision target after OOF investigation.
            # Do not use 0.5 for deployment; pick the relevant key from 'thresholds' dict instead.
            "threshold":       0.5,
            "model_name":      best_name,
            "best_params":     best_params,
            "trained_on":      head_name,
            "n_pca":           best_n_pca,
            "seed":            SEED,
            "precision_targets": PREC_TARGETS,
            "option":          "OOF",
        }, f)
    print(f"\n  Saved bundle: {pkl_path}")
    print(f"  Thresholds (target→t_p):")
    for tp, tv in thresholds_dict.items():
        print(f"    {tp:.0%} → {tv:.3f}" if not np.isnan(tv) else f"    {tp:.0%} → UNREACHABLE")

    return sweep_results


# ── Main ──────────────────────────────────────────────────────────────────────
splits_path = Path(SPLITS_DIR)
all_results = {}

for head in HEADS:
    all_results[head] = train_head(head, splits_path)

print(f"\n{'='*60}\nOOF PIPELINE COMPLETE\n{'='*60}")
print(f"Outputs: {OOF_CV_DIR}")
print(f"Models:  {MODELS_DIR}")
