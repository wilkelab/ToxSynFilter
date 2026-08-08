"""
ToxNatFilterPipeline/train/01_train_toxfilter.py

OOF-driven precision-sweep ToxFilter training with multi-metric model selection.

Pipeline per head (bc / meta):
  1. Stage-1 GridSearchCV: 5 model families x coarse grid, 5-fold StratifiedGroupKFold.
  2. Stage-2 GridSearchCV: top-2 families from Stage 1 x expanded grid.
  3. cross_val_predict (OOF) on train with Stage-2 winner.
  4. Refit on full train; score test once.
  5. Score sentinel.csv (BC head only).
  6. Sweep precision targets [10..90]% on OOF scores; write per-target outputs.
  7. Save model bundle with all thresholds.

Model selection refits on AP by default, or on recall at a required precision
target via --refit-metric:
  --refit-metric ap        (default)
  --refit-metric recall_at_p60
  --refit-metric recall_at_p65
    ...
  --refit-metric recall_at_p80

Usage:
    python 01_train_toxfilter.py
    python 01_train_toxfilter.py --head both --refit-metric recall_at_p70
    python 01_train_toxfilter.py --families MLP SVM --pca-components 125 200 300 500
    python 01_train_toxfilter.py --families MLP SVM --scaling after_pca
"""
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

# ─── PARALLELISM NOTE ────────────────────────────────────────────────────────
# n_jobs=48 inside GridSearchCV and cross_val_predict (CPU sklearn only).
# No CUDA / GPU calls in this script. ESMC embeddings are read from CSV.
# If a hang or nvidia-smi issue ever appears, this is the spot to revisit.
# Multi-metric scoring is done inside the same GridSearchCV pass. GridSearchCV
# uses refit=False; selection is applied globally across the combined stage grid,
# then the selected estimator is built from the selected parameter row.
# ─────────────────────────────────────────────────────────────────────────────

# ==================== CONFIGURATION ====================
import sys as _sys                                        # noqa: E402
_sys.path.insert(0, str(_REPO))
from data_paths import CANONICAL_SPLITS                    # noqa: E402
SPLITS_DIR   = str(CANONICAL_SPLITS)   # was splits_mfix_real (did not exist)
OUTPUT_DIR   = "outputs_0513/0513_run/just_AP_BC/outputs_revamped_OOF_multimetric_focused"
# WRITE target for standalone runs. Deliberately NOT models/mfix0611/ — pointing it
# there would let a standalone run overwrite the canonical bundles. The orchestrator
# passes --models-dir explicitly. models/0513_run itself is archived; this recreates it.
MODELS_DIR   = str(_REPO / "models/0513_run/just_AP")
SEED         = 5132026
N_CV_FOLDS   = 5
N_EMBED_DIMS = 960
N_JOBS       = 48          # ← see PARALLELISM NOTE above
SVM_PROBABILITY = False   # False uses decision_function scores and avoids SVC probability calibration.
PCA_COMPONENTS   = [40, 60, 80, 100, 200, 300, 500]
PREC_TARGETS_DEFAULT = [ 0.10, 0.20, 0.30,  0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
RECALL_PRECISION_TARGETS_DEFAULT = [0.60, 0.65, 0.70, 0.75, 0.80]
REFIT_METRIC = "ap"
MIN_SUPPORT  = 20
# =======================================================

import os
import json
import pickle
import random
import shlex
import sys
from datetime import datetime

sys.path.insert(0, str(_find_repo_root()))
from colors import GENERATED, NATURAL, TOX_CM_CMAP, META_CM_CMAP
from figures.figure_style import FS                                          # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402
from figures.cm_plotnine import cm_style, CM_COUNT_SIZE, CM_PCT_SIZE          # noqa: E402

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
import argparse
from functools import partial

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    make_scorer, matthews_corrcoef, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument("--head",               default="bc", choices=["bc", "meta", "both"],
                     help="Which ToxFilter head(s) to train.")
_parser.add_argument("--include-metagenomic", action="store_true",
                     help="Shorthand for --head both.")
_parser.add_argument("--splits-dir",   default=SPLITS_DIR)
_parser.add_argument("--output-dir",   default=OUTPUT_DIR)
_parser.add_argument("--models-dir",   default=MODELS_DIR)
_parser.add_argument("--seed",         type=int,   default=SEED)
_parser.add_argument("--pca-components", nargs="+", type=int, default=PCA_COMPONENTS)
_parser.add_argument("--families", nargs="+", default=None,
                     help="Optional model families to run, e.g. --families MLP SVM")
_parser.add_argument("--precision-targets", nargs="+", type=float, default=PREC_TARGETS_DEFAULT)
_parser.add_argument("--recall-precision-targets", nargs="+", type=float,
                     default=RECALL_PRECISION_TARGETS_DEFAULT,
                     help="Precision floors used for recall-at-precision CV scoring.")
_parser.add_argument("--refit-metric", default=REFIT_METRIC,
                     help="Metric used to select the best estimator (default: ap).")
_parser.add_argument("--min-support",  type=int,   default=MIN_SUPPORT)
_parser.add_argument("--n-jobs",       type=int,   default=N_JOBS)
_parser.add_argument("--svm-probability", action="store_true",
                     help="Use calibrated SVC predict_proba. Slower; decision_function scores are the default.")
_parser.add_argument("--scaling", default="none", choices=["none", "after_pca"],
                     help="Feature scaling for scale-sensitive families (LR/SVM/MLP). "
                          "none = PCA->clf (default); after_pca = PCA->StandardScaler->clf.")
_parser.add_argument("--regenerate-canonical", action="store_true",
                     help="Retarget seed/--models-dir/--output-dir at the canonical "
                          "mfix0611 seed 5132030 tree, to reproduce the shipped bundle. "
                          "OVERWRITES models/mfix0611/seed_5132030/. Any of those three "
                          "flags passed explicitly still wins.")
_args, _ = _parser.parse_known_args()

# ── --regenerate-canonical ────────────────────────────────────────────────────
# The bare defaults above deliberately write to models/0513_run/ so a stray run cannot
# clobber the canonical bundles. That safety makes `python 01_train_toxfilter.py`
# non-reproducing, so this flag is the documented way back. It only replaces values the
# caller left at the module default, so an explicit --seed/--models-dir/--output-dir
# still wins. The splits are already canonical (data_paths.CANONICAL_SPLITS).
if _args.regenerate_canonical:
    _canon_head = "both" if _args.include_metagenomic else _args.head
    if _canon_head == "both":
        _parser.error("--regenerate-canonical needs a single head: pass --head bc or "
                      "--head meta (the canonical tree stores the two heads in "
                      "separate directories, so they are regenerated one at a time).")
    _arm = {"bc": ("AP-based_BC", "outputs_01_AP_BC_Training_OOF"),
            "meta": ("AP-based_META", "outputs_01_AP_META_Training_OOF")}[_canon_head]
    _seed_dir = "seed_5132030"
    if _args.seed == SEED:
        _args.seed = 5132030
    if _args.models_dir == MODELS_DIR:
        _args.models_dir = str(_REPO / f"models/mfix0611/{_seed_dir}/{_arm[0]}")
    if _args.output_dir == OUTPUT_DIR:
        _args.output_dir = str(
            _REPO / f"ToxNatFilterPipeline/outputs_model_training_0611/{_seed_dir}/{_arm[1]}")
    print("[--regenerate-canonical] head=%s seed=%s" % (_canon_head, _args.seed))
    print("  models -> %s   (OVERWRITES the canonical bundle)" % _args.models_dir)
    print("  outputs-> %s" % _args.output_dir)

SPLITS_DIR   = _args.splits_dir
OUTPUT_DIR   = _args.output_dir
MODELS_DIR   = _args.models_dir
SEED         = _args.seed
PCA_COMPONENTS = sorted(_args.pca_components)
MODEL_FAMILIES = _args.families
PREC_TARGETS = sorted(_args.precision_targets)
RECALL_PRECISION_TARGETS = sorted(_args.recall_precision_targets)
REFIT_METRIC = _args.refit_metric
MIN_SUPPORT  = _args.min_support
N_JOBS       = _args.n_jobs
SVM_PROBABILITY = _args.svm_probability
SCALING_MODE = _args.scaling

_head = _args.head
if _args.include_metagenomic:
    _head = "both"
HEADS = {"bc": ["bindcraft"], "meta": ["metagenomic"], "both": ["bindcraft", "metagenomic"]}[_head]

OOF_CV_DIR = os.path.join(OUTPUT_DIR, "OOF_CV")
os.makedirs(OOF_CV_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RECALL_METRIC_NAMES = {
    p: f"recall_at_p{int(round(p * 100)):02d}"
    for p in RECALL_PRECISION_TARGETS
}


def write_run_manifest():
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "command": " ".join(shlex.quote(arg) for arg in sys.argv),
        "unknown_args": _,
        "parsed_args": vars(_args),
        "resolved_config": {
            "head_arg": _args.head,
            "include_metagenomic": _args.include_metagenomic,
            "heads_to_run": HEADS,
            "splits_dir": SPLITS_DIR,
            "output_dir": OUTPUT_DIR,
            "oof_cv_dir": OOF_CV_DIR,
            "models_dir": MODELS_DIR,
            "seed": SEED,
            "n_cv_folds": N_CV_FOLDS,
            "n_embed_dims": N_EMBED_DIMS,
            "n_jobs": N_JOBS,
            "svm_probability": SVM_PROBABILITY,
            "scaling_mode": SCALING_MODE,
            "pca_components": PCA_COMPONENTS,
            "families": MODEL_FAMILIES,
            "precision_targets": PREC_TARGETS,
            "recall_precision_targets": RECALL_PRECISION_TARGETS,
            "recall_metric_names": RECALL_METRIC_NAMES,
            "refit_metric": REFIT_METRIC,
            "min_support": MIN_SUPPORT,
        },
    }
    with open(os.path.join(OOF_CV_DIR, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    with open(os.path.join(OOF_CV_DIR, "command.txt"), "w") as f:
        f.write(manifest["command"] + "\n")


write_run_manifest()

MODEL_FAMILY_ALIASES = {
    "lr": "Logistic Regression",
    "logistic": "Logistic Regression",
    "logistic_regression": "Logistic Regression",
    "svm": "SVM",
    "rf": "Random Forest",
    "random_forest": "Random Forest",
    "xgb": "XGBoost",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "dummy": "Dummy",
}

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


# ── Score/CV helpers ─────────────────────────────────────────────────────────
def _positive_scores(y_score):
    """Return positive-class score column from predict_proba/decision_function outputs."""
    scores = np.asarray(y_score)
    if scores.ndim == 2:
        return scores[:, 1]
    return scores


def score_response_method(estimator):
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise AttributeError("Estimator must expose predict_proba or decision_function.")


def estimator_scores(estimator, X):
    method = score_response_method(estimator)
    raw_scores = getattr(estimator, method)(X)
    return _positive_scores(raw_scores)


def average_precision_estimator_score(estimator, X, y_true):
    return average_precision_score(y_true, estimator_scores(estimator, X), pos_label=1)


def recall_at_precision_score(y_true, y_score, target_precision=0.70, min_support=MIN_SUPPORT):
    """Max recall among PR-curve thresholds with precision >= target_precision.

    min_support is applied on the validation fold to avoid rewarding tiny
    high-precision points that only predict a handful of toxic sequences.
    """
    scores = _positive_scores(y_score)
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return 0.0

    precision, recall, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
    best_recall = 0.0
    for i, threshold in enumerate(thresholds):
        n_pred = int((scores >= threshold).sum())
        if n_pred < min_support:
            continue
        if precision[i] >= target_precision:
            best_recall = max(best_recall, float(recall[i]))
    return best_recall


def recall_at_precision_estimator_score(estimator, X, y_true, target_precision=0.70, min_support=MIN_SUPPORT):
    return recall_at_precision_score(
        y_true,
        estimator_scores(estimator, X),
        target_precision=target_precision,
        min_support=min_support,
    )


def cross_val_score_vector(estimator, X, y, groups):
    method = score_response_method(estimator)
    raw_scores = cross_val_predict(
        estimator, X, y,
        cv=StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED),
        groups=groups, method=method, n_jobs=N_JOBS,
    )
    return _positive_scores(raw_scores), method


def threshold_for_precision(y_true, scores, target_precision, min_support=MIN_SUPPORT):
    """Lowest score threshold that reaches target precision with support."""
    precision, _, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
    for i, threshold in enumerate(thresholds):
        n_pred = int((scores >= threshold).sum())
        if n_pred < min_support:
            continue
        if precision[i] >= target_precision:
            return float(threshold)
    return float("nan")


def make_scoring_dict():
    scoring = {
        "ap": average_precision_estimator_score,
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score),
        "f05": make_scorer(fbeta_score, beta=0.5, pos_label=1),
        "mcc": make_scorer(matthews_corrcoef),
    }
    for p, metric_name in RECALL_METRIC_NAMES.items():
        scoring[metric_name] = partial(
            recall_at_precision_estimator_score,
            target_precision=p,
            min_support=MIN_SUPPORT,
        )
    return scoring


def metric_label(metric_name):
    labels = {
        "ap": "AP",
        "precision": "Precision",
        "recall": "Recall",
        "f05": "F0.5",
        "mcc": "MCC",
    }
    if metric_name.startswith("recall_at_p"):
        return f"Recall@P{metric_name.removeprefix('recall_at_p')}"
    return labels.get(metric_name, metric_name)


def count_param_combos(param_grid):
    grids = param_grid if isinstance(param_grid, list) else [param_grid]
    return int(sum(np.prod([len(v) for v in grid.values()]) for grid in grids))


def validate_selection_config(scoring):
    if REFIT_METRIC not in scoring:
        valid = ", ".join(scoring.keys())
        raise ValueError(f"--refit-metric must be one of: {valid}")


def selection_description():
    return REFIT_METRIC


def rank_stage_grid(full_cv_df):
    """Rank all parameter rows in a stage-level combined CV results table.
    Dummy classifier is excluded from winner selection (reported as a floor only)."""
    ranked = full_cv_df[full_cv_df["Model"] != "Dummy"].copy()
    ranked["Best AP In Stage"] = ranked["mean_test_ap"].max()
    ranked["AP Drop From Stage Best"] = ranked["Best AP In Stage"] - ranked["mean_test_ap"]

    return ranked.sort_values(
        [f"mean_test_{REFIT_METRIC}", "mean_test_ap"],
        ascending=[False, False],
    )


def select_unique_model_rows(full_cv_df):
    """Select the best row per model family after global stage-level ranking."""
    ranked = rank_stage_grid(full_cv_df)
    rows = []
    seen = set()
    for _, row in ranked.iterrows():
        model_name = row["Model"]
        if model_name in seen:
            continue
        rows.append(row)
        seen.add(model_name)
    return pd.DataFrame(rows)


def build_pipeline_from_row(pipelines_dict, row):
    pipeline, _ = pipelines_dict[row["Model"]]
    return clone(pipeline).set_params(**row["params"])


def build_pipeline_from_stage_row(pipelines_by_stage, row):
    stage_tag = row["stage_tag"]
    return build_pipeline_from_row(pipelines_by_stage[stage_tag], row)


def normalize_model_family(name):
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    return MODEL_FAMILY_ALIASES.get(key, name)


def filter_model_families(pipelines_dict):
    if MODEL_FAMILIES is None:
        return pipelines_dict

    requested = {normalize_model_family(name) for name in MODEL_FAMILIES}
    filtered = {k: v for k, v in pipelines_dict.items() if k in requested}
    if not filtered:
        valid = ", ".join(pipelines_dict.keys())
        raise ValueError(f"No requested --families matched. Requested={sorted(requested)}; valid={valid}")
    return filtered


# ── Model families ────────────────────────────────────────────────────────────
def make_scaled_pipeline(clf):
    """PCA -> (optional StandardScaler) -> clf for scale-sensitive families.

    Inserts StandardScaler on the PCA scores only when SCALING_MODE == 'after_pca'.
    PCA centers but does not scale to unit variance, so high-variance PCs otherwise
    dominate distance/gradient behavior for LR/SVM/MLP. Param grids reference only
    pca__* / clf__* so they are unaffected by the scaler step.
    """
    steps = [("pca", PCA(random_state=SEED))]
    if SCALING_MODE == "after_pca":
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def _coarse_pca_components():
    """Small PCA subset for Stage-1 family triage (Stage 2 uses full PCA_COMPONENTS)."""
    preferred = [c for c in (60, 100, 300) if c in PCA_COMPONENTS]
    return preferred if preferred else PCA_COMPONENTS[: min(3, len(PCA_COMPONENTS))]


def make_pipelines_coarse(spw=1.0):
    """Stage-1: small coarse grids for model-family triage (not deep tuning).

    spw: scale_pos_weight for XGBoost = n_nontoxic/n_toxic (mirrors class_weight='balanced').
    """
    PCA_COARSE = _coarse_pca_components()
    all_coarse = {
        "Logistic Regression": (
            make_scaled_pipeline(
                LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")
            ),
            {"pca__n_components": PCA_COARSE,
             "clf__C": [0.1, 1, 10]},
        ),
        "SVM": (
            make_scaled_pipeline(
                SVC(random_state=SEED, probability=SVM_PROBABILITY,
                    class_weight="balanced", cache_size=2000)
            ),
            [
                {"pca__n_components": PCA_COARSE,
                 "clf__kernel": ["linear"],
                 "clf__C": [0.1, 1, 10]},
                {"pca__n_components": PCA_COARSE,
                 "clf__kernel": ["rbf"],
                 "clf__C": [1, 10, 100],
                 "clf__gamma": ["scale", 0.01]},
            ],
        ),
        "Random Forest": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COARSE,
             "clf__n_estimators": [100, 300],
             "clf__max_depth": [None, 10],
             "clf__min_samples_leaf": [1, 2],
             "clf__max_features": ["sqrt"]},
        ),
        "XGBoost": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", XGBClassifier(
                    tree_method="hist", n_jobs=1, random_state=SEED,
                    eval_metric="logloss", verbosity=0,
                    scale_pos_weight=spw,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                )),
            ]),
            {"pca__n_components": PCA_COARSE,
             "clf__n_estimators": [100, 300],
             "clf__max_depth": [3, 5],
             "clf__learning_rate": [0.03, 0.1],
             "clf__min_child_weight": [1, 5]},
        ),
        "Dummy": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", DummyClassifier(strategy="stratified", random_state=SEED)),
            ]),
            {"pca__n_components": [PCA_COARSE[0]]},   # single param — just needs one entry
        ),
        "MLP": (
            make_scaled_pipeline(
                MLPClassifier(max_iter=500, random_state=SEED, early_stopping=False)
            ),
            {"pca__n_components": PCA_COARSE,
             "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
             "clf__alpha": [1e-4, 1e-3, 1e-2],
             "clf__learning_rate_init": [5e-4, 1e-3]},
        ),
    }
    return filter_model_families(all_coarse)


def make_pipelines_refined(top_two_names, head_name="bindcraft", spw=1.0):
    """Stage-2: expanded grids for the top-2 families only.

    head_name controls two QC-driven constraints:
      - bindcraft (~4.7k samples): cap RF n_estimators at 400, drop large MLP nets.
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
            make_scaled_pipeline(
                LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")
            ),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
             "clf__solver": ["lbfgs", "liblinear"]},
        ),
        "SVM": (
            make_scaled_pipeline(
                SVC(random_state=SEED, probability=SVM_PROBABILITY,
                    class_weight="balanced", cache_size=2000)
            ),
            # PCA capped at 3 values in Stage 2 — full 6-value sweep is too slow on meta (~22k samples)
            [
                {"pca__n_components": [100, 200, 300],
                 "clf__kernel": ["linear"],
                 "clf__C": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]},
                {"pca__n_components": [100, 200, 300],
                 "clf__kernel": ["rbf"],
                 "clf__C": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
                 "clf__gamma": ["scale", "auto", 0.001, 0.003, 0.01, 0.03, 0.05]},
            ],
        ),
        "Random Forest": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": rf_n_est,
             "clf__max_depth": [None, 5, 10, 15, 25],
             "clf__min_samples_split": [2, 3, 5, 8]},
        ),
        "XGBoost": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", XGBClassifier(
                    tree_method="hist", n_jobs=1, random_state=SEED,
                    eval_metric="logloss", verbosity=0,
                    scale_pos_weight=spw,
                )),
            ]),
            # colsample_bytree dropped — PCA features are already decorrelated
            # learning_rate 0.01 dropped — too slow to converge in Stage 2
            {"pca__n_components": PCA_COMPONENTS,
             "clf__n_estimators": rf_n_est,
             "clf__max_depth": [3, 5, 7],
             "clf__learning_rate": [0.05, 0.1, 0.2],
             "clf__subsample": [0.7, 0.8, 1.0]},
        ),
        "MLP": (
            make_scaled_pipeline(
                MLPClassifier(max_iter=500, random_state=SEED, early_stopping=False)
            ),
            # large nets (256,128) and (128,64,32) dropped for bc head — QC: ~940 samples/fold
            {"pca__n_components": PCA_COMPONENTS,
             "clf__hidden_layer_sizes": mlp_hidden,
             "clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
             "clf__learning_rate_init": [5e-4, 1e-3, 3e-3]},
        ),
    }
    return filter_model_families({k: v for k, v in all_refined.items() if k in top_two_names})


# ── GridSearch helper ─────────────────────────────────────────────────────────
def run_gridsearch(pipelines_dict, X_train, y_train, groups_train, tag):
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scoring     = make_scoring_dict()
    validate_selection_config(scoring)

    print(f"\n{'='*60}")
    print(f"GRIDSEARCHCV [{tag}] — {N_CV_FOLDS}-fold StratifiedGroupKFold  n_jobs={N_JOBS}")
    print(f"Scoring metrics: {', '.join(scoring.keys())}")
    print(f"Selection mode: {selection_description()} (global across combined stage grid)")
    print(f"{'='*60}")

    full_stage_results = []

    for name, (pipeline, param_grid) in pipelines_dict.items():
        n_combos = count_param_combos(param_grid)
        print(f"\n  {name}  |  grid size: {n_combos} × {N_CV_FOLDS} folds")

        gs = GridSearchCV(
            pipeline, param_grid, cv=cv_strategy, scoring=scoring,
            refit=False, n_jobs=N_JOBS, return_train_score=False, verbose=1,
        )
        gs.fit(X_train, y_train, groups=groups_train)

        full_cv_df = pd.DataFrame(gs.cv_results_)
        full_cv_df.insert(0, "Model", name)
        full_cv_df.insert(1, "stage_tag", tag)
        safe_name = name.lower().replace(" ", "_")
        full_path = os.path.join(OOF_CV_DIR, f"gridsearch_full_{tag}_{safe_name}.csv")
        full_cv_df.to_csv(full_path, index=False)
        full_stage_results.append(full_cv_df)

        print(f"  Full grid saved: {full_path}")

    full_stage_df = pd.concat(full_stage_results, ignore_index=True)
    full_stage_path = os.path.join(OOF_CV_DIR, f"gridsearch_full_{tag}_ALL.csv")
    full_stage_df.to_csv(full_stage_path, index=False)

    selected_rows = select_unique_model_rows(full_stage_df)
    selected_models = {}
    cv_results = []
    selection_metric = REFIT_METRIC

    for _, selected in selected_rows.iterrows():
        selected_models[selected["Model"]] = build_pipeline_from_row(pipelines_dict, selected)
        selection_score = selected[f"mean_test_{selection_metric}"]
        row = {
            "Model":               selected["Model"],
            "Best Params":         str(selected["params"]),
            "Selection Metric":     selection_metric,
            "Selection Score":      selection_score,
            "Best AP In Stage":     selected["Best AP In Stage"],
            "AP Drop From Stage Best": selected["AP Drop From Stage Best"],
        }
        for metric_name in scoring.keys():
            label = metric_label(metric_name)
            row[f"CV {label} (mean)"] = selected[f"mean_test_{metric_name}"]
            row[f"CV {label} (std)"]  = selected[f"std_test_{metric_name}"]
        cv_results.append(row)

        print(f"\n  Selected {selected['Model']} params: {selected['params']}")
        print(f"  CV AP: {row['CV AP (mean)']:.3f} ± {row['CV AP (std)']:.3f}  "
              f"Recall@P70: {row.get('CV Recall@P70 (mean)', float('nan')):.3f}  "
              f"{metric_label(row['Selection Metric'])}: {selection_score:.3f}  "
              f"stage AP drop: {row['AP Drop From Stage Best']:.4f}")

    cv_df = pd.DataFrame(cv_results)
    print(f"\n  Combined stage grid saved: {full_stage_path}")
    return selected_models, cv_df, full_stage_df


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(y_true, scores, threshold, tag):
    # scores may be predict_proba probabilities or SVM decision_function margins.
    y_pred = (scores >= threshold).astype(int)
    ap   = average_precision_score(y_true, scores, pos_label=1)
    auc  = roc_auc_score(y_true, scores)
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
    p = (
        pln.ggplot(cm_df, pln.aes(x="Predicted", y="Actual", fill="Percentage"))
        + pln.geom_tile(color="white", size=1)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=14)
        + pln.geom_text(pln.aes(label="Pct", color="text_color"), size=9, nudge_y=-0.2)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(cmap, limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(x="Predicted", y="Actual", fill=fill_label)
        + pln.theme_minimal()
        + cm_style("one_col")
    )
    # Diagnostic CM: keeps a long title ("OOF confusion matrix - BC @ 75% prec
    # (thr=0.832)"), which will not fit a one_col panel, so it gets the wider column.
    save_plotnine(p, str(fname).removesuffix(".png"),
                  width_in=5.0, aspect=0.70)


# ── Per-head training ─────────────────────────────────────────────────────────
def train_head(head_name, splits_dir):
    cmap      = META_CM_CMAP if head_name == "metagenomic" else TOX_CM_CMAP
    label_map = {"bindcraft": "bc", "metagenomic": "meta"}
    short     = label_map[head_name]

    print(f"\n{'#'*60}\nOOF TRAINING: {head_name.upper()}\n{'#'*60}")

    splits_dir = Path(splits_dir)
    _, X_train, y_train, groups_train = load_split(splits_dir / f"Train_{head_name}.csv")
    _, X_test,  y_test,  groups_test  = load_split(splits_dir / f"Test_{head_name}.csv")

    overlap = set(groups_train) & set(groups_test)
    if overlap:
        raise ValueError(
            f"[{head_name}] cluster_rep leakage: {len(overlap)} group(s) appear in both "
            f"Train and Test splits (e.g. {sorted(overlap)[:5]}). Fix the split generation."
        )

    n_tox  = int((y_train == 1).sum())
    n_non  = int((y_train == 0).sum())
    spw    = n_non / n_tox if n_tox > 0 else 1.0   # XGBoost scale_pos_weight = n_neg/n_pos
    print(f"  Train: {len(y_train):,}  ({n_non:,} nontoxic / {n_tox:,} toxic)  spw={spw:.2f}")
    print(f"  Test:  {len(y_test):,}  ({int((y_test==0).sum()):,} nontoxic / {int((y_test==1).sum()):,} toxic)")

    # ── Stage 1: coarse grid across all 5 families ────────────────────────────
    print(f"\n  === STAGE 1: coarse grid (all 5 families) ===")
    pipelines_s1 = make_pipelines_coarse(spw=spw)
    best_models_s1, cv_df_s1, full_df_s1 = run_gridsearch(
        pipelines_s1, X_train, y_train, groups_train, f"{head_name}_stage1"
    )
    cv_df_s1["stage"] = 1
    cv_df_s1.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}_stage1.csv"), index=False)
    top2_names = cv_df_s1.head(2)["Model"].tolist()
    print(f"\n  Top-2 families for Stage 2: {top2_names}")

    # ── Stage 2: refined grid for top-2 ──────────────────────────────────────
    print(f"\n  === STAGE 2: refined grid ({top2_names}) ===")
    pipelines_s2 = make_pipelines_refined(top2_names, head_name=head_name, spw=spw)
    best_models_s2, cv_df_s2, full_df_s2 = run_gridsearch(
        pipelines_s2,
        X_train, y_train, groups_train, f"{head_name}_stage2"
    )
    cv_df_s2["stage"] = 2
    cv_df_s2.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}_stage2.csv"), index=False)

    # Concatenate summaries and pick the final winner globally across Stage 1+2.
    cv_df_all = pd.concat([cv_df_s1, cv_df_s2], ignore_index=True)
    cv_df_all.to_csv(os.path.join(OOF_CV_DIR, f"cv_results_{short}.csv"), index=False)

    full_df_all = pd.concat([full_df_s1, full_df_s2], ignore_index=True)
    full_df_all_path = os.path.join(OOF_CV_DIR, f"gridsearch_full_{short}_ALL_STAGES.csv")
    full_df_all.to_csv(full_df_all_path, index=False)
    final_row = rank_stage_grid(full_df_all).iloc[0]
    final_selection = final_row.to_frame().T
    final_selection.to_csv(os.path.join(OOF_CV_DIR, f"final_selection_{short}.csv"), index=False)

    pipelines_by_stage = {
        f"{head_name}_stage1": pipelines_s1,
        f"{head_name}_stage2": pipelines_s2,
    }
    best_name     = final_row["Model"]
    best_pipeline = build_pipeline_from_stage_row(pipelines_by_stage, final_row)
    best_params   = str(final_row["params"])
    best_n_pca    = best_pipeline.named_steps["pca"].n_components
    print(f"\n  Final winner by {selection_description()} across Stage 1+2: "
          f"{best_name} ({final_row['stage_tag']})  n_pca={best_n_pca}  params={best_params}")
    print(f"  Full Stage 1+2 grid saved: {full_df_all_path}")

    # ── OOF scores ────────────────────────────────────────────────────────────
    pipeline_oof = clone(best_pipeline)
    print(f"\n  Running cross_val_predict ({N_CV_FOLDS}-fold) for OOF scores ... (n_jobs={N_JOBS})")
    oof_scores, score_method = cross_val_score_vector(pipeline_oof, X_train, y_train, groups_train)
    print(f"  Score method: {score_method}")

    # ── Refit on full train; score test ───────────────────────────────────────
    print(f"  Refitting on full train ...")
    pipeline_final = clone(best_pipeline)
    pipeline_final.fit(X_train, y_train)
    scores_test = estimator_scores(pipeline_final, X_test)

    # Sentinel scoring and PR/ROC plots are deferred to after the Platt block so
    # that they always use pipeline_final (which may be replaced by pipeline_platt
    # for SVM winners). See "── Sentinel + PR/ROC (post-Platt)" section below.
    sent_path = splits_dir / "sentinel.csv"
    sentinel_scores = None   # populated post-Platt

    # ── Precision sweep ───────────────────────────────────────────────────────
    sweep_results   = []          # rows for thresholds_summary
    point_annots    = []          # precision-target annotation points for PR plot

    for p_target in PREC_TARGETS:
        pct_label = f"{int(p_target * 100):02d}pct"
        prec_dir  = os.path.join(OOF_CV_DIR, f"Precision_{pct_label}")
        os.makedirs(prec_dir, exist_ok=True)

        # Find threshold on OOF using exact score thresholds, so this works for
        # both probabilities and SVM decision_function margins.
        t_p = threshold_for_precision(y_train, oof_scores, p_target, min_support=MIN_SUPPORT)
        unreachable = np.isnan(t_p)

        if unreachable:
            print(f"  [Precision_{pct_label}] UNREACHABLE — no threshold achieved "
                  f"{p_target:.0%} precision with n_pred >= {MIN_SUPPORT}")
            sweep_row = {
                "target_p": p_target, "t_p": float("nan"), "unreachable": True,
                "oof_prec": float("nan"), "oof_rec": float("nan"),
                "oof_mcc":  float("nan"), "oof_f05": float("nan"), "oof_n_pred": 0,
                "test_prec": float("nan"), "test_rec": float("nan"),
                "test_mcc":  float("nan"), "test_f05": float("nan"), "test_n_pred": 0,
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
        m_oof  = compute_metrics(y_train, oof_scores,  t_p, f"OOF  {p_target:.0%}")
        m_test = compute_metrics(y_test,  scores_test, t_p, f"Test {p_target:.0%}")

        sweep_row = {
            "target_p":   p_target, "t_p": t_p, "unreachable": False,
            "oof_prec":   m_oof["precision"],  "oof_rec":   m_oof["recall"],
            "oof_mcc":    m_oof["mcc"],        "oof_f05":   m_oof["f05"],
            "oof_n_pred": m_oof["n_predicted_toxic"],
            "test_prec":  m_test["precision"], "test_rec":  m_test["recall"],
            "test_mcc":   m_test["mcc"],       "test_f05":  m_test["f05"],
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

    # Thresholds summary and PR/ROC plots are written after the Platt block so
    # they reflect the final score space (decision_function for non-SVM, calibrated
    # probabilities for SVM). See "── Sentinel + PR/ROC (post-Platt)" below.

    # ── Platt recalibration (SVM winners only) ────────────────────────────────
    platt_applied = False
    if best_name == "SVM":
        print(f"\n  [Platt] SVM winner detected — recalibrating with probability=True ...")
        orig_clf = best_pipeline.named_steps["clf"]
        # Preserve the scaler step (if SCALING_MODE == "after_pca") so the recalibrated
        # SVM bundle matches how the winner was selected/trained. Dropping it here would
        # silently feed unscaled PC scores to a clf trained on scaled ones.
        platt_steps = [("pca", PCA(n_components=best_n_pca, random_state=SEED))]
        if SCALING_MODE == "after_pca":
            platt_steps.append(("scaler", StandardScaler()))
        platt_steps.append(("clf", SVC(
            kernel=orig_clf.kernel, C=orig_clf.C, gamma=orig_clf.gamma,
            probability=True, class_weight=orig_clf.class_weight,
            random_state=SEED, cache_size=orig_clf.cache_size,
        )))
        pipeline_platt = Pipeline(platt_steps)
        cv_platt = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
        print(f"  [Platt] cross_val_predict ({N_CV_FOLDS}-fold, n_jobs={N_JOBS}) ...")
        platt_oof_raw = cross_val_predict(
            pipeline_platt, X_train, y_train,
            cv=cv_platt, groups=groups_train,
            method="predict_proba", n_jobs=N_JOBS,
        )
        oof_scores = platt_oof_raw[:, 1]
        print(f"  [Platt] Refitting on full train ...")
        pipeline_platt.fit(X_train, y_train)
        scores_test = pipeline_platt.predict_proba(X_test)[:, 1]
        pipeline_final = pipeline_platt
        score_method = "predict_proba"
        platt_applied = True
        # Re-sweep thresholds on calibrated OOF probabilities
        sweep_results = []
        point_annots  = []
        print(f"  [Platt] Re-sweeping precision targets on calibrated OOF ...")
        for p_target in PREC_TARGETS:
            pct_label = f"{int(p_target * 100):02d}pct"
            prec_dir  = os.path.join(OOF_CV_DIR, f"Precision_{pct_label}")
            os.makedirs(prec_dir, exist_ok=True)
            t_p = threshold_for_precision(y_train, oof_scores, p_target, min_support=MIN_SUPPORT)
            unreachable = np.isnan(t_p)
            if unreachable:
                sweep_results.append({
                    "target_p": p_target, "t_p": float("nan"), "unreachable": True,
                    "oof_prec": float("nan"), "oof_rec": float("nan"),
                    "oof_mcc": float("nan"), "oof_f05": float("nan"), "oof_n_pred": 0,
                    "test_prec": float("nan"), "test_rec": float("nan"),
                    "test_mcc": float("nan"), "test_f05": float("nan"), "test_n_pred": 0,
                })
                continue
            m_oof  = compute_metrics(y_train, oof_scores,  t_p, f"OOF  {p_target:.0%}")
            m_test = compute_metrics(y_test,  scores_test, t_p, f"Test {p_target:.0%}")
            sweep_results.append({
                "target_p": p_target, "t_p": t_p, "unreachable": False,
                "oof_prec": m_oof["precision"],  "oof_rec": m_oof["recall"],
                "oof_mcc":  m_oof["mcc"],        "oof_f05": m_oof["f05"],
                "oof_n_pred": m_oof["n_predicted_toxic"],
                "test_prec": m_test["precision"], "test_rec": m_test["recall"],
                "test_mcc":  m_test["mcc"],       "test_f05": m_test["f05"],
                "test_n_pred": m_test["n_predicted_toxic"],
            })
            point_annots.append({"recall": m_oof["recall"],  "precision": m_oof["precision"],
                                  "label": f"{p_target:.0%}", "curve": "OOF (train)"})
            point_annots.append({"recall": m_test["recall"], "precision": m_test["precision"],
                                  "label": f"{p_target:.0%}", "curve": "Test"})
            save_cm_plot(m_oof["cm"],
                         f"OOF confusion matrix (Platt) — {head_name} @ {p_target:.0%} (thr={t_p:.3f})",
                         os.path.join(prec_dir, f"cm_oof_{short}.png"), cmap=cmap)
            save_cm_plot(m_test["cm"],
                         f"Test confusion matrix (Platt) — {head_name} @ {p_target:.0%} (thr={t_p:.3f})",
                         os.path.join(prec_dir, f"cm_test_{short}.png"), cmap=cmap)
            pd.DataFrame([
                {**{k: v for k, v in m_oof.items()  if k != "cm"}, "split": "OOF",  "target_p": p_target, "unreachable": False},
                {**{k: v for k, v in m_test.items() if k != "cm"}, "split": "Test", "target_p": p_target, "unreachable": False},
            ]).to_csv(os.path.join(prec_dir, f"metrics_{short}.csv"), index=False)
        print(f"  [Platt] Done.")

    # ── Sentinel + PR/ROC (post-Platt) ───────────────────────────────────────
    # pipeline_final is now fully decided (Platt-recalibrated for SVM, plain otherwise).
    # Recompute PR/ROC curves and sentinel scores from the final score space.
    oof_scores_final  = oof_scores    # already updated by Platt block if applicable
    scores_test_final = scores_test   # already updated by Platt block if applicable

    # Recompute PR/ROC data from final scores
    prec_oof_f, rec_oof_f, _ = precision_recall_curve(y_train, oof_scores_final, pos_label=1)
    prec_tst_f, rec_tst_f, _ = precision_recall_curve(y_test,  scores_test_final, pos_label=1)
    pr_rows_f = (
        [{"precision": float(p), "recall": float(r), "curve": "OOF (train)"}
         for p, r in zip(prec_oof_f, rec_oof_f)]
        + [{"precision": float(p), "recall": float(r), "curve": "Test"}
           for p, r in zip(prec_tst_f, rec_tst_f)]
    )
    pr_df_f = pd.DataFrame(pr_rows_f)
    pr_df_f.to_csv(os.path.join(OOF_CV_DIR, f"pr_curves_{short}.csv"), index=False)

    fpr_oof_f, tpr_oof_f, roc_thr_oof_f = roc_curve(y_train, oof_scores_final, pos_label=1)
    fpr_tst_f, tpr_tst_f, roc_thr_tst_f = roc_curve(y_test,  scores_test_final, pos_label=1)
    auc_oof_f = roc_auc_score(y_train, oof_scores_final)
    auc_tst_f = roc_auc_score(y_test,  scores_test_final)
    roc_rows_f = (
        [{"fpr": float(f), "tpr": float(t), "threshold": float(thr),
          "curve": "OOF (train)", "roc_auc": float(auc_oof_f)}
         for f, t, thr in zip(fpr_oof_f, tpr_oof_f, roc_thr_oof_f)]
        + [{"fpr": float(f), "tpr": float(t), "threshold": float(thr),
            "curve": "Test", "roc_auc": float(auc_tst_f)}
           for f, t, thr in zip(fpr_tst_f, tpr_tst_f, roc_thr_tst_f)]
    )
    roc_df_f = pd.DataFrame(roc_rows_f)
    roc_df_f.to_csv(os.path.join(OOF_CV_DIR, f"auroc_curves_{short}.csv"), index=False)
    pd.DataFrame([
        {"split": "OOF",  "roc_auc": auc_oof_f, "n": len(y_train),
         "n_toxic": int((y_train == 1).sum())},
        {"split": "Test", "roc_auc": auc_tst_f, "n": len(y_test),
         "n_toxic": int((y_test == 1).sum())},
    ]).to_csv(os.path.join(OOF_CV_DIR, f"auroc_summary_{short}.csv"), index=False)

    # Thresholds summary (final sweep_results — updated by Platt re-sweep if applicable)
    pd.DataFrame(sweep_results).to_csv(
        os.path.join(OOF_CV_DIR, f"thresholds_summary_{short}.csv"), index=False
    )

    # PR curve plot
    _main_color = GENERATED if short == "bc" else NATURAL
    _test_color = _main_color + "80"
    pr_pl_f   = pl.from_pandas(pr_df_f)
    annot_pl  = pl.from_pandas(pd.DataFrame(point_annots)) if point_annots else None
    pr_plot = (
        pln.ggplot(pr_pl_f, pln.aes(x="recall", y="precision", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values={"OOF (train)": _main_color, "Test": _test_color})
        + pln.scale_linetype_manual(values={"OOF (train)": "solid", "Test": "solid"})
        + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
        + pln.labs(x="Recall", y="Precision", color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside()
    )
    if annot_pl is not None:
        pr_plot = (
            pr_plot
            + pln.geom_point(pln.aes(x="recall", y="precision", color="curve"),
                             data=annot_pl, size=3, shape="o")
            + pln.geom_text(pln.aes(x="recall", y="precision", label="label"),
                            data=annot_pl, size=FS["annot"], nudge_y=0.03,
                            show_legend=False)
        )
    save_plotnine(pr_plot, os.path.join(OOF_CV_DIR, f"pr_curves_{short}"),
                  width_in=2.56, aspect=0.875)

    _rnd_f = pd.DataFrame({
        "fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
        "threshold": [float("nan"), float("nan")],
        "curve": ["Random classifier", "Random classifier"],
        "roc_auc": [0.5, 0.5],
    })
    roc_pl_f = pl.from_pandas(pd.concat([roc_df_f, _rnd_f], ignore_index=True))
    roc_plot = (
        pln.ggplot(roc_pl_f, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_line(size=1.1)
        + pln.scale_color_manual(values={
            "OOF (train)": _main_color,
            "Test": _test_color,
            "Random classifier": "#CCCCCC",
        })
        + pln.scale_linetype_manual(values={
            "OOF (train)": "solid",
            "Test": "solid",
            "Random classifier": "dashed",
        })
        + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
        # AUCs top-LEFT, legend bottom-RIGHT. Both used to sit bottom-right and collided.
        + pln.annotate("text", x=0.03, y=0.97, ha="left", va="top", size=FS["annot"],
                       label=f"OOF AUC = {auc_oof_f:.3f}")
        + pln.annotate("text", x=0.03, y=0.89, ha="left", va="top", size=FS["annot"],
                       label=f"Test AUC = {auc_tst_f:.3f}")
        + pln.labs(x="False positive rate", y="True positive rate", color="", linetype="")
        + pln.theme_bw()
        + paper_theme()
        + legend_inside(x=.98, y=.02, xj=1, yj=0)
    )
    # Wider than the PR curve: the ROC carries two AUC annotations AND a three-entry
    # legend, which crowd each other at 2.56 in whatever the anchors.
    save_plotnine(roc_plot, os.path.join(OOF_CV_DIR, f"auroc_curves_{short}"),
                  width_in=3.6, aspect=0.875)

    # Sentinel scoring (BC head only) — uses finalized pipeline_final
    if head_name == "bindcraft" and sent_path.exists():
        df_sent = pl.read_csv(sent_path)
        if all(c in df_sent.columns for c in feature_cols):
            X_sent      = df_sent.select(feature_cols).to_numpy()
            scores_sent = estimator_scores(pipeline_final, X_sent)
            ids_sent    = df_sent["ID"].to_list() if "ID" in df_sent.columns else list(range(len(df_sent)))
            src_sent    = df_sent["source_class"].to_list() if "source_class" in df_sent.columns else ["unknown"] * len(df_sent)
            sentinel_scores = {"ID": ids_sent, "source_class": src_sent, "score": scores_sent.tolist()}
            pl.DataFrame(sentinel_scores).write_csv(
                os.path.join(OOF_CV_DIR, f"sentinel_scores_{short}.csv")
            )
            print(f"  Sentinel scores saved ({len(ids_sent)} sequences):")
            for sid, score in zip(ids_sent, scores_sent):
                print(f"    {sid}  score={score:.3f}")
            # Write per-threshold sentinel predictions
            for row in sweep_results:
                p_target = row["target_p"]
                t_p = row["t_p"]
                if np.isnan(t_p):
                    continue
                pct_label = f"{int(p_target * 100):02d}pct"
                prec_dir  = os.path.join(OOF_CV_DIR, f"Precision_{pct_label}")
                os.makedirs(prec_dir, exist_ok=True)
                sent_preds = {
                    "ID":           ids_sent,
                    "source_class": src_sent,
                    "score":        sentinel_scores["score"],
                    f"pred_at_t_{t_p:.3f}": [int(s >= t_p) for s in sentinel_scores["score"]],
                    "target_p":     [p_target] * len(ids_sent),
                    "unreachable":  [False] * len(ids_sent),
                }
                pl.DataFrame(sent_preds).write_csv(
                    os.path.join(prec_dir, f"sentinel_predictions_{short}.csv")
                )
    elif head_name == "metagenomic":
        with open(os.path.join(OOF_CV_DIR, f"sentinel_predictions_{short}_SKIPPED.txt"), "w") as f:
            f.write("Sentinel scoring skipped for the metagenomic head.\n"
                    "All 4 sentinel proteins are BindCraft-designed (T0* IDs); "
                    "scoring them with a metagenomic-trained head is not biologically meaningful.\n")

    # ── META MCC-threshold scan (meta head only) ──────────────────────────────
    meta_mcc_threshold = None
    if head_name == "metagenomic":
        print(f"\n  [MCC scan] Scanning OOF thresholds for max MCC ...")
        unique_thresholds = np.sort(np.unique(oof_scores))
        mcc_rows = []
        for thr in unique_thresholds:
            preds = (oof_scores >= thr).astype(int)
            mcc_val = matthews_corrcoef(y_train, preds)
            mcc_rows.append({"threshold": float(thr), "oof_mcc": float(mcc_val),
                              "n_pred_toxic": int(preds.sum())})
        mcc_scan_df = pd.DataFrame(mcc_rows)
        mcc_scan_df.to_csv(os.path.join(OOF_CV_DIR, "mcc_threshold_scan_meta.csv"), index=False)
        best_mcc_row = mcc_scan_df.loc[mcc_scan_df["oof_mcc"].idxmax()]
        meta_mcc_threshold = float(best_mcc_row["threshold"])
        mcc_summary = {
            "best_oof_threshold": meta_mcc_threshold,
            "best_oof_mcc": float(best_mcc_row["oof_mcc"]),
            "n_pred_toxic_at_best": int(best_mcc_row["n_pred_toxic"]),
        }
        with open(os.path.join(OOF_CV_DIR, "mcc_summary_meta.json"), "w") as f:
            json.dump(mcc_summary, f, indent=2)
        print(f"  [MCC scan] Best OOF MCC threshold: {meta_mcc_threshold:.4f}  "
              f"(MCC={best_mcc_row['oof_mcc']:.3f}  n_pred={int(best_mcc_row['n_pred_toxic'])})")

    # ── Save bundle ───────────────────────────────────────────────────────────
    thresholds_dict = {row["target_p"]: row["t_p"] for row in sweep_results}
    pkl_name = f"toxfilter_{short}_pca{best_n_pca}_oof.pkl"
    pkl_path = os.path.join(MODELS_DIR, pkl_name)
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "pipeline":        pipeline_final,
            "thresholds":      thresholds_dict,
            # PLACEHOLDER — update threshold to a chosen precision target after OOF investigation.
            # Do not deploy this scalar; pick the relevant key from 'thresholds' dict instead.
            "threshold":       float("nan"),
            "model_name":      best_name,
            "best_params":     best_params,
            "selected_stage":   final_row["stage_tag"],
            "trained_on":      head_name,
            "n_pca":           best_n_pca,
            "scaling_mode":     SCALING_MODE,
            "score_method":     score_method,
            "svm_probability":  platt_applied or SVM_PROBABILITY,
            "platt_applied":   platt_applied,
            "meta_mcc_threshold": meta_mcc_threshold,
            "seed":            SEED,
            "precision_targets": PREC_TARGETS,
            "recall_precision_targets": RECALL_PRECISION_TARGETS,
            "refit_metric":    REFIT_METRIC,
            "selection_metric": REFIT_METRIC,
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
print(f"Selection: {selection_description()}")
