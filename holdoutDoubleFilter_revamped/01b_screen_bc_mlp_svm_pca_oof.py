"""
Focused BindCraft ToxFilter representation screen.

This is a spinoff of 01_train_toxfilter_oof.py for the specific question:
do MLP/SVM improve when PCA is increased beyond 100, or when all 960
embedding dimensions are used directly?

Default mode locks the previous best BindCraft hyperparameters and only
varies the representation:
  - PCA n_components in [125, 200, 300, 500]
  - raw embeddings ("passthrough", no PCA)

Use --full-grid for a heavier follow-up that also retunes nearby model
hyperparameters for each representation.

Outputs:
  <output-dir>/OOF_CV_BC_REPR_SCREEN/
    cv_results_bc_mlp_svm_repr_summary.csv
    gridsearch_full_bc_<model>.csv
    thresholds_summary_bc_<model>.csv
    oof_scores_bc_<model>.csv
    test_scores_bc_<model>.csv
    toxfilter_bc_<model>_<repr>_oof.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0507"
OUTPUT_DIR = "outputs_revamped_OOF"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped_OOF_repr_screen"
SEED = 4152026
N_CV_FOLDS = 5
N_EMBED_DIMS = 960
N_JOBS = 4
PCA_COMPONENTS = [125, 200, 300, 500]
PREC_TARGETS_DEFAULT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_SUPPORT = 20
# =======================================================


parser = argparse.ArgumentParser()
parser.add_argument("--splits-dir", default=SPLITS_DIR)
parser.add_argument("--output-dir", default=OUTPUT_DIR)
parser.add_argument("--models-dir", default=MODELS_DIR)
parser.add_argument("--seed", type=int, default=SEED)
parser.add_argument("--n-jobs", type=int, default=N_JOBS)
parser.add_argument("--precision-targets", nargs="+", type=float, default=PREC_TARGETS_DEFAULT)
parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
parser.add_argument("--full-grid", action="store_true",
                    help="Retune nearby MLP/SVM hyperparameters for each PCA/raw representation.")
args = parser.parse_args()

SPLITS_DIR = args.splits_dir
OUTPUT_DIR = args.output_dir
MODELS_DIR = args.models_dir
SEED = args.seed
N_JOBS = args.n_jobs
PREC_TARGETS = sorted(args.precision_targets)
MIN_SUPPORT = args.min_support

SCREEN_DIR = os.path.join(OUTPUT_DIR, "OOF_CV_BC_REPR_SCREEN")
os.makedirs(SCREEN_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

np.random.seed(SEED)
random.seed(SEED)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def load_split(path: Path):
    df = pl.read_csv(path)
    X = df.select(feature_cols).to_numpy()
    y = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    ids = df["ID"].to_list() if "ID" in df.columns else list(range(len(df)))
    return df, X, y, groups, ids


def repr_name(params: dict) -> str:
    if params.get("reduce") == "passthrough":
        return "raw960"
    return f"pca{params.get('reduce__n_components')}"


def make_param_grid(model_name: str, full_grid: bool):
    pca_grid = {
        "reduce": [PCA(random_state=SEED)],
        "reduce__n_components": PCA_COMPONENTS,
    }
    raw_grid = {
        "reduce": ["passthrough"],
    }

    if model_name == "MLP":
        locked = {
            "clf__hidden_layer_sizes": [(256,)],
            "clf__alpha": [0.01],
            "clf__learning_rate_init": [0.003],
        }
        expanded = {
            "clf__hidden_layer_sizes": [(128,), (256,), (128, 64)],
            "clf__alpha": [0.001, 0.01],
            "clf__learning_rate_init": [0.001, 0.003],
        }
    elif model_name == "SVM":
        locked = {
            "clf__C": [100],
            "clf__gamma": [0.05],
        }
        expanded = {
            "clf__C": [30, 100, 300],
            "clf__gamma": ["scale", 0.01, 0.03, 0.05],
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model_grid = expanded if full_grid else locked
    return [{**pca_grid, **model_grid}, {**raw_grid, **model_grid}]


def make_pipelines(full_grid: bool):
    return {
        "MLP": (
            Pipeline([
                ("reduce", PCA(random_state=SEED)),
                ("clf", MLPClassifier(
                    max_iter=500,
                    random_state=SEED,
                    early_stopping=True,
                    validation_fraction=0.1,
                )),
            ]),
            make_param_grid("MLP", full_grid),
        ),
        "SVM": (
            Pipeline([
                ("reduce", PCA(random_state=SEED)),
                ("clf", SVC(
                    kernel="rbf",
                    random_state=SEED,
                    probability=True,
                    class_weight="balanced",
                    cache_size=2000,
                )),
            ]),
            make_param_grid("SVM", full_grid),
        ),
    }


def summarize_gridsearch(gs: GridSearchCV, model_name: str) -> pd.DataFrame:
    df = pd.DataFrame(gs.cv_results_)
    df["Model"] = model_name
    df["representation"] = df["params"].map(repr_name)
    keep_cols = [
        "Model", "representation", "rank_test_score", "mean_test_score",
        "std_test_score", "params",
    ]
    param_cols = [c for c in df.columns if c.startswith("param_")]
    return df[keep_cols + param_cols].sort_values(["rank_test_score", "representation"])


def threshold_sweep(y_true, proba, targets, min_support):
    rows = []
    thresholds_grid = np.linspace(0.01, 0.99, 99)
    for target_p in targets:
        t_p = float("nan")
        for t in thresholds_grid:
            y_pred = (proba >= t).astype(int)
            if int(y_pred.sum()) < min_support:
                continue
            if precision_score(y_true, y_pred, zero_division=0) >= target_p:
                t_p = float(t)
                break

        if np.isnan(t_p):
            rows.append({
                "target_p": target_p, "threshold": float("nan"),
                "precision": float("nan"), "recall": float("nan"),
                "n_predicted_toxic": 0, "unreachable": True,
            })
            continue

        y_pred = (proba >= t_p).astype(int)
        rows.append({
            "target_p": target_p,
            "threshold": t_p,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "n_predicted_toxic": int(y_pred.sum()),
            "unreachable": False,
        })
    return pd.DataFrame(rows)


def evaluate_best_estimator(name, best_estimator, best_params, X_train, y_train, groups_train, X_test, y_test):
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)

    extra_cv = cross_validate(
        clone(best_estimator),
        X_train,
        y_train,
        cv=cv_strategy,
        groups=groups_train,
        scoring={
            "ap": make_scorer(average_precision_score, response_method="predict_proba", pos_label=1),
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score),
            "f05": make_scorer(fbeta_score, beta=0.5, pos_label=1),
            "mcc": make_scorer(matthews_corrcoef),
        },
        return_train_score=False,
        n_jobs=N_JOBS,
    )

    print(f"\n  Running OOF scores for {name} best estimator ...")
    oof_proba = cross_val_predict(
        clone(best_estimator),
        X_train,
        y_train,
        cv=cv_strategy,
        groups=groups_train,
        method="predict_proba",
        n_jobs=N_JOBS,
    )[:, 1]

    final_estimator = clone(best_estimator)
    final_estimator.fit(X_train, y_train)
    test_proba = final_estimator.predict_proba(X_test)[:, 1]

    _, _, pr_thresholds = precision_recall_curve(y_train, oof_proba, pos_label=1)
    best_repr = repr_name(best_params)
    summary = {
        "Model": name,
        "Best Representation": best_repr,
        "Best Params": str(best_params),
        "CV AP (mean)": extra_cv["test_ap"].mean(),
        "CV AP (std)": extra_cv["test_ap"].std(),
        "CV Precision (mean)": extra_cv["test_precision"].mean(),
        "CV Precision (std)": extra_cv["test_precision"].std(),
        "CV Recall (mean)": extra_cv["test_recall"].mean(),
        "CV Recall (std)": extra_cv["test_recall"].std(),
        "CV F0.5 (mean)": extra_cv["test_f05"].mean(),
        "CV F0.5 (std)": extra_cv["test_f05"].std(),
        "CV MCC (mean)": extra_cv["test_mcc"].mean(),
        "CV MCC (std)": extra_cv["test_mcc"].std(),
        "OOF AP": average_precision_score(y_train, oof_proba, pos_label=1),
        "OOF ROC AUC": roc_auc_score(y_train, oof_proba),
        "Test AP": average_precision_score(y_test, test_proba, pos_label=1),
        "Test ROC AUC": roc_auc_score(y_test, test_proba),
        "n_pr_thresholds": len(pr_thresholds),
    }

    threshold_df = threshold_sweep(y_train, oof_proba, PREC_TARGETS, MIN_SUPPORT)
    thresholds = {row["target_p"]: row["threshold"] for _, row in threshold_df.iterrows()}

    return summary, threshold_df, oof_proba, test_proba, final_estimator, thresholds


def main():
    splits_dir = Path(SPLITS_DIR)
    _, X_train, y_train, groups_train, train_ids = load_split(splits_dir / "Train_bindcraft.csv")
    _, X_test, y_test, _, test_ids = load_split(splits_dir / "Test_bindcraft.csv")

    print(f"BindCraft train: {len(y_train):,} ({int((y_train == 0).sum()):,} nontoxic / {int((y_train == 1).sum()):,} toxic)")
    print(f"BindCraft test:  {len(y_test):,} ({int((y_test == 0).sum()):,} nontoxic / {int((y_test == 1).sum()):,} toxic)")
    print(f"Mode: {'full hyperparameter grid' if args.full_grid else 'locked previous best hyperparameters'}")
    print(f"Representations: PCA {PCA_COMPONENTS} + raw960")

    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scoring = make_scorer(average_precision_score, response_method="predict_proba", pos_label=1)
    summary_rows = []

    for name, (pipeline, param_grid) in make_pipelines(args.full_grid).items():
        n_combos = sum(int(np.prod([len(v) for v in grid.values()])) for grid in param_grid)
        print(f"\n{'=' * 60}")
        print(f"{name}: {n_combos} parameter combos x {N_CV_FOLDS} folds")
        print(f"{'=' * 60}")

        gs = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv_strategy,
            scoring=scoring,
            refit=True,
            n_jobs=N_JOBS,
            return_train_score=False,
            verbose=1,
        )
        gs.fit(X_train, y_train, groups=groups_train)

        full_df = summarize_gridsearch(gs, name)
        full_path = os.path.join(SCREEN_DIR, f"gridsearch_full_bc_{name.lower()}.csv")
        full_df.to_csv(full_path, index=False)
        print(f"  Full grid saved: {full_path}")
        print(f"  Best params: {gs.best_params_}")
        print(f"  Best representation: {repr_name(gs.best_params_)}")

        summary, threshold_df, oof_proba, test_proba, final_estimator, thresholds = evaluate_best_estimator(
            name,
            gs.best_estimator_,
            gs.best_params_,
            X_train,
            y_train,
            groups_train,
            X_test,
            y_test,
        )
        summary_rows.append(summary)

        safe_name = name.lower()
        pd.DataFrame({"ID": train_ids, "label": y_train, "score": oof_proba}).to_csv(
            os.path.join(SCREEN_DIR, f"oof_scores_bc_{safe_name}.csv"), index=False
        )
        pd.DataFrame({"ID": test_ids, "label": y_test, "score": test_proba}).to_csv(
            os.path.join(SCREEN_DIR, f"test_scores_bc_{safe_name}.csv"), index=False
        )
        threshold_df.to_csv(
            os.path.join(SCREEN_DIR, f"thresholds_summary_bc_{safe_name}.csv"), index=False
        )

        model_path = os.path.join(
            MODELS_DIR,
            f"toxfilter_bc_{safe_name}_{summary['Best Representation']}_oof.pkl",
        )
        with open(model_path, "wb") as f:
            pickle.dump({
                "pipeline": final_estimator,
                "thresholds": thresholds,
                "threshold": 0.5,
                "model_name": name,
                "best_params": gs.best_params_,
                "trained_on": "bindcraft",
                "representation": summary["Best Representation"],
                "seed": SEED,
                "precision_targets": PREC_TARGETS,
                "option": "OOF_REPR_SCREEN",
                "full_grid": args.full_grid,
            }, f)
        print(f"  Saved model: {model_path}")

    summary_df = pd.DataFrame(summary_rows).sort_values("CV AP (mean)", ascending=False)
    summary_path = os.path.join(SCREEN_DIR, "cv_results_bc_mlp_svm_repr_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'=' * 60}")
    print("REPRESENTATION SCREEN COMPLETE")
    print(f"{'=' * 60}")
    print(summary_df[["Model", "Best Representation", "CV AP (mean)", "CV AP (std)", "Test AP"]].to_string(index=False))
    print(f"Outputs: {SCREEN_DIR}")
    print(f"Models:  {MODELS_DIR}")


if __name__ == "__main__":
    main()
