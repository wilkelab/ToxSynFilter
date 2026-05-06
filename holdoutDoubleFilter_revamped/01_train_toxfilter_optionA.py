"""
holdoutDoubleFilter_revamped/01_train_toxfilter_optionA.py

Option 1 (main manuscript): Sentinel cluster holdout + 70/15/15 + group-aware GridSearchCV.

Trains both ToxFilter heads:
  - metagenomic-trained: Train_metagenomic.csv → toxfilter_metagenomic_pca<N>.pkl
  - bindcraft-trained:   Train_bindcraft.csv   → toxfilter_bindcraft_pca<N>.pkl

CV uses StratifiedGroupKFold with groups=cluster_rep to prevent homology leakage.
PCA n_components swept over {20, 40, 60} inside the Pipeline.
CV scoring: average_precision for the toxic class.

Threshold selection: predict on validation split → choose lowest threshold s.t.
  precision_toxic >= PREC_TARGET  AND  n_predicted_toxic >= MIN_SUPPORT
Fallback: threshold maximizing F0.5 on validation.

Evaluation: test set at {0.5, locked threshold}. Sentinel reported separately.

Usage:
    python 01_train_toxfilter_optionA.py
    python 01_train_toxfilter_optionA.py --splits-dir /path/to/splits --seed 4152026
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR  = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_0501"
OUTPUT_DIR  = "outputs_revamped_optionA"
MODELS_DIR  = "/stor/home/dhc837/ToxicityFilter_revamped/models/holdoutDoubleFilter_revamped"
SEED        = 4152026
N_CV_FOLDS  = 5
N_EMBED_DIMS = 960
PCA_COMPONENTS = [20, 40, 60]
PREC_TARGET = 0.80
MIN_SUPPORT = 20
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

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, fbeta_score, make_scorer,
    matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

_parser = argparse.ArgumentParser()
_parser.add_argument("--splits-dir",  default=SPLITS_DIR)
_parser.add_argument("--output-dir",  default=OUTPUT_DIR)
_parser.add_argument("--models-dir",  default=MODELS_DIR)
_parser.add_argument("--seed",        type=int, default=SEED)
_parser.add_argument("--prec-target", type=float, default=PREC_TARGET)
_parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
_args, _ = _parser.parse_known_args()
SPLITS_DIR  = _args.splits_dir
OUTPUT_DIR  = _args.output_dir
MODELS_DIR  = _args.models_dir
SEED        = _args.seed
PREC_TARGET = _args.prec_target
MIN_SUPPORT = _args.min_support

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def load_split(path):
    df = pl.read_csv(path)
    X  = df.select(feature_cols).to_numpy()
    y  = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return df, X, y, groups


def make_pipelines(scale_pos_weight):
    """Return {name: (pipeline, param_grid)} for each model family."""
    return {
        "Logistic Regression": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS, "clf__C": [0.01, 0.1, 1, 10, 100],
             "clf__solver": ["lbfgs", "liblinear"]},
        ),
        "SVM": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", SVC(kernel="rbf", random_state=SEED, probability=True,
                            class_weight="balanced", cache_size=2000)),
            ]),
            {"pca__n_components": PCA_COMPONENTS, "clf__C": [0.1, 1, 10, 100],
             "clf__gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS, "clf__n_estimators": [50, 100, 200],
             "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5]},
        ),
        "Extra Trees": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", ExtraTreesClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
            ]),
            {"pca__n_components": PCA_COMPONENTS, "clf__n_estimators": [50, 100, 200],
             "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5]},
        ),
        "MLP": (
            Pipeline([
                ("pca", PCA(random_state=SEED)),
                ("clf", MLPClassifier(max_iter=500, random_state=SEED, early_stopping=True,
                                      validation_fraction=0.1)),
            ]),
            {"pca__n_components": PCA_COMPONENTS,
             "clf__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
             "clf__alpha": [1e-4, 1e-3, 1e-2], "clf__learning_rate_init": [1e-3, 5e-3]},
        ),
    }


def run_gridsearch(X_train, y_train, groups_train, scale_pos_weight, tag):
    cv_strategy = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    # CV scoring: average_precision for the toxic class (pos_label=1)
    scoring = make_scorer(average_precision_score, response_method="predict_proba", pos_label=1)

    print(f"\n{'='*60}")
    print(f"GRIDSEARCHCV [{tag}] — {N_CV_FOLDS}-fold StratifiedGroupKFold")
    print(f"CV scoring: average_precision (toxic class)")
    print(f"{'='*60}")

    cv_results  = []
    best_models = {}

    for name, (pipeline, param_grid) in make_pipelines(scale_pos_weight).items():
        print(f"\n{'-'*60}\nGridSearchCV: {name}")
        n_combos = np.prod([len(v) for v in param_grid.values()])
        print(f"  Grid size: {n_combos} combinations × {N_CV_FOLDS} folds")

        gs = GridSearchCV(
            pipeline, param_grid, cv=cv_strategy, scoring=scoring,
            refit=True, n_jobs=1, return_train_score=False, verbose=1,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        best_models[name] = gs.best_estimator_

        # Secondary metrics via cross_validate with the best pipeline
        extra_cv = cross_validate(
            gs.best_estimator_, X_train, y_train,
            cv=cv_strategy,
            groups=groups_train,
            scoring={
                "ap":        make_scorer(average_precision_score, response_method="predict_proba", pos_label=1),
                "precision": make_scorer(precision_score, zero_division=0),
                "recall":    make_scorer(recall_score),
                "f05":       make_scorer(fbeta_score, beta=0.5, pos_label=1),
                "mcc":       make_scorer(matthews_corrcoef),
            },
            return_train_score=False, n_jobs=1,
        )
        row = {
            "Model":              name,
            "Best Params":        str(gs.best_params_),
            "CV AP (mean)":       extra_cv["test_ap"].mean(),
            "CV AP (std)":        extra_cv["test_ap"].std(),
            "CV Precision (mean)": extra_cv["test_precision"].mean(),
            "CV Precision (std)":  extra_cv["test_precision"].std(),
            "CV Recall (mean)":   extra_cv["test_recall"].mean(),
            "CV Recall (std)":    extra_cv["test_recall"].std(),
            "CV F0.5 (mean)":     extra_cv["test_f05"].mean(),
            "CV F0.5 (std)":      extra_cv["test_f05"].std(),
            "CV MCC (mean)":      extra_cv["test_mcc"].mean(),
            "CV MCC (std)":       extra_cv["test_mcc"].std(),
        }
        cv_results.append(row)
        print(f"  Best params: {gs.best_params_}")
        print(f"  CV AP:        {row['CV AP (mean)']:.3f} ± {row['CV AP (std)']:.3f}")
        print(f"  CV Precision: {row['CV Precision (mean)']:.3f} ± {row['CV Precision (std)']:.3f}")
        print(f"  CV Recall:    {row['CV Recall (mean)']:.3f} ± {row['CV Recall (std)']:.3f}")
        print(f"  CV F0.5:      {row['CV F0.5 (mean)']:.3f} ± {row['CV F0.5 (std)']:.3f}")
        print(f"  CV MCC:       {row['CV MCC (mean)']:.3f} ± {row['CV MCC (std)']:.3f}")

    cv_df = pd.DataFrame(cv_results).sort_values("CV AP (mean)", ascending=False)
    cv_df.to_csv(os.path.join(OUTPUT_DIR, f"cv_results_{tag}.csv"), index=False)
    print(f"\nSaved: cv_results_{tag}.csv")
    return best_models, cv_df


def select_threshold(proba, y, target_prec, min_support):
    """Find lowest threshold with precision >= target_prec and n_predicted >= min_support.
    Falls back to F0.5-maximizing threshold on the same data."""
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
    ap  = average_precision_score(y_true, proba, pos_label=1)
    auc = roc_auc_score(y_true, proba)
    mcc = matthews_corrcoef(y_true, y_pred)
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


def threshold_sweep_plot(proba_val, y_val, locked_thresh, tag, fname):
    thresholds = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in thresholds:
        y_pred = (proba_val >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall":    recall_score(y_val, y_pred, zero_division=0),
            "n_pred":    int(y_pred.sum()),
        })
    sweep_df = pd.DataFrame(rows)
    sweep_df_long = sweep_df.melt(id_vars="threshold", value_vars=["precision", "recall"],
                                  var_name="metric", value_name="value")
    sweep_df_long = pl.from_pandas(sweep_df_long)
    vline_df = pl.DataFrame({"threshold": [locked_thresh]})
    (
        pln.ggplot(sweep_df_long, pln.aes(x="threshold", y="value", color="metric"))
        + pln.geom_line(size=1)
        + pln.geom_vline(pln.aes(xintercept="threshold"), data=vline_df, linetype="dashed",
                         color="black", size=0.8)
        + pln.scale_color_manual(values={"precision": TOXIC, "recall": NONTOXIC})
        + pln.labs(title=f"Threshold sweep on validation [{tag}]",
                   x="Threshold", y="Score", color="Metric")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(fname, dpi=300)
    pd.DataFrame(rows).to_csv(fname.replace(".png", ".csv"), index=False)


def train_and_save(split_name, splits_dir, scale_pos_weight=None):
    cmap = META_CM_CMAP if split_name == "metagenomic" else TOX_CM_CMAP
    splits_dir = Path(splits_dir)
    print(f"\n{'#'*60}\nTRAINING TOXFILTER: {split_name.upper()}  [Option A]\n{'#'*60}")

    _, X_train, y_train, groups_train = load_split(splits_dir / f"Train_{split_name}.csv")
    _, X_val,   y_val,   _            = load_split(splits_dir / f"Validation_{split_name}.csv")
    _, X_test,  y_test,  _            = load_split(splits_dir / f"Test_{split_name}.csv")

    n_tox_train = int((y_train == 1).sum())
    n_non_train = int((y_train == 0).sum())
    n_tox_val   = int((y_val == 1).sum())
    spw = n_non_train / n_tox_train if n_tox_train > 0 else 1.0
    print(f"  Train: {len(y_train):,}  ({n_non_train:,} nontoxic / {n_tox_train:,} toxic)  spw={spw:.2f}")
    print(f"  Val:   {len(y_val):,}  ({int((y_val==0).sum()):,} nontoxic / {n_tox_val:,} toxic)")
    print(f"  Test:  {len(y_test):,}  ({int((y_test==0).sum()):,} nontoxic / {int((y_test==1).sum()):,} toxic)")

    # ── GridSearchCV inside train ──────────────────────────────────────────────
    best_models, cv_df = run_gridsearch(X_train, y_train, groups_train, spw, split_name)
    best_name     = cv_df.iloc[0]["Model"]
    best_pipeline = best_models[best_name]
    best_params   = cv_df.iloc[0]["Best Params"]
    print(f"\n  Best model: {best_name}  |  {best_params}")

    # ── Refit on full train (GridSearchCV already refit=True, so best_pipeline is ready) ──

    # ── Threshold selection on validation ─────────────────────────────────────
    print(f"\n  Selecting threshold on validation set ...")
    proba_val = best_pipeline.predict_proba(X_val)[:, 1]
    locked_threshold = select_threshold(proba_val, y_val, PREC_TARGET, MIN_SUPPORT)
    print(f"  Locked threshold: {locked_threshold:.3f}")
    print(f"  Val precision at locked threshold: "
          f"{precision_score(y_val, (proba_val >= locked_threshold).astype(int), zero_division=0):.3f}")
    print(f"  Val recall at locked threshold:    "
          f"{recall_score(y_val, (proba_val >= locked_threshold).astype(int)):.3f}")
    print(f"  Val n_predicted_toxic:             "
          f"{int((proba_val >= locked_threshold).sum())}")

    threshold_sweep_plot(
        proba_val, y_val, locked_threshold, split_name,
        os.path.join(OUTPUT_DIR, f"threshold_sweep_val_{split_name}.png"),
    )

    # ── Test evaluation (one-shot) ─────────────────────────────────────────────
    print(f"\n  Test evaluation:")
    proba_test = best_pipeline.predict_proba(X_test)[:, 1]
    eval_rows = []
    for thresh, label in [(0.5, "default_0.5"), (locked_threshold, "locked")]:
        r = compute_metrics(y_test, proba_test, thresh, f"Test_{split_name}_{label}")
        eval_rows.append({**{k: v for k, v in r.items() if k != "cm"},
                          "trained_on": split_name, "threshold_label": label})
        save_cm_plot(r["cm"], f"Test ({split_name}, {label})",
                     os.path.join(OUTPUT_DIR, f"cm_test_{split_name}_{label}.png"), cmap=cmap)

    # ── Sentinel evaluation (qualitative only) ─────────────────────────────────
    sent_path = splits_dir / "sentinel.csv"
    if sent_path.exists():
        df_sent = pl.read_csv(sent_path)
        source_col = "source_class" if "source_class" in df_sent.columns else None
        sent_split = df_sent.filter(pl.col("source_class") == split_name) if source_col else df_sent
        if len(sent_split) > 0 and all(c in sent_split.columns for c in feature_cols):
            X_sent = sent_split.select(feature_cols).to_numpy()
            proba_sent = best_pipeline.predict_proba(X_sent)[:, 1]
            ids_sent   = sent_split["ID"].to_list() if "ID" in sent_split.columns else list(range(len(sent_split)))
            print(f"\n  Sentinel ({split_name}-source) scores:")
            sent_rows = []
            for sid, score in zip(ids_sent, proba_sent):
                pred_05     = int(score >= 0.5)
                pred_locked = int(score >= locked_threshold)
                print(f"    {sid}  score={score:.3f}  pred@0.5={pred_05}  pred@locked={pred_locked}")
                sent_rows.append({"ID": sid, "score": float(score),
                                  "pred_0.5": pred_05, f"pred_{locked_threshold:.3f}": pred_locked})
            pl.DataFrame(sent_rows).write_csv(
                os.path.join(OUTPUT_DIR, f"sentinel_scores_{split_name}.csv")
            )
        else:
            # Evaluate all sentinels regardless of source
            if all(c in df_sent.columns for c in feature_cols):
                X_sent = df_sent.select(feature_cols).to_numpy()
                proba_sent = best_pipeline.predict_proba(X_sent)[:, 1]
                ids_sent = df_sent["ID"].to_list() if "ID" in df_sent.columns else list(range(len(df_sent)))
                print(f"\n  Sentinel scores (all sources, {split_name} model):")
                sent_rows = []
                for sid, score in zip(ids_sent, proba_sent):
                    pred_05     = int(score >= 0.5)
                    pred_locked = int(score >= locked_threshold)
                    print(f"    {sid}  score={score:.3f}  pred@0.5={pred_05}  pred@locked={pred_locked}")
                    sent_rows.append({"ID": sid, "score": float(score),
                                      "pred_0.5": pred_05, f"pred_{locked_threshold:.3f}": pred_locked})
                pl.DataFrame(sent_rows).write_csv(
                    os.path.join(OUTPUT_DIR, f"sentinel_scores_{split_name}.csv")
                )

    # ── Save model bundle ──────────────────────────────────────────────────────
    # Extract best PCA n_components from the fitted pipeline
    best_n_pca = best_pipeline.named_steps["pca"].n_components_
    pkl_name   = f"toxfilter_{split_name}_pca{best_n_pca}_optionA.pkl"
    pkl_path   = os.path.join(MODELS_DIR, pkl_name)
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "pipeline":   best_pipeline,
            "threshold":  locked_threshold,
            "model_name": best_name,
            "best_params": best_params,
            "trained_on": split_name,
            "n_pca":      best_n_pca,
            "seed":       SEED,
            "prec_target": PREC_TARGET,
            "option":     "A",
        }, f)
    print(f"\n  Saved model bundle: {pkl_path}")
    print(f"  n_pca={best_n_pca}  threshold={locked_threshold:.3f}")

    return eval_rows


# ── Main ──────────────────────────────────────────────────────────────────────
splits_dir = Path(SPLITS_DIR)

all_eval_rows = []
all_eval_rows += train_and_save("metagenomic", splits_dir)
all_eval_rows += train_and_save("bindcraft",   splits_dir)

pd.DataFrame([{k: v for k, v in r.items() if k != "cm"} for r in all_eval_rows]).to_csv(
    os.path.join(OUTPUT_DIR, "test_eval_summary.csv"), index=False,
)
print(f"\nSaved test_eval_summary.csv")
print(f"\n{'='*60}\nOPTION A COMPLETE\n{'='*60}")
print(f"Output: {OUTPUT_DIR}")
print(f"Models: {MODELS_DIR}")
