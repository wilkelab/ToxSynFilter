"""
Leah_classifier/leah_toxfilter_pipeline.py

Single-script pipeline:
  1. Load Leah 12k embeddings, join twist-DNA filter, split by MPNN usage
  2. MMseqs2 cluster-based train/test split (30% identity, no uniref)
  3. GridSearchCV ToxFilter training for each group (mpnn / nompnn)
  4. Save models to MODELS_DIR
  5. Evaluate both models on BindCraft + metagenomic embeddings

Label convention (Leah 12k):
  leah_12k_detected = True  → nontoxic (label=0)
  leah_12k_detected = False → toxic    (label=1)

Color convention:
  mpnn group   → BC palette  (TOX_CM_LOW / TOX_CM_HIGH)
  nompnn group → NAT palette (NAT_CM_LOW / NAT_CM_HIGH)

Models saved:
  toxfilter_leah_mpnn_pca20.pkl
  toxfilter_leah_nompnn_pca20.pkl
"""

# ==================== CONFIGURATION ====================
EMBEDDINGS_CSV        = "/stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv"
RESULTS_CSV           = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"
EVAL_EMBED_CSV        = "/stor/home/dhc837/ToxicityFilter/ToxicityClassifier_v1/outputs/embeddings.csv"
MODELS_DIR            = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
OUTPUT_DIR            = "outputs_leah_toxfilter"
LEAH_ID_COL           = "global_id"
LABEL_COL             = "leah_12k_detected"    # True=nontoxic(0), False=toxic(1)
TWIST_COL             = "leah_12k_twist_dna_detected"
EVAL_ID_COL           = "ID"
EVAL_BINDCRAFT_PREFIX = "T0"
MIN_SEQ_ID            = 0.30
COVERAGE              = 0.80
TEST_SIZE             = 0.20
SEED                  = 1282026
N_PCA                 = 20
N_CV_FOLDS            = 10
N_EMBED_DIMS          = 960
# =======================================================

import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, make_scorer,
    matthews_corrcoef, precision_score, recall_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import xgboost as xgb

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

np.random.seed(SEED)
random.seed(SEED)

device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print(f"Device: {device}")

feature_cols   = [f"column_{i}" for i in range(N_EMBED_DIMS)]
MMSEQS_THREADS = os.cpu_count()


# ── MMseqs2 helpers ───────────────────────────────────────────────────────────

def write_fasta(df, id_col, seq_col, path):
    with open(path, "w") as fh:
        for row_id, seq in df.select([id_col, seq_col]).iter_rows():
            fh.write(f">{row_id}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp, min_seq_id, coverage, threads):
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id",   str(min_seq_id),
        "--cov-mode",     "0",
        "-c",             str(coverage),
        "--cluster-mode", "0",
        "--threads",      str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def cluster_and_report(df, id_col, seq_col):
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_leah_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")
    write_fasta(df, id_col, seq_col, fasta)
    print(f"  Running MMseqs2 on {len(df):,} sequences at {MIN_SEQ_ID*100:.0f}% identity ...",
          flush=True)
    try:
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"),
                         MIN_SEQ_ID, COVERAGE, MMSEQS_THREADS)
        cluster_df = pl.read_csv(tsv, separator="\t", has_header=False,
                                 new_columns=["rep_id", "member_id"])
        cluster_df = cluster_df.with_columns([
            pl.col("rep_id").cast(pl.Utf8).str.to_lowercase(),
            pl.col("member_id").cast(pl.Utf8).str.to_lowercase(),
        ])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sizes      = cluster_df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_clusters = cluster_df["rep_id"].n_unique()
    n_single   = (sizes == 1).sum()
    print(f"  {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, singletons {n_single:,})")
    return cluster_df


def attach_clusters(df, cluster_df, id_col):
    df = df.with_columns(pl.col(id_col).cast(pl.Utf8).str.to_lowercase().alias("_id_lower"))
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}), on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def cluster_based_split(df):
    rep_labels = (
        df.group_by("cluster_rep")
        .agg(pl.col("label").mode().first().alias("rep_class"))
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    from collections import Counter
    min_needed = math.ceil(1.0 / TEST_SIZE)
    too_few    = {cls: cnt for cls, cnt in Counter(label_arr.tolist()).items()
                  if cnt < min_needed}
    strat = label_arr
    if too_few:
        print(f"  WARNING: stratified split not possible for classes "
              f"(need ≥{min_needed}): "
              + ", ".join(f"'{k}': {v}" for k, v in too_few.items()))
        print("  Falling back to random (unstratified) split.")
        strat = None

    train_reps, test_reps = train_test_split(
        rep_ids, test_size=TEST_SIZE, stratify=strat, random_state=SEED,
    )
    split_map = pl.DataFrame({
        "cluster_rep": list(train_reps) + list(test_reps),
        "split":       ["train"] * len(train_reps) + ["test"] * len(test_reps),
    })
    return df.join(split_map, on="cluster_rep", how="left")


# ── Training helpers ──────────────────────────────────────────────────────────

def make_classifiers(scale_pos_weight):
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced"),
            {"C": [0.01, 0.1, 1, 10, 100], "solver": ["lbfgs", "liblinear"]},
        ),
        "SVM": (
            SVC(kernel="rbf", random_state=SEED, probability=True, class_weight="balanced"),
            {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto", 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=60, class_weight="balanced"),
            {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20],
             "min_samples_split": [2, 5]},
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=SEED, n_jobs=60, class_weight="balanced"),
            {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20],
             "min_samples_split": [2, 5]},
        ),
        "XGBoost": (
            xgb.XGBClassifier(random_state=SEED, eval_metric="logloss", verbosity=0,
                               device=device, scale_pos_weight=scale_pos_weight),
            {"n_estimators": [50, 100, 200], "max_depth": [3, 6, 9],
             "learning_rate": [0.01, 0.1, 0.3]},
        ),
        "MLP": (
            MLPClassifier(max_iter=500, random_state=SEED, early_stopping=True,
                          validation_fraction=0.1),
            {"hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
             "alpha": [1e-4, 1e-3, 1e-2], "learning_rate_init": [1e-3, 5e-3]},
        ),
    }


def run_gridsearch(X_train, y_train, scale_pos_weight, tag):
    cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scoring     = make_scorer(matthews_corrcoef)
    print(f"\n{'='*60}\nGRIDSEARCHCV [{tag}] — {N_CV_FOLDS}-fold stratified CV\n{'='*60}")

    cv_results  = []
    best_models = {}

    for name, (base_clf, param_grid) in make_classifiers(scale_pos_weight).items():
        print(f"\n{'-'*60}\nGridSearchCV: {name}")
        n_combos = np.prod([len(v) for v in param_grid.values()])
        print(f"  Grid size: {n_combos} combinations × {N_CV_FOLDS} folds")

        gs = GridSearchCV(base_clf, param_grid, cv=cv_strategy, scoring=scoring,
                          refit=True, n_jobs=60, return_train_score=True)
        gs.fit(X_train, y_train)
        best_models[name] = gs.best_estimator_

        extra_cv = cross_validate(
            gs.best_estimator_, X_train, y_train,
            cv=cv_strategy,
            scoring={
                "precision": make_scorer(precision_score, zero_division=0),
                "recall":    make_scorer(recall_score),
                "f1":        make_scorer(f1_score),
                "accuracy":  make_scorer(accuracy_score),
                "mcc":       make_scorer(matthews_corrcoef),
            },
            return_train_score=False, n_jobs=60,
        )
        row = {
            "Model":               name,
            "Best Params":         str(gs.best_params_),
            "CV F1 (mean)":        extra_cv["test_f1"].mean(),
            "CV F1 (std)":         extra_cv["test_f1"].std(),
            "CV Precision (mean)": extra_cv["test_precision"].mean(),
            "CV Precision (std)":  extra_cv["test_precision"].std(),
            "CV Recall (mean)":    extra_cv["test_recall"].mean(),
            "CV Recall (std)":     extra_cv["test_recall"].std(),
            "CV Accuracy (mean)":  extra_cv["test_accuracy"].mean(),
            "CV Accuracy (std)":   extra_cv["test_accuracy"].std(),
            "CV MCC (mean)":       extra_cv["test_mcc"].mean(),
            "CV MCC (std)":        extra_cv["test_mcc"].std(),
        }
        cv_results.append(row)
        print(f"  Best params: {gs.best_params_}")
        print(f"  CV Precision: {row['CV Precision (mean)']:.3f} ± {row['CV Precision (std)']:.3f}")
        print(f"  CV Recall:    {row['CV Recall (mean)']:.3f} ± {row['CV Recall (std)']:.3f}")
        print(f"  CV F1:        {row['CV F1 (mean)']:.3f} ± {row['CV F1 (std)']:.3f}")
        print(f"  CV MCC:       {row['CV MCC (mean)']:.3f} ± {row['CV MCC (std)']:.3f}")

    cv_df = pd.DataFrame(cv_results).sort_values("CV MCC (mean)", ascending=False)
    cv_df.to_csv(os.path.join(OUTPUT_DIR, f"cv_results_{tag}.csv"), index=False)
    print(f"\nSaved: cv_results_{tag}.csv")
    return best_models, cv_df


def evaluate_on(clf, pca, X_raw, y_true, tag):
    X_pca  = pca.transform(X_raw)
    y_pred = clf.predict(X_pca)
    acc    = accuracy_score(y_true, y_pred)
    prec   = precision_score(y_true, y_pred, zero_division=0)
    rec    = recall_score(y_true, y_pred, zero_division=0)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    mcc    = matthews_corrcoef(y_true, y_pred)
    print(f"  [{tag}]  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
    return {"tag": tag, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "mcc": mcc,
            "cm": confusion_matrix(y_true, y_pred)}


def save_cm_plot(cm, title, fname, cm_low, cm_high):
    row0 = cm[0].sum()
    row1 = cm[1].sum()
    cm_data = [
        {"Actual": "nontoxic", "Predicted": "nontoxic",
         "Count": int(cm[0, 0]), "Percentage": 100 * cm[0, 0] / row0,
         "Pct": f"({100 * cm[0, 0] / row0:.1f}%)"},
        {"Actual": "nontoxic", "Predicted": "toxic",
         "Count": int(cm[0, 1]), "Percentage": 100 * cm[0, 1] / row0,
         "Pct": f"({100 * cm[0, 1] / row0:.1f}%)"},
        {"Actual": "toxic",    "Predicted": "nontoxic",
         "Count": int(cm[1, 0]), "Percentage": 100 * cm[1, 0] / row1,
         "Pct": f"({100 * cm[1, 0] / row1:.1f}%)"},
        {"Actual": "toxic",    "Predicted": "toxic",
         "Count": int(cm[1, 1]), "Percentage": 100 * cm[1, 1] / row1,
         "Pct": f"({100 * cm[1, 1] / row1:.1f}%)"},
    ]
    cm_df = pl.DataFrame(cm_data).with_columns(
        pl.col("Count").cast(pl.Utf8).alias("count_label")
    )
    (
        pln.ggplot(cm_df, pln.aes(x="Predicted", y="Actual", fill="Percentage"))
        + pln.geom_tile(color="white", size=1)
        + pln.geom_text(pln.aes(label="count_label"), size=14, color="white")
        + pln.geom_text(pln.aes(label="Pct"), size=9, color="white", nudge_y=-0.2)
        + pln.scale_fill_gradient(low=cm_low, high=cm_high, limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(title=title, x="Predicted", y="Actual", fill="%")
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    ).save(fname, dpi=300)


# ── PHASE 1: Load Leah 12k, apply filters, split by MPNN ─────────────────────

print(f"\n{'='*60}\nPHASE 1: LOADING LEAH 12K DATA\n{'='*60}")

df = pl.read_csv(EMBEDDINGS_CSV, ignore_errors=True)
df = df.filter(pl.all_horizontal(pl.col(feature_cols).is_not_null()))

if TWIST_COL not in df.columns:
    results_df = pl.read_csv(RESULTS_CSV, ignore_errors=True).select([LEAH_ID_COL, TWIST_COL])
    df = df.join(results_df, on=LEAH_ID_COL, how="left")
    print(f"  Joined '{TWIST_COL}' from {RESULTS_CSV}")

before = len(df)
df = df.filter(pl.col(TWIST_COL).cast(pl.Utf8).str.to_lowercase() == "true")
print(f"  Twist-DNA filter: {len(df):,} / {before:,} rows kept")

df = df.with_columns(
    pl.when(pl.col(LABEL_COL).cast(pl.Utf8).str.to_lowercase() == "true")
    .then(pl.lit(0))
    .otherwise(pl.lit(1))
    .cast(pl.Int8)
    .alias("label")
)
print(f"  Labels: {int((df['label'] == 1).sum())} toxic  /  {int((df['label'] == 0).sum())} nontoxic")

mpnn_df    = df.filter(pl.col("mpnn_used") == True)
no_mpnn_df = df.filter(pl.col("mpnn_used") == False)
print(f"  mpnn_used=True:  {len(mpnn_df):,}")
print(f"  mpnn_used=False: {len(no_mpnn_df):,}")


# ── PHASE 2 & 3: Cluster + train for each group ───────────────────────────────

trained_models = {}

for group_name, group_df, cm_low, cm_high in [
    ("mpnn",   mpnn_df,    TOX_CM_LOW, TOX_CM_HIGH),
    ("nompnn", no_mpnn_df, NAT_CM_LOW, NAT_CM_HIGH),
]:
    print(f"\n{'#'*60}\nGROUP: leah_{group_name}\n{'#'*60}")

    for col in ["cluster_rep", "split"]:
        if col in group_df.columns:
            group_df = group_df.drop(col)

    print(f"\n{'='*60}\nCLUSTERING\n{'='*60}")
    cluster_df = cluster_and_report(group_df, LEAH_ID_COL, "sequence")
    group_df   = attach_clusters(group_df, cluster_df, LEAH_ID_COL)

    print(f"\n{'='*60}\nTRAIN/TEST SPLIT\n{'='*60}")
    group_df = cluster_based_split(group_df)

    train_df = group_df.filter(pl.col("split") == "train")
    test_df  = group_df.filter(pl.col("split") == "test")

    n_train_tox    = int((train_df["label"] == 1).sum())
    n_train_nontox = int((train_df["label"] == 0).sum())
    n_test_tox     = int((test_df["label"] == 1).sum())
    n_test_nontox  = int((test_df["label"] == 0).sum())
    print(f"  Train: {len(train_df):,}  ({n_train_nontox:,} nontoxic / {n_train_tox:,} toxic)")
    print(f"  Test:  {len(test_df):,}   ({n_test_nontox:,} nontoxic / {n_test_tox:,} toxic)")

    train_df.write_csv(os.path.join(OUTPUT_DIR, f"train_{group_name}.csv"))
    test_df.write_csv(os.path.join(OUTPUT_DIR,  f"test_{group_name}.csv"))

    X_train_raw = train_df.select(feature_cols).to_numpy()
    y_train     = train_df["label"].to_numpy()
    X_test_raw  = test_df.select(feature_cols).to_numpy()
    y_test      = test_df["label"].to_numpy()

    pca     = PCA(n_components=N_PCA)
    X_train = pca.fit_transform(X_train_raw)

    pca_df = pl.DataFrame({
        "PC1":   X_train[:, 0].tolist(),
        "PC2":   X_train[:, 1].tolist(),
        "label": y_train.tolist(),
    }).with_columns(
        pl.when(pl.col("label") == 1)
        .then(pl.lit("toxic"))
        .otherwise(pl.lit("nontoxic"))
        .alias("Toxicity")
    ).sort("Toxicity")
    (
        pln.ggplot(pca_df, pln.aes(x="PC1", y="PC2", color="Toxicity"))
        + pln.geom_point(size=1.5, alpha=0.7)
        + pln.labs(title=f"PCA: Train (leah_{group_name})")
        + pln.scale_color_manual(values={"toxic": TOXIC, "nontoxic": NONTOXIC})
        + pln.theme_bw()
        + pln.theme(figure_size=(5, 3.5))
    ).save(os.path.join(OUTPUT_DIR, f"pca_train_{group_name}.png"), dpi=300)

    spw = n_train_nontox / n_train_tox if n_train_tox > 0 else 1.0
    best_models, cv_df = run_gridsearch(X_train, y_train, spw, f"leah_{group_name}")
    best_name = cv_df.iloc[0]["Model"]
    best_clf  = best_models[best_name]
    print(f"\n  Best model: {best_name}")

    print(f"\n  Evaluating on held-out Leah test set:")
    result = evaluate_on(best_clf, pca, X_test_raw, y_test, f"leah_test_{group_name}")
    save_cm_plot(
        result["cm"],
        f"Leah {group_name} model → Leah test",
        os.path.join(OUTPUT_DIR, f"cm_{group_name}_leah_test.png"),
        cm_low, cm_high,
    )

    pkl_path = os.path.join(MODELS_DIR, f"toxfilter_leah_{group_name}_pca{N_PCA}.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump({"pca": pca, "clf": best_clf, "model_name": best_name,
                     "trained_on": f"leah_{group_name}"}, fh)
    print(f"  Saved model: {pkl_path}")
    trained_models[group_name] = (pca, best_clf, cm_low, cm_high)


# ── PHASE 4: Evaluate on BC / meta embeddings ─────────────────────────────────

print(f"\n{'#'*60}\nPHASE 4: EVALUATING ON BC / META EMBEDDINGS\n{'#'*60}")

eval_df = pl.read_csv(EVAL_EMBED_CSV, ignore_errors=True)
eval_df = eval_df.filter(pl.all_horizontal(pl.col(feature_cols).is_not_null()))

before  = len(eval_df)
eval_df = eval_df.filter(~pl.col(EVAL_ID_COL).str.contains(r"^F\d"))
print(f"  Removed {before - len(eval_df):,} F+digit IDs  |  {len(eval_df):,} remain")

bc_df   = eval_df.filter(pl.col(EVAL_ID_COL).str.starts_with(EVAL_BINDCRAFT_PREFIX))
meta_df = eval_df.filter(~pl.col(EVAL_ID_COL).str.starts_with(EVAL_BINDCRAFT_PREFIX))
print(f"  BindCraft: {len(bc_df):,}  |  Metagenomic: {len(meta_df):,}")

eval_summary = []
for group_name, (pca, clf, cm_low, cm_high) in trained_models.items():
    print(f"\n{'='*50}\nLeah {group_name} model\n{'='*50}")
    for subset_name, subset_df in [("bindcraft", bc_df), ("metagenomic", meta_df)]:
        X_raw  = subset_df.select(feature_cols).to_numpy()
        y_true = subset_df["label"].to_numpy()
        result = evaluate_on(clf, pca, X_raw, y_true,
                             f"leah_{group_name}_on_{subset_name}")
        save_cm_plot(
            result["cm"],
            f"Leah {group_name} → {subset_name}",
            os.path.join(OUTPUT_DIR, f"cm_{group_name}_on_{subset_name}.png"),
            cm_low, cm_high,
        )
        eval_summary.append({
            **{k: v for k, v in result.items() if k != "cm"},
            "trained_on": f"leah_{group_name}",
            "eval_set":   subset_name,
        })

pl.DataFrame(eval_summary).write_csv(os.path.join(OUTPUT_DIR, "eval_bc_meta_summary.csv"))
print(f"\n{'='*60}\nALL OUTPUTS SAVED TO {OUTPUT_DIR}\n{'='*60}")
