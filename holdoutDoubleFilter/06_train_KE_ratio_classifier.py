"""
holdoutDoubleFilter/06_train_KE_ratio_classifier.py

Barebones classifier using ratio_KE (fraction of K+E residues) as the sole
predictor. Trains two models (metagenomic and bindcraft splits), reports the
learned decision threshold in ratio_KE units, cross-evaluates on both test
sets, and compares against embedding and full-properties models.

Usage:
    python 06_train_KE_ratio_classifier.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR    = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR    = "KE_classifier_toxfilter_GSAF"
MODELS_DIR    = "/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca100"
EMBED_OUTPUT  = "outputs_toxfilter"
PROPS_OUTPUT  = "KE_classifier_toxfilter"
SEED          = 4152026
N_CV_FOLDS    = 10
# =======================================================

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, fbeta_score,
    make_scorer, matthews_corrcoef, precision_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)


def ratio_ke(seq):
    s = seq.upper()
    return (s.count("K") + s.count("E")) / len(s) if s else 0.0


def load_split(path):
    df = pd.read_csv(path)
    X = np.array([ratio_ke(s) for s in df["sequence"]]).reshape(-1, 1)
    y = df["label"].to_numpy()
    return X, y


def train_and_evaluate(split_name, train_path, test_nat_path, test_bc_path):
    cmap = META_CM_CMAP if split_name == "metagenomic" else TOX_CM_CMAP
    print(f"\n{'#'*60}\nKE-RATIO CLASSIFIER: {split_name.upper()}\n{'#'*60}")

    X_train, y_train       = load_split(train_path)
    X_test_nat, y_test_nat = load_split(test_nat_path)
    X_test_bc,  y_test_bc  = load_split(test_bc_path)

    n_toxic    = (y_train == 1).sum()
    n_nontoxic = (y_train == 0).sum()
    print(f"  Train: {len(y_train):,} seqs  ({n_nontoxic:,} nontoxic / {n_toxic:,} toxic)")

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scorer = make_scorer(fbeta_score, beta=0.5, pos_label=1)

    gs = GridSearchCV(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        param_grid={"C": [0.001, 0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring=scorer,
        refit=True,
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    clf = gs.best_estimator_

    # Decision threshold in ratio_KE units: predict toxic when ratio_KE > threshold
    threshold = -clf.intercept_[0] / clf.coef_[0][0]
    print(f"\n  Best C: {gs.best_params_['C']}")
    print(f"  Decision threshold: ratio_KE > {threshold:.4f}  (predict toxic above this)")

    # Distribution plot
    df_plot = pl.DataFrame({
        "ratio_KE": X_train[:, 0].tolist(),
        "label":    y_train.tolist(),
    }).with_columns(
        pl.when(pl.col("label") == 1).then(pl.lit("toxic"))
        .otherwise(pl.lit("nontoxic")).alias("Toxicity")
    ).sort("Toxicity")

    (
        pln.ggplot(df_plot, pln.aes(x="ratio_KE", fill="Toxicity"))
        + pln.geom_density(alpha=0.5)
        + pln.geom_vline(xintercept=threshold, linetype="dashed", color="black", size=0.8)
        + pln.scale_fill_manual(values={"toxic": TOXIC, "nontoxic": NONTOXIC})
        + pln.labs(title=f"ratio_KE distribution: {split_name} (threshold={threshold:.3f})",
                   x="ratio_KE", y="density")
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 3.5))
    ).save(os.path.join(OUTPUT_DIR, f"ke_ratio_dist_{split_name}.png"), dpi=300)

    # CV metrics
    extra_cv = cross_validate(
        clf, X_train, y_train,
        cv=cv,
        scoring={
            "precision": make_scorer(precision_score, zero_division=0),
            "recall":    make_scorer(recall_score),
            "f1":        make_scorer(f1_score),
            "f05":       make_scorer(fbeta_score, beta=0.5, pos_label=1),
            "accuracy":  make_scorer(accuracy_score),
            "mcc":       make_scorer(matthews_corrcoef),
        },
        n_jobs=1,
    )
    print(f"\n  CV Precision: {extra_cv['test_precision'].mean():.3f} ± {extra_cv['test_precision'].std():.3f}")
    print(f"  CV Recall:    {extra_cv['test_recall'].mean():.3f} ± {extra_cv['test_recall'].std():.3f}")
    print(f"  CV F1:        {extra_cv['test_f1'].mean():.3f} ± {extra_cv['test_f1'].std():.3f}")
    print(f"  CV F0.5:      {extra_cv['test_f05'].mean():.3f} ± {extra_cv['test_f05'].std():.3f}")
    print(f"  CV MCC:       {extra_cv['test_mcc'].mean():.3f} ± {extra_cv['test_mcc'].std():.3f}")

    pd.DataFrame([{
        "Model":               "KE-ratio only",
        "Trained on":          split_name,
        "Best C":              gs.best_params_["C"],
        "Threshold (ratio_KE)": threshold,
        "CV F0.5 (mean)":      extra_cv["test_f05"].mean(),
        "CV F0.5 (std)":       extra_cv["test_f05"].std(),
        "CV Precision (mean)": extra_cv["test_precision"].mean(),
        "CV Precision (std)":  extra_cv["test_precision"].std(),
        "CV Recall (mean)":    extra_cv["test_recall"].mean(),
        "CV Recall (std)":     extra_cv["test_recall"].std(),
        "CV F1 (mean)":        extra_cv["test_f1"].mean(),
        "CV F1 (std)":         extra_cv["test_f1"].std(),
        "CV MCC (mean)":       extra_cv["test_mcc"].mean(),
        "CV MCC (std)":        extra_cv["test_mcc"].std(),
    }]).to_csv(os.path.join(OUTPUT_DIR, f"ke_cv_results_{split_name}.csv"), index=False)

    # Evaluate on both test sets
    print(f"\n  Evaluating on test sets:")
    eval_rows = []
    for tag, X_test, y_true in [
        (f"Test_metagenomic (trained_on={split_name})", X_test_nat, y_test_nat),
        (f"Test_bindcraft (trained_on={split_name})",   X_test_bc,  y_test_bc),
    ]:
        y_pred = clf.predict(X_test)
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        mcc  = matthews_corrcoef(y_true, y_pred)
        print(f"  [{tag}]  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
        eval_rows.append({"tag": tag, "accuracy": acc, "precision": prec,
                          "recall": rec, "f1": f1, "mcc": mcc, "trained_on": split_name})

        cm = confusion_matrix(y_true, y_pred)
        row0, row1 = cm[0].sum(), cm[1].sum()
        cm_data = [
            {"Actual": "nontoxic", "Predicted": "nontoxic", "Count": int(cm[0,0]),
             "Percentage": 100*cm[0,0]/row0, "Pct": f"({100*cm[0,0]/row0:.1f}%)"},
            {"Actual": "nontoxic", "Predicted": "toxic",    "Count": int(cm[0,1]),
             "Percentage": 100*cm[0,1]/row0, "Pct": f"({100*cm[0,1]/row0:.1f}%)"},
            {"Actual": "toxic",    "Predicted": "nontoxic", "Count": int(cm[1,0]),
             "Percentage": 100*cm[1,0]/row1, "Pct": f"({100*cm[1,0]/row1:.1f}%)"},
            {"Actual": "toxic",    "Predicted": "toxic",    "Count": int(cm[1,1]),
             "Percentage": 100*cm[1,1]/row1, "Pct": f"({100*cm[1,1]/row1:.1f}%)"},
        ]
        for r in cm_data:
            r["text_color"] = "white" if r["Percentage"] > 50 else "black"
        cm_df = pl.DataFrame(cm_data).with_columns(
            pl.col("Count").cast(pl.Utf8).alias("count_label")
        )
        test_label = tag.split()[0].split("_")[1]
        (
            pln.ggplot(cm_df, pln.aes(x="Predicted", y="Actual", fill="Percentage"))
            + pln.geom_tile(color="white", size=1)
            + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=14)
            + pln.geom_text(pln.aes(label="Pct", color="text_color"), size=9, nudge_y=-0.2)
            + pln.scale_color_identity()
            + pln.scale_fill_cmap(cmap, limits=(0, 100))
            + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
            + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
            + pln.labs(title=tag, x="Predicted", y="Actual", fill="%")
            + pln.theme_minimal()
            + pln.theme(figure_size=(5, 3.5))
        ).save(os.path.join(OUTPUT_DIR, f"ke_cm_{split_name}_on_{test_label}.png"), dpi=300)

    # Save model
    pkl_path = os.path.join(MODELS_DIR, f"KEratio_classifier_{split_name}.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"clf": clf, "threshold_ratio_KE": threshold, "trained_on": split_name}, f)
    print(f"\n  Saved model: {pkl_path}")

    return eval_rows


# ── Main ──────────────────────────────────────────────────────────────────────

splits_dir = Path(SPLITS_DIR)
all_eval_rows = []

for split_name, train_f, test_nat_f, test_bc_f in [
    ("metagenomic", "Train_metagenomic.csv", "Test_metagenomic.csv", "Test_bindcraft.csv"),
    ("bindcraft",   "Train_bindcraft.csv",   "Test_metagenomic.csv", "Test_bindcraft.csv"),
]:
    all_eval_rows += train_and_evaluate(
        split_name,
        splits_dir / train_f,
        splits_dir / test_nat_f,
        splits_dir / test_bc_f,
    )

ke_df = pd.DataFrame(all_eval_rows)
ke_df.to_csv(os.path.join(OUTPUT_DIR, "ke_cross_eval_summary.csv"), index=False)
print(f"\nSaved ke_cross_eval_summary.csv")

# ── Compare all three model types ─────────────────────────────────────────────
sources = {
    "Embedding (PCA+best)":  os.path.join(EMBED_OUTPUT,  "cross_eval_summary.csv"),
    "Properties (LassoCV)":  os.path.join(PROPS_OUTPUT,  "cross_eval_summary.csv"),
    "KE-ratio only":         os.path.join(OUTPUT_DIR,    "ke_cross_eval_summary.csv"),
}

frames = []
for label, path in sources.items():
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["model_type"] = label
        frames.append(df)
    else:
        print(f"  (skipping {label} — {path} not found)")

if frames:
    comparison = pd.concat(frames, ignore_index=True)
    comparison.to_csv(os.path.join(OUTPUT_DIR, "comparison_all_models.csv"), index=False)

    print(f"\n{'='*60}")
    print("COMPARISON: KE-ratio vs Properties vs Embedding models")
    print(f"{'='*60}")
    header = f"  {'Model':<25}  {'Trained':<13}  {'Test set':<13}  {'F1':>6}  {'MCC':>7}  {'Prec':>6}  {'Rec':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for _, row in comparison.sort_values(["trained_on", "model_type"]).iterrows():
        test_set = row["tag"].split()[0].replace("Test_", "")
        print(f"  {row['model_type']:<25}  {row['trained_on']:<13}  {test_set:<13}  "
              f"{row['f1']:>6.3f}  {row['mcc']:>7.3f}  {row['precision']:>6.3f}  {row['recall']:>6.3f}")

print(f"\n{'='*60}\nALL KE-RATIO OUTPUTS SAVED\n{'='*60}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Models directory: {MODELS_DIR}")
