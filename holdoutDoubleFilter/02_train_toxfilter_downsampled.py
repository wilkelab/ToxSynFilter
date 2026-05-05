"""
holdoutDoubleFilter/02_train_toxfilter_downsampled.py

Trains two ToxFilter classifiers using random majority-class downsampling
(instead of class_weight=balanced). GridSearchCV with 10-fold CV runs on the
balanced (downsampled) training data. Test sets are untouched.

  - one on Train_metagenomic.csv   → saved as toxfilter_metagenomic_pca{N_PCA}.pkl
  - one on Train_bindcraft.csv     → saved as toxfilter_bindcraft_pca{N_PCA}.pkl

Usage:
    python 02_train_toxfilter_downsampled.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR = "outputs_toxfilter_GSAF_pca50_downsampled_precision"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca50_downsampled_precision"
SEED       = 5022026
N_PCA      = 50
N_CV_FOLDS = 10
N_EMBED_DIMS = 960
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

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, fbeta_score, make_scorer, matthews_corrcoef,
    precision_score, recall_score,
)
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import argparse

_parser = argparse.ArgumentParser(description="Train ToxFilter classifiers (downsampled)")
_parser.add_argument('--splits-dir', default=SPLITS_DIR)
_parser.add_argument('--output-dir', default=OUTPUT_DIR)
_parser.add_argument('--models-dir', default=MODELS_DIR)
_args, _ = _parser.parse_known_args()
SPLITS_DIR = _args.splits_dir
OUTPUT_DIR = _args.output_dir
MODELS_DIR = _args.models_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]


def load_split(path):
    df = pl.read_csv(path)
    X  = df.select(feature_cols).to_numpy()
    y  = df['label'].to_numpy()
    return df, X, y


def downsample_majority(X, y, seed=SEED):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    minority_n = counts.min()
    keep_idx = []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        chosen  = rng.choice(cls_idx, size=minority_n, replace=False)
        keep_idx.append(chosen)
    keep_idx = np.concatenate(keep_idx)
    rng.shuffle(keep_idx)
    return X[keep_idx], y[keep_idx]


def make_classifiers():
    return {
        'Logistic Regression': (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {'C': [0.01, 0.1, 1, 10, 100], 'solver': ['lbfgs', 'liblinear']},
        ),
        'SVM': (
            SVC(kernel='rbf', random_state=SEED, probability=True, cache_size=2000),
            {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 0.01, 0.1]},
        ),
        'Random Forest': (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20],
             'min_samples_split': [2, 5]},
        ),
        'Extra Trees': (
            ExtraTreesClassifier(random_state=SEED, n_jobs=1),
            {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20],
             'min_samples_split': [2, 5]},
        ),
        'MLP': (
            MLPClassifier(max_iter=500, random_state=SEED, early_stopping=True,
                          validation_fraction=0.1),
            {'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64)],
             'alpha': [1e-4, 1e-3, 1e-2], 'learning_rate_init': [1e-3, 5e-3]},
        ),
    }


def run_gridsearch(X_train_bal, y_train_bal, tag):
    cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    scoring     = make_scorer(fbeta_score, beta=0.5, pos_label=1)

    print(f"\n{'='*60}")
    print(f"GRIDSEARCHCV [{tag}] — {N_CV_FOLDS}-fold stratified CV (downsampled)")
    print(f"{'='*60}")

    cv_results  = []
    best_models = {}

    for name, (base_clf, param_grid) in make_classifiers().items():
        print(f"\n{'-'*60}\nGridSearchCV: {name}")
        n_combos = np.prod([len(v) for v in param_grid.values()])
        print(f"  Grid size: {n_combos} combinations × {N_CV_FOLDS} folds")

        gs = GridSearchCV(base_clf, param_grid, cv=cv_strategy, scoring=scoring,
                          refit=True, n_jobs=20, return_train_score=True, verbose=2)
        gs.fit(X_train_bal, y_train_bal)
        best_models[name] = gs.best_estimator_

        extra_cv = cross_validate(
            gs.best_estimator_, X_train_bal, y_train_bal,
            cv=cv_strategy,
            scoring={
                'precision': make_scorer(precision_score, zero_division=0),
                'recall':    make_scorer(recall_score),
                'f1':        make_scorer(f1_score),
                'f05':       make_scorer(fbeta_score, beta=0.5, pos_label=1),
                'accuracy':  make_scorer(accuracy_score),
                'mcc':       make_scorer(matthews_corrcoef),
            },
            return_train_score=False, n_jobs=20,
        )
        row = {
            'Model':               name,
            'Best Params':         str(gs.best_params_),
            'CV F1 (mean)':        extra_cv['test_f1'].mean(),
            'CV F1 (std)':         extra_cv['test_f1'].std(),
            'CV F0.5 (mean)':      extra_cv['test_f05'].mean(),
            'CV F0.5 (std)':       extra_cv['test_f05'].std(),
            'CV Precision (mean)': extra_cv['test_precision'].mean(),
            'CV Precision (std)':  extra_cv['test_precision'].std(),
            'CV Recall (mean)':    extra_cv['test_recall'].mean(),
            'CV Recall (std)':     extra_cv['test_recall'].std(),
            'CV Accuracy (mean)':  extra_cv['test_accuracy'].mean(),
            'CV Accuracy (std)':   extra_cv['test_accuracy'].std(),
            'CV MCC (mean)':       extra_cv['test_mcc'].mean(),
            'CV MCC (std)':        extra_cv['test_mcc'].std(),
        }
        cv_results.append(row)
        print(f"  Best params: {gs.best_params_}")
        print(f"  CV Precision: {row['CV Precision (mean)']:.3f} ± {row['CV Precision (std)']:.3f}")
        print(f"  CV Recall:    {row['CV Recall (mean)']:.3f} ± {row['CV Recall (std)']:.3f}")
        print(f"  CV F1:        {row['CV F1 (mean)']:.3f} ± {row['CV F1 (std)']:.3f}")
        print(f"  CV F0.5:      {row['CV F0.5 (mean)']:.3f} ± {row['CV F0.5 (std)']:.3f}")
        print(f"  CV MCC:       {row['CV MCC (mean)']:.3f} ± {row['CV MCC (std)']:.3f}")

    cv_df = pd.DataFrame(cv_results).sort_values('CV F0.5 (mean)', ascending=False)
    cv_df.to_csv(os.path.join(OUTPUT_DIR, f"cv_results_{tag}.csv"), index=False)
    print(f"\nSaved: cv_results_{tag}.csv")
    return best_models, cv_df


def find_f05_threshold(clf, X_train, y_train, cv_strategy):
    thresholds = np.linspace(0.05, 0.95, 91)
    fold_best = []
    for tr_idx, val_idx in cv_strategy.split(X_train, y_train):
        clf_fold = clone(clf)
        clf_fold.fit(X_train[tr_idx], y_train[tr_idx])
        proba = clf_fold.predict_proba(X_train[val_idx])[:, 1]
        scores = [
            fbeta_score(y_train[val_idx], (proba >= t).astype(int),
                        beta=0.5, pos_label=1, zero_division=0)
            for t in thresholds
        ]
        fold_best.append(thresholds[np.argmax(scores)])
    return float(np.mean(fold_best))


def evaluate_on(clf, pca, X_raw, y_true, tag, threshold=0.5):
    X_pca = pca.transform(X_raw)
    proba = clf.predict_proba(X_pca)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    acc   = accuracy_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(y_true, y_pred, zero_division=0)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    mcc   = matthews_corrcoef(y_true, y_pred)
    print(f"  [{tag}]  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  "
          f"f1={f1:.3f}  mcc={mcc:.3f}")
    return {'tag': tag, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'mcc': mcc,
            'cm': confusion_matrix(y_true, y_pred)}


def save_cm_plot(cm, title, fname, cmap=TOX_CM_CMAP):
    row0 = cm[0].sum()
    row1 = cm[1].sum()
    cm_data = [
        {'Actual': 'nontoxic', 'Predicted': 'nontoxic',
         'Count': int(cm[0,0]), 'Percentage': 100*cm[0,0]/row0,
         'Pct': f'({100*cm[0,0]/row0:.1f}%)'},
        {'Actual': 'nontoxic', 'Predicted': 'toxic',
         'Count': int(cm[0,1]), 'Percentage': 100*cm[0,1]/row0,
         'Pct': f'({100*cm[0,1]/row0:.1f}%)'},
        {'Actual': 'toxic',    'Predicted': 'nontoxic',
         'Count': int(cm[1,0]), 'Percentage': 100*cm[1,0]/row1,
         'Pct': f'({100*cm[1,0]/row1:.1f}%)'},
        {'Actual': 'toxic',    'Predicted': 'toxic',
         'Count': int(cm[1,1]), 'Percentage': 100*cm[1,1]/row1,
         'Pct': f'({100*cm[1,1]/row1:.1f}%)'},
    ]
    for r in cm_data:
        r['text_color'] = 'white' if r['Percentage'] > 50 else 'black'
    cm_df = pl.DataFrame(cm_data).with_columns(
        pl.col('Count').cast(pl.Utf8).alias('count_label')
    )
    (
        pln.ggplot(cm_df, pln.aes(x='Predicted', y='Actual', fill='Percentage'))
        + pln.geom_tile(color='white', size=1)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
        + pln.geom_text(pln.aes(label='Pct', color='text_color'), size=9, nudge_y=-0.2)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(cmap, limits=(0, 100))
        + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
        + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
        + pln.labs(title=title, x='Predicted', y='Actual', fill='%')
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    ).save(fname, dpi=300)


def train_and_save(split_name, train_path, test_nat_path, test_bc_path):
    cmap = META_CM_CMAP if split_name == "metagenomic" else TOX_CM_CMAP
    print(f"\n{'#'*60}\nTRAINING TOXFILTER (downsampled): {split_name.upper()}\n{'#'*60}")

    _, X_train_raw, y_train = load_split(train_path)
    _, X_test_nat_raw, y_test_nat = load_split(test_nat_path)
    _, X_test_bc_raw,  y_test_bc  = load_split(test_bc_path)

    n_toxic    = (y_train == 1).sum()
    n_nontoxic = (y_train == 0).sum()
    print(f"  Train (original): {len(y_train):,} seqs  "
          f"({n_nontoxic:,} nontoxic / {n_toxic:,} toxic)")

    X_train_ds, y_train_ds = downsample_majority(X_train_raw, y_train)
    n_ds = (y_train_ds == 1).sum()
    print(f"  Train (downsampled): {len(y_train_ds):,} seqs  "
          f"({n_ds:,} nontoxic / {n_ds:,} toxic)  [balanced 1:1]")

    pca = PCA(n_components=N_PCA)
    X_train_bal = pca.fit_transform(X_train_ds)

    # PCA plot (on downsampled balanced data)
    pca_df = pl.DataFrame({
        'PC1':   X_train_bal[:, 0], 'PC2': X_train_bal[:, 1],
        'label': y_train_ds.tolist(),
    }).with_columns(
        pl.when(pl.col('label') == 1).then(pl.lit('toxic'))
        .otherwise(pl.lit('nontoxic')).alias('Toxicity')
    ).sort('Toxicity')
    (
        pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='Toxicity'))
        + pln.geom_point(size=1.5, alpha=0.7)
        + pln.labs(title=f'PCA: Train downsampled ({split_name})')
        + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
        + pln.theme_bw()
        + pln.theme(figure_size=(5, 3.5))
    ).save(os.path.join(OUTPUT_DIR, f"pca_train_{split_name}.png"), dpi=300)

    best_models, cv_df = run_gridsearch(X_train_bal, y_train_ds, split_name)
    best_name = cv_df.iloc[0]['Model']
    best_clf  = best_models[best_name]
    print(f"\n  Best model: {best_name}")

    cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    opt_threshold = find_f05_threshold(best_clf, X_train_bal, y_train_ds, cv_strategy)
    print(f"  Optimal F0.5 threshold (CV): {opt_threshold:.3f}")

    # Evaluate on both test sets (untouched)
    print(f"\n  Evaluating on test sets:")
    rows = []
    for tag, X_raw, y_true in [
        (f"Test_metagenomic (trained_on={split_name})",   X_test_nat_raw, y_test_nat),
        (f"Test_bindcraft (trained_on={split_name})", X_test_bc_raw,  y_test_bc),
    ]:
        result = evaluate_on(best_clf, pca, X_raw, y_true, tag, threshold=opt_threshold)
        rows.append({**{k: v for k, v in result.items() if k != 'cm'},
                     'trained_on': split_name})
        save_cm_plot(result['cm'], tag,
                     os.path.join(OUTPUT_DIR,
                                  f"cm_{split_name}_on_{tag.split()[0].split('_')[1]}.png"),
                     cmap=cmap)

    # Save model
    pkl_path = os.path.join(MODELS_DIR, f"toxfilter_{split_name}_pca{N_PCA}.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump({'pca': pca, 'clf': best_clf, 'model_name': best_name,
                     'trained_on': split_name, 'threshold': opt_threshold}, f)
    print(f"\n  Saved model: {pkl_path}")
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────
splits_dir = Path(SPLITS_DIR)

all_eval_rows = []
all_eval_rows += train_and_save(
    "metagenomic",
    splits_dir / "Train_metagenomic.csv",
    splits_dir / "Test_metagenomic.csv",
    splits_dir / "Test_bindcraft.csv",
)
all_eval_rows += train_and_save(
    "bindcraft",
    splits_dir / "Train_bindcraft.csv",
    splits_dir / "Test_metagenomic.csv",
    splits_dir / "Test_bindcraft.csv",
)

pd.DataFrame([{k: v for k, v in r.items() if k != 'cm'} for r in all_eval_rows]).to_csv(
    os.path.join(OUTPUT_DIR, "cross_eval_summary.csv"), index=False
)
print(f"\nSaved cross_eval_summary.csv")
print(f"\n{'='*60}\nALL TOXFILTER OUTPUTS SAVED\n{'='*60}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Models directory: {MODELS_DIR}")
