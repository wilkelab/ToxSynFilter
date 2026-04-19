"""
Multiclass naturalneness classification with GridSearchCV model selection.
Uses class_weight='balanced' (no downsampling) to handle class imbalance.
XGBoost uses compute_sample_weight('balanced') passed via fit_params.
"""
import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import NATURAL, GENERATED, NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH
import random

import numpy as np
import pandas as pd
import polars as pl

import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

import xgboost as xgb

# ==================== CONFIG ====================

TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class_seed1282026/train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class_seed1282026/test.csv"
OUTPUT_DIR = "naturalnessMulticlassClassificationMMseqs2/outputs_GridSearchCV_3class_seed1282026"
MODEL_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

MODEL_SUFFIX = "3class_MMseqs2_naturalnessFilter_weighted"

# Classes in order — index in this list becomes the integer label
CLASSES = ["bindcraft", "metagenomic", "uniref"]

# Display labels for plots and reports (same order as CLASSES)
DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]

# One color per class (same order as CLASSES)
CLASS_COLORS = {
    "metagenomic": NATURAL,
    "bindcraft":   GENERATED,
    "uniref":      "#9B59B6",
}

SEED         = 1282026
N_PCA        = 20
N_EMBED_DIMS = 960
N_CV_FOLDS   = 10

# Output filenames
OUT_PCA_TRAIN          = "pca_train.png"
OUT_CV_RESULTS         = "cv_results.csv"
OUT_TEST_RESULTS       = "test_results.csv"
OUT_CV_COMPARISON_PLOT = "cv_model_comparison.png"
OUT_CONFUSION_MATRICES = "confusion_matrices_all.png"
OUT_CV_VS_TEST_PLOT    = "cv_vs_test.png"

# ================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

print(f"Output directory: {OUTPUT_DIR}")
print(f"Model directory:  {MODEL_DIR}")
print(f"Classes: {CLASSES}")

label_map = {cls: i for i, cls in enumerate(CLASSES)}

def to_label(df: pl.DataFrame) -> np.ndarray:
    return df['source_class'].map_elements(lambda c: label_map[c], return_dtype=pl.Int32).to_numpy()

# ==================== LOAD PRE-SPLIT DATA ====================

print(f"\nLoading train: {TRAIN_CSV}")
embed_df_train = pl.read_csv(TRAIN_CSV)
print(f"  {len(embed_df_train)} rows")

print(f"Loading test:  {TEST_CSV}")
embed_df_test = pl.read_csv(TEST_CSV)
print(f"  {len(embed_df_test)} rows")

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

print(f"\nTrain class distribution:")
print(embed_df_train['source_class'].value_counts())
print(f"\nTest class distribution:")
print(embed_df_test['source_class'].value_counts())

y_train = to_label(embed_df_train)
y_test  = to_label(embed_df_test)

# ==================== PCA (fit on train, transform both) ====================

features_train = embed_df_train.select(feature_cols).to_numpy()
features_test  = embed_df_test.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA)
X_train    = pca.fit_transform(features_train)
X_pca_test = pca.transform(features_test)

pca_df = pl.DataFrame({
    'PC1':          X_train[:, 0],
    'PC2':          X_train[:, 1],
    'source_class': embed_df_train['source_class'],
}).sort('source_class', descending=True)

(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.labs(title='PCA: Train Set (Full, no downsampling)', color='Class')
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, OUT_PCA_TRAIN), dpi=300)
print(f"Saved: {OUT_PCA_TRAIN}")

# Sample weights for XGBoost (class_weight='balanced' equivalent)
sample_weights_train = compute_sample_weight('balanced', y_train)

# ==================== GRIDSEARCHCV ====================

print(f"\n{'='*60}")
print(f"GRIDSEARCHCV — {N_CV_FOLDS}-FOLD STRATIFIED CV (full train set, class_weight=balanced)")
print(f"{'='*60}")

cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
scoring     = make_scorer(matthews_corrcoef)

# class_weight='balanced' handles imbalance for sklearn models.
# XGBoost uses sample_weight passed via fit_params instead.
# MLP does not support class_weight — it sees the full imbalanced distribution.
classifiers_and_grids = {
    'Logistic Regression': (
        LogisticRegression(max_iter=2000, random_state=SEED, class_weight='balanced'),
        {'C': [0.01, 0.1, 1, 10, 100], 'solver': ['lbfgs', 'saga']},
        None,
    ),
    'SVM': (
        LinearSVC(random_state=SEED, class_weight='balanced', max_iter=2000),
        {'C': [0.1, 1, 10, 100]},
        None,
    ),
    'Random Forest': (
        RandomForestClassifier(random_state=SEED, n_jobs=48, class_weight='balanced'),
        {
            'n_estimators':      [50, 100, 200],
            'max_depth':         [None, 10, 20],
            'min_samples_split': [2, 5],
        },
        None,
    ),
    'Extra Trees': (
        ExtraTreesClassifier(random_state=SEED, n_jobs=48, class_weight='balanced'),
        {
            'n_estimators':      [50, 100, 200],
            'max_depth':         [None, 10, 20],
            'min_samples_split': [2, 5],
        },
        None,
    ),
    'XGBoost': (
        xgb.XGBClassifier(
            random_state=SEED, eval_metric='mlogloss', verbosity=0,
            objective='multi:softmax', num_class=len(CLASSES),
        ),
        {
            'n_estimators':  [50, 100, 200],
            'max_depth':     [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.3],
        },
        {'sample_weight': sample_weights_train},
    ),
    'MLP': (
        # MLP has no class_weight — relies on full imbalanced distribution
        MLPClassifier(max_iter=500, random_state=SEED,
                      early_stopping=True, validation_fraction=0.1),
        {
            'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64)],
            'alpha':              [1e-4, 1e-3, 1e-2],
            'learning_rate_init': [1e-3, 5e-3],
        },
        None,
    ),
}

extra_scoring = {
    'precision': make_scorer(precision_score, average='macro', zero_division=0),
    'recall':    make_scorer(recall_score,    average='macro'),
    'f1':        make_scorer(f1_score,        average='macro'),
    'accuracy':  make_scorer(accuracy_score),
    'mcc':       make_scorer(matthews_corrcoef),
}

cv_results  = []
best_models = {}

for name, (base_clf, param_grid, fit_params) in classifiers_and_grids.items():
    print(f"\n{'-'*60}")
    print(f"GridSearchCV: {name}")
    print(f"  Grid size: {np.prod([len(v) for v in param_grid.values()])} combinations × {N_CV_FOLDS} folds")

    gs = GridSearchCV(
        base_clf, param_grid,
        cv=cv_strategy, scoring=scoring,
        refit=True, n_jobs=48, return_train_score=True,
    )
    gs.fit(X_train, y_train, **(fit_params or {}))
    best_models[name] = gs.best_estimator_

    extra_cv = cross_validate(
        gs.best_estimator_, X_train, y_train,
        cv=cv_strategy, scoring=extra_scoring,
        return_train_score=False, n_jobs=48,
        params=fit_params,
    )

    row = {
        'Model':               name,
        'Best Params':         str(gs.best_params_),
        'CV F1 (mean)':        extra_cv['test_f1'].mean(),
        'CV F1 (std)':         extra_cv['test_f1'].std(),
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

    print(f"  Best params:  {gs.best_params_}")
    print(f"  CV Precision: {row['CV Precision (mean)']:.3f} ± {row['CV Precision (std)']:.3f}")
    print(f"  CV Recall:    {row['CV Recall (mean)']:.3f} ± {row['CV Recall (std)']:.3f}")
    print(f"  CV F1:        {row['CV F1 (mean)']:.3f} ± {row['CV F1 (std)']:.3f}")
    print(f"  CV Accuracy:  {row['CV Accuracy (mean)']:.3f} ± {row['CV Accuracy (std)']:.3f}")
    print(f"  CV MCC:       {row['CV MCC (mean)']:.3f} ± {row['CV MCC (std)']:.3f}")

cv_results_df     = pd.DataFrame(cv_results)
cv_results_sorted = cv_results_df.sort_values('CV F1 (mean)', ascending=False)

cv_results_df.to_csv(os.path.join(OUTPUT_DIR, OUT_CV_RESULTS), index=False)
print(f"\nSaved: {OUT_CV_RESULTS}")

print(f"\n{'='*60}")
print("CV SUMMARY (sorted by F1)")
print(f"{'='*60}")
print(cv_results_sorted[['Model', 'CV F1 (mean)', 'CV F1 (std)',
                          'CV Precision (mean)', 'CV Recall (mean)',
                          'CV MCC (mean)', 'Best Params']].to_string(index=False))

# ==================== EVALUATE ON TEST SET ====================

print(f"\n{'='*60}")
print("TUNED MODELS — TEST SET PERFORMANCE")
print(f"{'='*60}")

test_results       = []
confusion_matrices = {}

for name, clf in best_models.items():
    print(f"\nEvaluating {name}...")

    y_train_pred = clf.predict(X_train)
    y_test_pred  = clf.predict(X_pca_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc  = accuracy_score(y_test,  y_test_pred)
    test_f1   = f1_score(y_test,  y_test_pred, average='macro')
    test_prec = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
    test_rec  = recall_score(y_test, y_test_pred, average='macro')
    test_mcc  = matthews_corrcoef(y_test, y_test_pred)

    confusion_matrices[name] = confusion_matrix(y_test, y_test_pred)

    test_results.append({
        'Model':          name,
        'Train Accuracy': train_acc,
        'Test Accuracy':  test_acc,
        'Test Precision': test_prec,
        'Test Recall':    test_rec,
        'Test F1':        test_f1,
        'Test MCC':       test_mcc,
    })

    print(f"  Train Accuracy: {train_acc:.2%}")
    print(f"  Test Accuracy:  {test_acc:.2%}")
    print(f"  Test Precision: {test_prec:.3f}  (macro)")
    print(f"  Test Recall:    {test_rec:.3f}  (macro)")
    print(f"  Test F1:        {test_f1:.3f}  (macro)")
    print(f"  Test MCC:       {test_mcc:.3f}")
    print(classification_report(y_test, y_test_pred, target_names=DISPLAY_LABELS))

# ==================== RANDOM BASELINE ====================

print(f"\n{'-'*60}")
print("Random Baseline...")

class_prevalence = np.array([np.mean(y_test == i) for i in range(len(CLASSES))])
rng_baseline     = np.random.RandomState(SEED)
y_random_pred    = rng_baseline.choice(len(CLASSES), size=len(y_test), p=class_prevalence)

confusion_matrices['Random Baseline'] = confusion_matrix(y_test, y_random_pred)

test_results.append({
    'Model':          'Random Baseline',
    'Train Accuracy': np.nan,
    'Test Accuracy':  accuracy_score(y_test,  y_random_pred),
    'Test Precision': precision_score(y_test, y_random_pred, average='macro', zero_division=0),
    'Test Recall':    recall_score(y_test,    y_random_pred, average='macro'),
    'Test F1':        f1_score(y_test,        y_random_pred, average='macro'),
    'Test MCC':       matthews_corrcoef(y_test, y_random_pred),
})

test_results_df     = pd.DataFrame(test_results)
test_results_sorted = test_results_df.sort_values('Test F1', ascending=False)

test_results_df.to_csv(os.path.join(OUTPUT_DIR, OUT_TEST_RESULTS), index=False)
print(f"Saved: {OUT_TEST_RESULTS}")

print(f"\n{'='*60}")
print("TEST SET SUMMARY (sorted by F1, macro avg)")
print(f"{'='*60}")
print(test_results_sorted.to_string(index=False))

best_model_name = cv_results_sorted.iloc[0]['Model']
best_test_row   = test_results_df[test_results_df['Model'] == best_model_name].iloc[0]

print(f"\n{'='*60}")
print(f"RECOMMENDED MODEL (best CV F1): {best_model_name}")
print(f"{'='*60}")
print(f"  Test Precision: {best_test_row['Test Precision']:.3f}")
print(f"  Test Recall:    {best_test_row['Test Recall']:.3f}")
print(f"  Test F1:        {best_test_row['Test F1']:.3f}")
print(f"  Test MCC:       {best_test_row['Test MCC']:.3f}")

# ==================== SAVE BEST MODEL ====================

model_slug        = best_model_name.lower().replace(' ', '_')
model_output_path = os.path.join(MODEL_DIR, f"{model_slug}_pca{N_PCA}_{MODEL_SUFFIX}.pkl")
with open(model_output_path, 'wb') as f:
    pickle.dump({'pca': pca, 'clf': best_models[best_model_name],
                 'classes': CLASSES, 'label_map': label_map}, f)
print(f"\nSaved best model to {model_output_path}")

# ==================== PLOTS ====================

# CV comparison bar chart
cv_plot_data = []
for _, row in cv_results_df.iterrows():
    cv_plot_data.extend([
        {'Model': row['Model'], 'Metric': 'Precision', 'Mean': row['CV Precision (mean)'], 'Std': row['CV Precision (std)']},
        {'Model': row['Model'], 'Metric': 'Recall',    'Mean': row['CV Recall (mean)'],    'Std': row['CV Recall (std)']},
        {'Model': row['Model'], 'Metric': 'F1 Score',  'Mean': row['CV F1 (mean)'],        'Std': row['CV F1 (std)']},
        {'Model': row['Model'], 'Metric': 'MCC',       'Mean': row['CV MCC (mean)'],       'Std': row['CV MCC (std)']},
    ])

(
    pln.ggplot(pl.DataFrame(cv_plot_data), pln.aes(x='Model', y='Mean', fill='Metric'))
    + pln.geom_bar(stat='identity', position='dodge')
    + pln.geom_errorbar(
        pln.aes(ymin='Mean - Std', ymax='Mean + Std'),
        position=pln.position_dodge(width=0.9), width=0.2,
    )
    + pln.scale_fill_brewer(type='qual', palette='Set2')
    + pln.labs(title=f'{N_CV_FOLDS}-Fold CV: Model Comparison (macro avg, class_weight=balanced)',
               x='Model', y='Score', fill='Metric')
    + pln.theme_minimal()
    + pln.theme(figure_size=(13, 6),
                axis_text_x=pln.element_text(rotation=45, ha='right'))
    + pln.ylim(0, 1)
).save(os.path.join(OUTPUT_DIR, OUT_CV_COMPARISON_PLOT), dpi=300)
print(f"Saved: {OUT_CV_COMPARISON_PLOT}")

# Faceted confusion matrices (NxN per model)
cm_data = []
for model_name, cm in confusion_matrices.items():
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    for i, actual in enumerate(DISPLAY_LABELS):
        for j, predicted in enumerate(DISPLAY_LABELS):
            count = int(cm[i, j])
            pct   = float(cm_pct[i, j])
            cm_data.append({
                'Model':       model_name,
                'Actual':      actual,
                'Predicted':   predicted,
                'Count':       count,
                'Percentage':  pct,
                'count_label': str(count),
                'pct_label':   f'({pct:.1f}%)',
            })

(
    pln.ggplot(pl.DataFrame(cm_data), pln.aes(x='Predicted', y='Actual', fill='Percentage'))
    + pln.geom_tile(color='white', size=0.8)
    + pln.geom_text(pln.aes(label='count_label'), size=8, color='white')
    + pln.geom_text(pln.aes(label='pct_label'),   size=6, color='white', nudge_y=-0.2)
    + pln.facet_wrap('~Model', ncol=3)
    + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH, limits=(0, 100))
    + pln.scale_x_discrete(limits=DISPLAY_LABELS)
    + pln.scale_y_discrete(limits=list(reversed(DISPLAY_LABELS)))
    + pln.labs(title='Confusion Matrices: Test Set', x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(16, 12),
                axis_text_x=pln.element_text(angle=35, hjust=1),
                strip_text=pln.element_text(size=10, weight='bold'))
).save(os.path.join(OUTPUT_DIR, OUT_CONFUSION_MATRICES), dpi=300)
print(f"Saved: {OUT_CONFUSION_MATRICES}")

# CV vs Test comparison
cv_label = f'CV ({N_CV_FOLDS}-fold)'
comparison_data = []
for _, cv_row in cv_results_df.iterrows():
    model_name = cv_row['Model']
    test_row   = test_results_df[test_results_df['Model'] == model_name].iloc[0]
    comparison_data.extend([
        {'Model': model_name, 'Dataset': cv_label, 'Metric': 'Precision', 'Score': cv_row['CV Precision (mean)']},
        {'Model': model_name, 'Dataset': 'Test',   'Metric': 'Precision', 'Score': test_row['Test Precision']},
        {'Model': model_name, 'Dataset': cv_label, 'Metric': 'Recall',    'Score': cv_row['CV Recall (mean)']},
        {'Model': model_name, 'Dataset': 'Test',   'Metric': 'Recall',    'Score': test_row['Test Recall']},
        {'Model': model_name, 'Dataset': cv_label, 'Metric': 'F1',        'Score': cv_row['CV F1 (mean)']},
        {'Model': model_name, 'Dataset': 'Test',   'Metric': 'F1',        'Score': test_row['Test F1']},
        {'Model': model_name, 'Dataset': cv_label, 'Metric': 'MCC',       'Score': cv_row['CV MCC (mean)']},
        {'Model': model_name, 'Dataset': 'Test',   'Metric': 'MCC',       'Score': test_row['Test MCC']},
    ])

(
    pln.ggplot(pl.DataFrame(comparison_data), pln.aes(x='Model', y='Score', fill='Dataset'))
    + pln.geom_bar(stat='identity', position='dodge')
    + pln.facet_wrap('~Metric', ncol=4)
    + pln.scale_fill_manual(values={cv_label: NATURALNESS_CM_LOW, 'Test': NATURALNESS_CM_HIGH})
    + pln.labs(title='CV vs Test Performance (macro avg)',
               x='Model', y='Score', fill='Dataset')
    + pln.theme_minimal()
    + pln.theme(figure_size=(16, 5),
                axis_text_x=pln.element_text(rotation=45, ha='right'),
                strip_text=pln.element_text(size=10, weight='bold'))
    + pln.ylim(0, 1)
).save(os.path.join(OUTPUT_DIR, OUT_CV_VS_TEST_PLOT), dpi=300)
print(f"Saved: {OUT_CV_VS_TEST_PLOT}")

print(f"\n{'='*60}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*60}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Model saved:      {model_output_path}")
print(f"\nRecommended model (best CV F1): {best_model_name}")
print(f"  Test Precision: {best_test_row['Test Precision']:.3f}")
print(f"  Test Recall:    {best_test_row['Test Recall']:.3f}")
print(f"  Test F1:        {best_test_row['Test F1']:.3f}")
print(f"  Test MCC:       {best_test_row['Test MCC']:.3f}")
