"""
Has random downsampling to handle imbalance
Change the configs to your needs
"""

import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH
import random

import numpy as np
import pandas as pd
import polars as pl

import plotnine as pln

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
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

import xgboost as xgb

# ==================== CONFIGURATION ====================
#CHANGE BASED ON NATURAL VS SYNTHETIC
#========================================================
#used for entire dataset
# Input data
TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_test.csv"

# Output directories
OUTPUT_DIR = "outputs_CV_MMseqs2_whole"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter/models"

# Output filenames
OUT_PCA_UNBALANCED     = "pca_unbalanced.png"
OUT_PCA_BALANCED       = "pca_balanced.png"
OUT_CV_RESULTS         = "cv_results.csv"
OUT_TEST_RESULTS       = "test_results.csv"
OUT_CV_COMPARISON_PLOT = "cv_model_comparison.png"
OUT_CONFUSION_MATRICES = "confusion_matrices_all.png"
OUT_CV_VS_TEST_PLOT    = "cv_vs_test.png"

# Model pickle suffix (saved as: {model_name}_pca{N_PCA}_{MODEL_SUFFIX}.pkl)
MODEL_SUFFIX = "whole_lowCoverage_MMseqs2_ToxFilter"

# Hyperparameters / settings
SEED       = 4152026
N_PCA      = 20
N_CV_FOLDS = 10


"""
#used for natural dataset
# Input data
TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_natural_train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_natural_test.csv"

# Output directories
OUTPUT_DIR = "outputs_CV_MMseqs2_nat"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter/models"

# Output filenames
OUT_PCA_UNBALANCED     = "pca_unbalanced.png"
OUT_PCA_BALANCED       = "pca_balanced.png"
OUT_CV_RESULTS         = "cv_results.csv"
OUT_TEST_RESULTS       = "test_results.csv"
OUT_CV_COMPARISON_PLOT = "cv_model_comparison.png"
OUT_CONFUSION_MATRICES = "confusion_matrices_all.png"
OUT_CV_VS_TEST_PLOT    = "cv_vs_test.png"

# Model pickle suffix (saved as: {model_name}_pca{N_PCA}_{MODEL_SUFFIX}.pkl)
MODEL_SUFFIX = "natural_MMseqs2_ToxFilter"

# Hyperparameters / settings
SEED       = 4152026
N_PCA      = 20
N_CV_FOLDS = 10
"""
"""
#used for BindCraft dataset
# Input data
TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_bindcraft_train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_bindcraft_test.csv"

# Output directories
OUTPUT_DIR = "outputs_CV_MMseqs2_BC"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter/models"

# Output filenames
OUT_PCA_UNBALANCED     = "pca_unbalanced.png"
OUT_PCA_BALANCED       = "pca_balanced.png"
OUT_CV_RESULTS         = "cv_results.csv"
OUT_TEST_RESULTS       = "test_results.csv"
OUT_CV_COMPARISON_PLOT = "cv_model_comparison.png"
OUT_CONFUSION_MATRICES = "confusion_matrices_all.png"
OUT_CV_VS_TEST_PLOT    = "cv_vs_test.png"

# Model pickle suffix (saved as: {model_name}_pca{N_PCA}_{MODEL_SUFFIX}.pkl)
MODEL_SUFFIX = "BC_lowCoverage_MMseqs2_ToxFilter"

# Hyperparameters / settings
SEED       = 4152026
N_PCA      = 20
N_CV_FOLDS = 10
"""
# ==================== SETUP ====================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

np.random.seed(SEED)
random.seed(SEED)

device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
print(f"Device: {device}")

# ==================== LOAD MMSEQS2 TRAIN / TEST ====================

print(f"\nLoading train: {TRAIN_CSV}")
embed_df_train = pl.read_csv(TRAIN_CSV)
print(f"  {len(embed_df_train)} rows")

print(f"Loading test:  {TEST_CSV}")
embed_df_test = pl.read_csv(TEST_CSV)
print(f"  {len(embed_df_test)} rows")

feature_cols = [f'column_{i}' for i in range(960)]

features_train_raw = embed_df_train.select(feature_cols).to_numpy()
features_test_raw  = embed_df_test.select(feature_cols).to_numpy()

y_test = embed_df_test['label'].to_numpy()

print(f"\nTrain class distribution:")
print(embed_df_train['label'].value_counts())
print(f"\nTest class distribution:")
print(embed_df_test['label'].value_counts())

# ==================== PCA (fit on train only) ====================

pca = PCA(n_components=N_PCA)
X_pca_train_raw = pca.fit_transform(features_train_raw)
X_pca_test      = pca.transform(features_test_raw)

# Unbalanced train PCA plot
pca_df = pl.DataFrame({
    'PC1': X_pca_train_raw[:, 0],
    'PC2': X_pca_train_raw[:, 1],
    'label': embed_df_train['label']
}).with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
).sort('Toxicity')

pca_plot = (
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.labs(title='PCA: Train Set (Unbalanced)')
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot.save(os.path.join(OUTPUT_DIR, OUT_PCA_UNBALANCED), dpi=300)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_PCA_UNBALANCED)}")

# ==================== RANDOM DOWNSAMPLE (train only) ====================

print(f"\n{'='*60}")
print("DOWNSAMPLING NONTOXIC CLASS (train set only)")
print(f"{'='*60}")

y_train_raw = embed_df_train['label'].to_numpy()

toxic_mask    = y_train_raw == 1
nontoxic_mask = y_train_raw == 0

X_pca_toxic    = X_pca_train_raw[toxic_mask]
X_pca_nontoxic = X_pca_train_raw[nontoxic_mask]

n_toxic    = toxic_mask.sum()
n_nontoxic = nontoxic_mask.sum()

print(f"\nToxic samples:    {n_toxic}")
print(f"Nontoxic samples: {n_nontoxic}")
print(f"Imbalance ratio:  {n_nontoxic/n_toxic:.2f}:1")

print(f"\nDownsampling nontoxic randomly to {n_toxic} samples...")

rng = np.random.RandomState(SEED)
selected_indices = rng.choice(n_nontoxic, size=n_toxic, replace=False)

X_train = np.vstack([X_pca_toxic, X_pca_nontoxic[selected_indices]])
y_train = np.concatenate([np.ones(n_toxic, dtype=int),
                          np.zeros(n_toxic, dtype=int)])

print(f"\nBalanced training set: {n_toxic} toxic, {n_toxic} nontoxic")

# Balanced train PCA plot
pca_df_balanced = pl.DataFrame({
    'PC1': X_train[:, 0],
    'PC2': X_train[:, 1],
    'label': y_train.tolist()
}).with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
).sort('Toxicity')

pca_plot_balanced = (
    pln.ggplot(pca_df_balanced, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.labs(title='PCA: Balanced Train Set')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot_balanced.save(os.path.join(OUTPUT_DIR, OUT_PCA_BALANCED), dpi=300)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_PCA_BALANCED)}")

# ==================== GRIDSEARCHCV (N_CV_FOLDS-fold, train only) ====================
# Each fold uses ~(1/N_CV_FOLDS) of train as validation

print(f"\n{'='*60}")
print(f"GRIDSEARCHCV — {N_CV_FOLDS}-FOLD STRATIFIED CV (training set only)")
print(f"{'='*60}")

cv_strategy = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
scoring     = 'f1'  # primary metric for model selection

# Hyperparameter search spaces
# -------------------------------------------------------------------
# LightGBM (lgb.LGBMClassifier) would be a strong addition here if
# installed: pip install lightgbm.  Add it to classifiers + param_grids
# with params: n_estimators, max_depth, learning_rate, num_leaves.
# -------------------------------------------------------------------
classifiers_and_grids = {
    'Logistic Regression': (
        LogisticRegression(max_iter=2000, random_state=SEED),
        {
            'C':      [0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear'],
        }
    ),
    'SVM': (
        SVC(kernel='rbf', random_state=SEED, probability=True),
        {
            'C':     [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.1],
        }
    ),
    'Random Forest': (
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {
            'n_estimators':      [50, 100, 200],
            'max_depth':         [None, 10, 20],
            'min_samples_split': [2, 5],
        }
    ),
    'Extra Trees': (
        ExtraTreesClassifier(random_state=SEED, n_jobs=1),
        {
            'n_estimators':      [50, 100, 200],
            'max_depth':         [None, 10, 20],
            'min_samples_split': [2, 5],
        }
    ),
    'XGBoost': (
        xgb.XGBClassifier(random_state=SEED, eval_metric='logloss', verbosity=0, device=device),
        {
            'n_estimators':  [50, 100, 200],
            'max_depth':     [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.3],
        }
    ),
    'MLP': (
        MLPClassifier(max_iter=500, random_state=SEED, early_stopping=True,
                      validation_fraction=0.1),
        {
            'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64)],
            'alpha':              [1e-4, 1e-3, 1e-2],
            'learning_rate_init': [1e-3, 5e-3],
        }
    ),
}

cv_results  = []
best_models = {}

for name, (base_clf, param_grid) in classifiers_and_grids.items():
    print(f"\n{'-'*60}")
    print(f"GridSearchCV: {name}")
    print(f"  Grid size: {np.prod([len(v) for v in param_grid.values()])} combinations × {N_CV_FOLDS} folds")

    gs = GridSearchCV(
        base_clf, param_grid,
        cv=cv_strategy,
        scoring=scoring,
        refit=True,
        n_jobs=1,
        return_train_score=True,
    )
    gs.fit(X_train, y_train)

    best_models[name] = gs.best_estimator_  # already refit on full X_train

    # Collect all CV metrics at best hyperparams via separate scorers
    from sklearn.model_selection import cross_validate as _cross_validate
    extra_scoring = {
        'precision': make_scorer(precision_score, zero_division=0),
        'recall':    make_scorer(recall_score),
        'f1':        make_scorer(f1_score),
        'accuracy':  make_scorer(accuracy_score),
        'mcc':       make_scorer(matthews_corrcoef),
    }
    extra_cv = _cross_validate(
        gs.best_estimator_, X_train, y_train,
        cv=cv_strategy, scoring=extra_scoring,
        return_train_score=False, n_jobs=1,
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

    print(f"  Best params: {gs.best_params_}")
    print(f"  CV Precision: {row['CV Precision (mean)']:.3f} ± {row['CV Precision (std)']:.3f}")
    print(f"  CV Recall:    {row['CV Recall (mean)']:.3f} ± {row['CV Recall (std)']:.3f}")
    print(f"  CV F1:        {row['CV F1 (mean)']:.3f} ± {row['CV F1 (std)']:.3f}")
    print(f"  CV Accuracy:  {row['CV Accuracy (mean)']:.3f} ± {row['CV Accuracy (std)']:.3f}")
    print(f"  CV MCC:       {row['CV MCC (mean)']:.3f} ± {row['CV MCC (std)']:.3f}")

cv_results_df     = pd.DataFrame(cv_results)
cv_results_sorted = cv_results_df.sort_values('CV F1 (mean)', ascending=False)

cv_results_df.to_csv(os.path.join(OUTPUT_DIR, OUT_CV_RESULTS), index=False)
print(f"\nSaved: {os.path.join(OUTPUT_DIR, OUT_CV_RESULTS)}")

print(f"\n{'='*60}")
print("CV SUMMARY (sorted by F1, best hyperparams)")
print(f"{'='*60}")
print(cv_results_sorted[['Model', 'CV F1 (mean)', 'CV F1 (std)',
                          'CV Precision (mean)', 'CV Recall (mean)',
                          'CV MCC (mean)', 'Best Params']].to_string(index=False))

# ==================== EVALUATE TUNED MODELS ON MMSEQS TEST SET ====================

print(f"\n{'='*60}")
print("TUNED MODELS — MMSEQS2 TEST SET PERFORMANCE")
print(f"{'='*60}")

test_results       = []
confusion_matrices = {}

for name, clf in best_models.items():
    print(f"\nEvaluating {name}...")

    y_train_pred = clf.predict(X_train)
    y_test_pred  = clf.predict(X_pca_test)

    train_acc  = accuracy_score(y_train, y_train_pred)
    test_acc   = accuracy_score(y_test,  y_test_pred)
    test_f1    = f1_score(y_test,  y_test_pred, zero_division=0)
    test_prec  = precision_score(y_test, y_test_pred, zero_division=0)
    test_rec   = recall_score(y_test,    y_test_pred)
    test_mcc   = matthews_corrcoef(y_test, y_test_pred)

    cm = confusion_matrix(y_test, y_test_pred)
    confusion_matrices[name] = cm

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
    print(f"  Test Precision: {test_prec:.3f}")
    print(f"  Test Recall:    {test_rec:.3f}")
    print(f"  Test F1:        {test_f1:.3f}")
    print(f"  Test MCC:       {test_mcc:.3f}")
    print(classification_report(y_test, y_test_pred, target_names=['nontoxic', 'toxic']))

# ==================== RANDOM BASELINE ====================

print(f"\n{'-'*60}")
print("Random Baseline...")

toxic_prevalence = np.mean(y_test == 1)
rng_baseline     = np.random.RandomState(SEED)
y_random_pred    = rng_baseline.binomial(1, toxic_prevalence, size=len(y_test))

cm_random = confusion_matrix(y_test, y_random_pred)
confusion_matrices['Random Baseline'] = cm_random

test_results.append({
    'Model':          'Random Baseline',
    'Train Accuracy': np.nan,
    'Test Accuracy':  accuracy_score(y_test,  y_random_pred),
    'Test Precision': precision_score(y_test, y_random_pred, zero_division=0),
    'Test Recall':    recall_score(y_test,    y_random_pred),
    'Test F1':        f1_score(y_test,        y_random_pred, zero_division=0),
    'Test MCC':       matthews_corrcoef(y_test, y_random_pred),
})

test_results_df     = pd.DataFrame(test_results)
test_results_sorted = test_results_df.sort_values('Test F1', ascending=False)

test_results_df.to_csv(os.path.join(OUTPUT_DIR, OUT_TEST_RESULTS), index=False)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_TEST_RESULTS)}")

print(f"\n{'='*60}")
print("TEST SET SUMMARY (sorted by F1)")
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

model_name_slug   = best_model_name.lower().replace(' ', '_')
model_output_path = os.path.join(MODELS_DIR, f"{model_name_slug}_pca{N_PCA}_{MODEL_SUFFIX}.pkl")

with open(model_output_path, 'wb') as f:
    pickle.dump({'pca': pca, 'clf': best_models[best_model_name]}, f)
print(f"\nSaved best model to {model_output_path}")

# ==================== PLOTS ====================

# CV comparison bar chart
cv_plot_data = []
for _, row in cv_results_df.iterrows():
    cv_plot_data.extend([
        {'Model': row['Model'], 'Metric': 'Precision', 'Mean': row['CV Precision (mean)'], 'Std': row['CV Precision (std)']},
        {'Model': row['Model'], 'Metric': 'Recall',    'Mean': row['CV Recall (mean)'],    'Std': row['CV Recall (std)']},
        {'Model': row['Model'], 'Metric': 'F1 Score',  'Mean': row['CV F1 (mean)'],        'Std': row['CV F1 (std)']},
    ])

cv_plot_df = pl.DataFrame(cv_plot_data)

cv_comparison_plot = (
    pln.ggplot(cv_plot_df, pln.aes(x='Model', y='Mean', fill='Metric'))
    + pln.geom_bar(stat='identity', position='dodge')
    + pln.geom_errorbar(
        pln.aes(ymin='Mean - Std', ymax='Mean + Std'),
        position=pln.position_dodge(width=0.9),
        width=0.2
    )
    + pln.scale_fill_brewer(type='qual', palette='Set2')
    + pln.labs(title=f'{N_CV_FOLDS}-Fold CV: Model Comparison (tuned hyperparams)',
               x='Model', y='Score', fill='Metric')
    + pln.theme_minimal()
    + pln.theme(figure_size=(12, 6), axis_text_x=pln.element_text(rotation=45, ha='right'))
    + pln.ylim(0, 1)
)
cv_comparison_plot.save(os.path.join(OUTPUT_DIR, OUT_CV_COMPARISON_PLOT), dpi=300)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_CV_COMPARISON_PLOT)}")

# Confusion matrices (faceted)
cm_data = []
for model_name, cm in confusion_matrices.items():
    row_totals = cm.sum(axis=1)
    cm_data.extend([
        {'Model': model_name, 'Actual': 'nontoxic', 'Predicted': 'nontoxic',
         'Count': int(cm[0, 0]), 'Percentage': 100*cm[0,0]/row_totals[0], 'Pct': f'({100*cm[0,0]/row_totals[0]:.1f}%)'},
        {'Model': model_name, 'Actual': 'nontoxic', 'Predicted': 'toxic',
         'Count': int(cm[0, 1]), 'Percentage': 100*cm[0,1]/row_totals[0], 'Pct': f'({100*cm[0,1]/row_totals[0]:.1f}%)'},
        {'Model': model_name, 'Actual': 'toxic',    'Predicted': 'nontoxic',
         'Count': int(cm[1, 0]), 'Percentage': 100*cm[1,0]/row_totals[1], 'Pct': f'({100*cm[1,0]/row_totals[1]:.1f}%)'},
        {'Model': model_name, 'Actual': 'toxic',    'Predicted': 'toxic',
         'Count': int(cm[1, 1]), 'Percentage': 100*cm[1,1]/row_totals[1], 'Pct': f'({100*cm[1,1]/row_totals[1]:.1f}%)'},
    ])

cm_all_df = pl.DataFrame(cm_data).with_columns(
    pl.col('Count').cast(pl.Utf8).alias('count_label')
)

cm_comparison_plot = (
    pln.ggplot(cm_all_df, pln.aes(x='Predicted', y='Actual', fill='Percentage'))
    + pln.geom_tile(color='white', size=1)
    + pln.geom_text(pln.aes(label='count_label'), size=10, color='white')
    + pln.geom_text(pln.aes(label='Pct'), size=7, color='white', nudge_y=-0.2)
    + pln.facet_wrap('~Model', ncol=3)
    + pln.scale_fill_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH, limits=(0, 100))
    + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(title='Confusion Matrices: MMseqs2 Test Set',
               x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(14, 10), strip_text=pln.element_text(size=10, weight='bold'))
)
cm_comparison_plot.save(os.path.join(OUTPUT_DIR, OUT_CONFUSION_MATRICES), dpi=300)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_CONFUSION_MATRICES)}")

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

cv_vs_test_plot = (
    pln.ggplot(pl.DataFrame(comparison_data), pln.aes(x='Model', y='Score', fill='Dataset'))
    + pln.geom_bar(stat='identity', position='dodge')
    + pln.facet_wrap('~Metric', ncol=4)
    + pln.scale_fill_manual(values={cv_label: TOX_CM_LOW, 'Test': TOX_CM_HIGH})
    + pln.labs(title='CV vs MMseqs2 Test Performance (tuned hyperparams)',
               x='Model', y='Score', fill='Dataset')
    + pln.theme_minimal()
    + pln.theme(figure_size=(16, 5), axis_text_x=pln.element_text(rotation=45, ha='right'),
                strip_text=pln.element_text(size=10, weight='bold'))
    + pln.ylim(0, 1)
)
cv_vs_test_plot.save(os.path.join(OUTPUT_DIR, OUT_CV_VS_TEST_PLOT), dpi=300)
print(f"Saved: {os.path.join(OUTPUT_DIR, OUT_CV_VS_TEST_PLOT)}")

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
