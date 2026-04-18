"""
Sanity check: train and test on the SAME data (test set).

Expected result if pipeline is correct:
  - All models should achieve ~100% accuracy / F1 / MCC on both train and test
    (they are the same set, so perfect memorization is expected)

If a model cannot overfit its own training data here, there is a bug in:
  - feature loading / column alignment
  - label loading
  - PCA transform
  - or the model itself
"""

import random

import numpy as np
import pandas as pd
import polars as pl

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import xgboost as xgb

# ==================== CONFIGURATION ====================

# Point at whichever test CSV you want to sanity-check
SANITY_CSV = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_bindcraft_test.csv"

SEED  = 4152026
N_PCA = 20

# ==================== SETUP ====================

np.random.seed(SEED)
random.seed(SEED)

device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'

# ==================== LOAD — same file for train AND test ====================

print(f"Loading: {SANITY_CSV}")
df = pl.read_csv(SANITY_CSV)
print(f"  {len(df)} rows")

print(f"\nLabel distribution:")
print(df['label'].value_counts().sort('label'))

feature_cols   = [f'column_{i}' for i in range(960)]
features_raw   = df.select(feature_cols).to_numpy()
y              = df['label'].to_numpy()

# ==================== PCA ====================

pca    = PCA(n_components=N_PCA)
X      = pca.fit_transform(features_raw)  # fit+transform on same data
print(f"\nPCA variance explained (cumulative, {N_PCA} components): "
      f"{pca.explained_variance_ratio_.cumsum()[-1]:.1%}")

# ==================== MODELS (fixed hyperparams, no CV) ====================

n_nontoxic = (y == 0).sum()
n_toxic    = (y == 1).sum()
spw        = n_nontoxic / n_toxic

classifiers = {
    'Logistic Regression': LogisticRegression(C=1, max_iter=2000,
                                               random_state=SEED,
                                               class_weight='balanced'),
    'SVM':                 SVC(kernel='rbf', C=10, gamma='scale',
                               random_state=SEED, class_weight='balanced'),
    'Random Forest':       RandomForestClassifier(n_estimators=100,
                                                   random_state=SEED,
                                                   class_weight='balanced'),
    'Extra Trees':         ExtraTreesClassifier(n_estimators=100,
                                                random_state=SEED,
                                                class_weight='balanced'),
    'XGBoost':             xgb.XGBClassifier(n_estimators=100, max_depth=6,
                                              random_state=SEED,
                                              eval_metric='logloss',
                                              verbosity=0, device=device,
                                              scale_pos_weight=spw),
    'MLP':                 MLPClassifier(hidden_layer_sizes=(128, 64),
                                         max_iter=500, random_state=SEED),
}

# ==================== FIT + PREDICT ON SAME DATA ====================

print(f"\n{'='*60}")
print("SANITY CHECK — train=test (should overfit to ~100%)")
print(f"{'='*60}")

results = []

for name, clf in classifiers.items():
    clf.fit(X, y)
    y_pred = clf.predict(X)

    acc   = accuracy_score(y, y_pred)
    f1    = f1_score(y, y_pred, zero_division=0)
    prec  = precision_score(y, y_pred, zero_division=0)
    rec   = recall_score(y, y_pred)
    mcc   = matthews_corrcoef(y, y_pred)

    results.append({
        'Model':     name,
        'Accuracy':  acc,
        'Precision': prec,
        'Recall':    rec,
        'F1':        f1,
        'MCC':       mcc,
        'PASS':      '✓' if acc > 0.95 else '✗ INVESTIGATE',
    })

    print(f"\n{name}")
    print(f"  Accuracy:  {acc:.2%}  {'✓' if acc > 0.95 else '✗ INVESTIGATE'}")
    print(f"  Precision: {prec:.3f}")
    print(f"  Recall:    {rec:.3f}")
    print(f"  F1:        {f1:.3f}")
    print(f"  MCC:       {mcc:.3f}")
    print(classification_report(y, y_pred, target_names=['nontoxic', 'toxic']))

print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(pd.DataFrame(results).to_string(index=False))
print(f"\nAll models should show Accuracy > 95% and PASS = ✓")
print("If any model shows ✗, inspect that model's data path for bugs.")
