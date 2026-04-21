"""
holdoutDoubleFilter/03_train_natfilter.py

Trains a NatFilter (natural vs bindcraft) SVM classifier by:
  1. Combining Train_natural.csv + Train_bindcraft.csv
  2. Downsampling the majority class (train only)
  3. Training an RBF SVM on PCA-reduced embeddings
  4. Evaluating on Test_combined.csv

Saved model: natfilter_pca{N_PCA}.pkl  (contains pca + clf)

Usage:
    python 03_train_natfilter.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits"
OUTPUT_DIR = "outputs_natfilter"
MODELS_DIR = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
SEED         = 1282026
N_PCA        = 20
N_EMBED_DIMS = 960
CLASS_NAT    = "natural"    # treated as class 0
CLASS_BC     = "bindcraft"  # treated as class 1
# =======================================================

import os
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import NATURAL, GENERATED, NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
import argparse
from sklearn.svm import SVC

_parser = argparse.ArgumentParser(description="Train NatFilter classifier")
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

splits_dir   = Path(SPLITS_DIR)
feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

# ── Load + combine train sets ─────────────────────────────────────────────────
print(f"Loading Train_natural.csv ...")
train_nat = pl.read_csv(splits_dir / "Train_natural.csv")
print(f"  {len(train_nat):,} rows")

print(f"Loading Train_bindcraft.csv ...")
train_bc = pl.read_csv(splits_dir / "Train_bindcraft.csv")
print(f"  {len(train_bc):,} rows")

print(f"Loading Test_combined.csv ...")
test_df = pl.read_csv(splits_dir / "Test_combined.csv")
print(f"  {len(test_df):,} rows")

embed_df_train = pl.concat([train_nat, train_bc], how="diagonal")
print(f"\nCombined train: {len(embed_df_train):,} sequences")
print(embed_df_train['source_class'].value_counts())

# ── PCA (fit on full combined train) ─────────────────────────────────────────
features_train_all = embed_df_train.select(feature_cols).to_numpy()
features_test      = test_df.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA)
X_pca_train_all = pca.fit_transform(features_train_all)
X_pca_test      = pca.transform(features_test)

# Plot unbalanced train
pca_df = pl.DataFrame({
    'PC1': X_pca_train_all[:, 0], 'PC2': X_pca_train_all[:, 1],
    'source_class': embed_df_train['source_class'],
}).sort('source_class', descending=True)
(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.labs(title='PCA: Train Set (Unbalanced)', color='Class')
    + pln.scale_color_manual(values={CLASS_NAT: NATURAL, CLASS_BC: GENERATED})
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, "pca_unbalanced.png"), dpi=300)

# ── Downsample majority class (train only) ────────────────────────────────────
print(f"\n{'='*60}\nDOWNSAMPLING (train set only)\n{'='*60}")

df_nat_train = embed_df_train.filter(pl.col('source_class') == CLASS_NAT)
df_bc_train  = embed_df_train.filter(pl.col('source_class') == CLASS_BC)
n_nat, n_bc  = len(df_nat_train), len(df_bc_train)
minority_n   = min(n_nat, n_bc)
print(f"  {CLASS_NAT}: {n_nat:,}   {CLASS_BC}: {n_bc:,}")
print(f"  Imbalance ratio: {max(n_nat, n_bc)/min(n_nat, n_bc):.2f}:1")
print(f"  Downsampling majority to {minority_n:,} ...")

rng = np.random.RandomState(SEED)
if n_nat > n_bc:
    majority_df, minority_df = df_nat_train, df_bc_train
    majority_pca = X_pca_train_all[:n_nat]
    minority_pca = X_pca_train_all[n_nat:]
else:
    majority_df, minority_df = df_bc_train, df_nat_train
    majority_pca = X_pca_train_all[n_nat:]
    minority_pca = X_pca_train_all[:n_nat]

sel = rng.choice(len(majority_df), size=minority_n, replace=False)
majority_downsampled = majority_df[sel]
embed_df_balanced    = pl.concat([minority_df, majority_downsampled])
X_pca_balanced       = np.vstack([minority_pca, majority_pca[sel]])
y_train = (embed_df_balanced['source_class'] == CLASS_BC).cast(pl.Int32).to_numpy()

print(f"\nBalanced train distribution:")
print(embed_df_balanced['source_class'].value_counts())

# Plot balanced
pca_bal_df = pl.DataFrame({
    'PC1': X_pca_balanced[:, 0], 'PC2': X_pca_balanced[:, 1],
    'source_class': embed_df_balanced['source_class'],
}).sort('source_class', descending=True)
(
    pln.ggplot(pca_bal_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.scale_color_manual(values={CLASS_NAT: NATURAL, CLASS_BC: GENERATED})
    + pln.labs(title='PCA: Train Set (Balanced)', color='Class')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, "pca_balanced.png"), dpi=300)

# ── Train SVM ────────────────────────────────────────────────────────────────
y_test = (test_df['source_class'] == CLASS_BC).cast(pl.Int32).to_numpy()

print(f"\nTraining samples: {len(X_pca_balanced):,}")
print(f"Test samples:     {len(X_pca_test):,}")
print(f"\nTraining RBF SVM on {N_PCA} PCs ...")

clf = SVC(kernel='rbf', random_state=SEED, probability=True)
clf.fit(X_pca_balanced, y_train)

y_train_pred = clf.predict(X_pca_balanced)
y_test_pred  = clf.predict(X_pca_test)

# ── Evaluate ─────────────────────────────────────────────────────────────────
target_names = [CLASS_NAT, CLASS_BC]

train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)
prec = precision_score(y_test, y_test_pred, zero_division=0)
rec  = recall_score(y_test, y_test_pred, zero_division=0)
f1   = f1_score(y_test, y_test_pred, zero_division=0)

print(f"\n{'='*50}\nCLASSIFICATION RESULTS\n{'='*50}")
print(f"Training Accuracy: {train_acc:.2%}")
print(f"Test Accuracy:     {test_acc:.2%}")
print(f"Test Precision:    {prec:.3f}")
print(f"Test Recall:       {rec:.3f}")
print(f"Test F1:           {f1:.3f}")
print(f"\n{classification_report(y_test, y_test_pred, target_names=target_names)}")

cm     = confusion_matrix(y_test, y_test_pred)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

# ── Save metrics ─────────────────────────────────────────────────────────────
pl.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1', 'Test Accuracy', 'Train Accuracy'],
    'Value':  [prec, rec, f1, test_acc, train_acc],
}).write_csv(os.path.join(OUTPUT_DIR, "test_performance_metrics.csv"))

pl.DataFrame({
    'Actual':               [CLASS_NAT, CLASS_BC],
    f'Predicted_{CLASS_NAT}': [cm[0,0], cm[1,0]],
    f'Predicted_{CLASS_BC}':  [cm[0,1], cm[1,1]],
}).write_csv(os.path.join(OUTPUT_DIR, "confusion_matrix.csv"))

# CM plot
pcts = [cm_pct[0,0], cm_pct[0,1], cm_pct[1,0], cm_pct[1,1]]
cm_df = pl.DataFrame({
    'actual':     [CLASS_NAT, CLASS_NAT, CLASS_BC, CLASS_BC],
    'predicted':  [CLASS_NAT, CLASS_BC,  CLASS_NAT, CLASS_BC],
    'count':      [cm[0,0], cm[0,1], cm[1,0], cm[1,1]],
    'percentage': pcts,
    'text_color': ['white' if p > 50 else 'black' for p in pcts],
}).with_columns([
    pl.col('count').cast(pl.Utf8).alias('count_label'),
    pl.concat_str([pl.lit('('), pl.col('percentage').round(1).cast(pl.Utf8),
                   pl.lit('%)')]).alias('pct_label'),
])
(
    pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
    + pln.geom_tile(color='#888888', size=1.5)
    + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=20)
    + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=12, nudge_y=-0.15)
    + pln.scale_color_identity()
    + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
    + pln.scale_x_discrete(limits=[CLASS_BC, CLASS_NAT])
    + pln.scale_y_discrete(limits=[CLASS_NAT, CLASS_BC])
    + pln.labs(x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(5, 3.5),
                legend_background=pln.element_rect(color='#888888', size=0.8))
).save(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)

# ── Save model ────────────────────────────────────────────────────────────────
pkl_path = os.path.join(MODELS_DIR, f"natfilter_pca{N_PCA}.pkl")
with open(pkl_path, 'wb') as f:
    pickle.dump({'pca': pca, 'clf': clf}, f)
print(f"\nSaved model: {pkl_path}")

print(f"\n{'='*50}\nALL NATFILTER OUTPUTS SAVED\n{'='*50}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Model:            {pkl_path}")
