import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH
import random

import numpy as np
import pandas as pd
import polars as pl

import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ==================== CONFIG ====================

TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits/train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits/test.csv"
OUTPUT_DIR = "naturalnessBinaryClassificationMMseqs2/outputs_natClassMMseqs2_seed1282026"
MODEL_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

# Class names as they appear in source_class column
CLASS_A = "metagenomic"   # treated as "negative" / class 0
CLASS_B = "bindcraft"     # treated as "positive" / class 1

# Display labels used in plots and reports
LABEL_A = "metagenomic"
LABEL_B = "BindCraft"

SEED         = 1282026
N_PCA        = 20
N_EMBED_DIMS = 960

# ================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

print(f"Output directory: {OUTPUT_DIR}")
print(f"Model directory:  {MODEL_DIR}")

# ==================== LOAD PRE-SPLIT DATA ====================

print(f"\nLoading train: {TRAIN_CSV}")
embed_df_train = pl.read_csv(TRAIN_CSV)
print(f"  {len(embed_df_train)} rows")

print(f"Loading test:  {TEST_CSV}")
embed_df_test = pl.read_csv(TEST_CSV)
print(f"  {len(embed_df_test)} rows")

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

# Map source_class → integer label (CLASS_A=0, CLASS_B=1)
def to_label(df):
    return (df['source_class'] == CLASS_B).cast(pl.Int32).to_numpy()

# ==================== PCA (fit on train, transform both) ====================

features_train = embed_df_train.select(feature_cols).to_numpy()
features_test  = embed_df_test.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA)
X_pca_train = pca.fit_transform(features_train)
X_pca_test  = pca.transform(features_test)

# Plot unbalanced train PCA
pca_df = pl.DataFrame({
    'PC1':          X_pca_train[:, 0],
    'PC2':          X_pca_train[:, 1],
    'source_class': embed_df_train['source_class'],
}).sort('source_class', descending=True)

(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.labs(title='PCA: Train Set (Unbalanced)', color='Class')
    + pln.scale_color_manual(values={CLASS_A: NATURAL, CLASS_B: GENERATED})
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, "pca_unbalanced.png"), dpi=300)
print(f"Saved: pca_unbalanced.png")

# ==================== DOWNSAMPLE MAJORITY CLASS (Random, train only) ====================

print(f"\n{'='*60}")
print(f"DOWNSAMPLING {CLASS_A.upper()} CLASS (train set only)")
print(f"{'='*60}")

print("\nOriginal train class distribution:")
print(embed_df_train['source_class'].value_counts())

mask_a = (embed_df_train['source_class'] == CLASS_A).to_numpy()
mask_b = (embed_df_train['source_class'] == CLASS_B).to_numpy()

df_a = embed_df_train.filter(pl.col('source_class') == CLASS_A)
df_b = embed_df_train.filter(pl.col('source_class') == CLASS_B)

n_a = len(df_a)
n_b = len(df_b)
minority_n = min(n_a, n_b)
majority_df, majority_mask = (
    (df_a, mask_a) if n_a > n_b else (df_b, mask_b)
)
minority_df = df_b if n_a > n_b else df_a

print(f"\n{CLASS_A}: {n_a}   {CLASS_B}: {n_b}")
print(f"Imbalance ratio: {max(n_a,n_b)/min(n_a,n_b):.2f}:1")
print(f"\nDownsampling majority to {minority_n} randomly...")

rng = np.random.RandomState(SEED)
selected = rng.choice(len(majority_df), size=minority_n, replace=False)

majority_downsampled = majority_df[selected]
embed_df_balanced = pl.concat([minority_df, majority_downsampled])

pca_balanced = np.vstack([
    X_pca_train[~majority_mask],
    X_pca_train[majority_mask][selected],
])
y_train = to_label(embed_df_balanced)

print(f"\nBalanced train class distribution:")
print(embed_df_balanced['source_class'].value_counts())

# Plot balanced train PCA
pca_bal_df = pl.DataFrame({
    'PC1':          pca_balanced[:, 0],
    'PC2':          pca_balanced[:, 1],
    'source_class': embed_df_balanced['source_class'],
}).sort('source_class', descending=True)

(
    pln.ggplot(pca_bal_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.scale_color_manual(values={CLASS_A: NATURAL, CLASS_B: GENERATED})
    + pln.labs(title='PCA: Train Set (Balanced)', color='Class')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, "pca_balanced.png"), dpi=300)
print(f"Saved: pca_balanced.png")

# ==================== TRAIN SVM ====================

y_test = to_label(embed_df_test)

print(f"\nTraining samples: {len(pca_balanced)}")
print(f"Test samples:     {len(X_pca_test)}")
print(f"\nTraining SVM on {N_PCA} principal components...")

clf = SVC(kernel='rbf', random_state=SEED)
clf.fit(pca_balanced, y_train)

y_train_pred = clf.predict(pca_balanced)
y_test_pred  = clf.predict(X_pca_test)

# Save models
pickle.dump(clf, open(os.path.join(MODEL_DIR, "svm_naturalness.pkl"), "wb"))
pickle.dump(pca, open(os.path.join(MODEL_DIR, "pca_naturalness.pkl"), "wb"))
print(f"Saved models to: {MODEL_DIR}")

# ==================== EVALUATE ====================

target_names = [LABEL_A, LABEL_B]

train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

print(f"\n{'='*50}")
print("CLASSIFICATION RESULTS")
print(f"{'='*50}")
print(f"Training Accuracy: {train_acc:.2%}")
print(f"Test Accuracy:     {test_acc:.2%}")

prec = precision_score(y_test, y_test_pred)
rec  = recall_score(y_test, y_test_pred)
f1   = f1_score(y_test, y_test_pred)

print(f"\nTest Set Performance:")
print(f"  Precision: {prec:.3f}")
print(f"  Recall:    {rec:.3f}")
print(f"  F1 Score:  {f1:.3f}")

print(f"\nTest Set Classification Report:")
print(classification_report(y_test, y_test_pred, target_names=target_names))

cm     = confusion_matrix(y_test, y_test_pred)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

print("Test Set Confusion Matrix:")
print(f"                    Predicted")
print(f"               {LABEL_A:>12s}  {LABEL_B:>12s}")
print(f"Actual {LABEL_A:>12s}  {cm[0,0]:6d}  ({cm_pct[0,0]:5.1f}%)    {cm[0,1]:6d}  ({cm_pct[0,1]:5.1f}%)")
print(f"       {LABEL_B:>12s}  {cm[1,0]:6d}  ({cm_pct[1,0]:5.1f}%)    {cm[1,1]:6d}  ({cm_pct[1,1]:5.1f}%)")

# ==================== SAVE METRICS ====================

pl.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1 Score', 'Test Accuracy', 'Training Accuracy'],
    'Value':  [prec, rec, f1, test_acc, train_acc],
}).write_csv(os.path.join(OUTPUT_DIR, "test_performance_metrics.csv"))

pd.DataFrame(
    classification_report(y_test, y_test_pred, target_names=target_names, output_dict=True)
).transpose().to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

pl.DataFrame({
    'Actual':                  [LABEL_A, LABEL_B],
    f'Predicted_{LABEL_A}':    [cm[0, 0], cm[1, 0]],
    f'Predicted_{LABEL_B}':    [cm[0, 1], cm[1, 1]],
}).write_csv(os.path.join(OUTPUT_DIR, "confusion_matrix.csv"))

percentages = [cm_pct[0,0], cm_pct[0,1], cm_pct[1,0], cm_pct[1,1]]
cm_df = pl.DataFrame({
    'actual':     [LABEL_A, LABEL_A, LABEL_B, LABEL_B],
    'predicted':  [LABEL_A, LABEL_B, LABEL_A, LABEL_B],
    'count':      [cm[0,0], cm[0,1], cm[1,0], cm[1,1]],
    'percentage': percentages,
    'text_color': ['white' if p > 50 else 'black' for p in percentages],
}).with_columns([
    pl.col('count').cast(pl.Utf8).alias('count_label'),
    pl.concat_str([
        pl.lit('('),
        pl.col('percentage').round(1).cast(pl.Utf8),
        pl.lit('%)'),
    ]).alias('pct_label'),
])

(
    pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
    + pln.geom_tile(color='#888888', size=1.5)
    + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=20)
    + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=12, nudge_y=-0.15)
    + pln.scale_color_identity()
    + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
    + pln.scale_x_discrete(limits=[LABEL_B, LABEL_A])
    + pln.scale_y_discrete(limits=[LABEL_A, LABEL_B])
    + pln.labs(x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(5, 3.5),
                legend_background=pln.element_rect(color='#888888', size=0.8))
).save(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*50}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Model directory:  {MODEL_DIR}")
