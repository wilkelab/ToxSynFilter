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

TRAIN_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class_seed1282026/train.csv"
TEST_CSV   = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class_seed1282026/test.csv"
OUTPUT_DIR = "naturalnessMulticlassClassificationMMseqs2/outputs_natClassMMseqs2_3class_seed1282026"
MODEL_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

# Classes in order — index in this list becomes the integer label
CLASSES = ["bindcraft", "metagenomic", "uniref"]

# Display labels for plots and reports (same order as CLASSES)
DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]

# One color per class (same order as CLASSES)
CLASS_COLORS = {
    "metagenomic": NATURAL,      # teal
    "bindcraft":   GENERATED,    # salmon
    "uniref":      "#9B59B6",    # purple
}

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
print(f"Classes: {CLASSES}")

# ==================== LOAD PRE-SPLIT DATA ====================

print(f"\nLoading train: {TRAIN_CSV}")
embed_df_train = pl.read_csv(TRAIN_CSV)
print(f"  {len(embed_df_train)} rows")

print(f"Loading test:  {TEST_CSV}")
embed_df_test = pl.read_csv(TEST_CSV)
print(f"  {len(embed_df_test)} rows")

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

label_map = {cls: i for i, cls in enumerate(CLASSES)}

def to_label(df: pl.DataFrame) -> np.ndarray:
    return df['source_class'].map_elements(lambda c: label_map[c], return_dtype=pl.Int32).to_numpy()

# ==================== PCA (fit on train, transform both) ====================

features_train = embed_df_train.select(feature_cols).to_numpy()
features_test  = embed_df_test.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA)
X_pca_train = pca.fit_transform(features_train)
X_pca_test  = pca.transform(features_test)

pca_df = pl.DataFrame({
    'PC1':          X_pca_train[:, 0],
    'PC2':          X_pca_train[:, 1],
    'source_class': embed_df_train['source_class'],
}).sort('source_class', descending=True)

(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.labs(title='PCA: Train Set (Unbalanced)', color='Class')
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, "pca_unbalanced.png"), dpi=300)
print(f"Saved: pca_unbalanced.png")

# ==================== DOWNSAMPLE ALL CLASSES TO MINORITY SIZE ====================

print(f"\n{'='*60}")
print("DOWNSAMPLING TO MINORITY CLASS SIZE (train set only)")
print(f"{'='*60}")

print("\nOriginal train class distribution:")
print(embed_df_train['source_class'].value_counts())

rng = np.random.RandomState(SEED)

class_dfs  = {cls: embed_df_train.filter(pl.col('source_class') == cls) for cls in CLASSES}
class_counts = {cls: len(df) for cls, df in class_dfs.items()}
minority_n = min(class_counts.values())

print(f"\nClass counts: { {c: n for c, n in class_counts.items()} }")
print(f"Imbalance ratio: {max(class_counts.values())/minority_n:.2f}:1")
print(f"\nDownsampling all classes to {minority_n} randomly...")

# Downsample each class; track which original train indices are kept per class
balanced_dfs      = []
pca_parts         = []
class_start_idx   = {}
cursor = 0
for cls in CLASSES:
    df   = class_dfs[cls]
    n    = len(df)
    # row positions in the original train array for this class
    orig_positions = np.where(embed_df_train['source_class'].to_numpy() == cls)[0]
    if n > minority_n:
        sel = rng.choice(n, size=minority_n, replace=False)
        balanced_dfs.append(df[sel])
        pca_parts.append(X_pca_train[orig_positions[sel]])
    else:
        balanced_dfs.append(df)
        pca_parts.append(X_pca_train[orig_positions])

embed_df_balanced = pl.concat(balanced_dfs)
pca_balanced      = np.vstack(pca_parts)
y_train           = to_label(embed_df_balanced)

print(f"\nBalanced train class distribution:")
print(embed_df_balanced['source_class'].value_counts())

pca_bal_df = pl.DataFrame({
    'PC1':          pca_balanced[:, 0],
    'PC2':          pca_balanced[:, 1],
    'source_class': embed_df_balanced['source_class'],
}).sort('source_class', descending=True)

(
    pln.ggplot(pca_bal_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.scale_color_manual(values=CLASS_COLORS)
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

clf = SVC(kernel='rbf', random_state=SEED, decision_function_shape='ovr')
clf.fit(pca_balanced, y_train)

y_train_pred = clf.predict(pca_balanced)
y_test_pred  = clf.predict(X_pca_test)

pickle.dump(clf, open(os.path.join(MODEL_DIR, "svm_naturalness_multiclass.pkl"), "wb"))
pickle.dump(pca, open(os.path.join(MODEL_DIR, "pca_naturalness_multiclass.pkl"), "wb"))
print(f"Saved models to: {MODEL_DIR}")

# ==================== EVALUATE ====================

train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

prec = precision_score(y_test, y_test_pred, average='macro')
rec  = recall_score(y_test,  y_test_pred, average='macro')
f1   = f1_score(y_test,     y_test_pred, average='macro')

print(f"\n{'='*50}")
print("CLASSIFICATION RESULTS")
print(f"{'='*50}")
print(f"Training Accuracy: {train_acc:.2%}")
print(f"Test Accuracy:     {test_acc:.2%}")
print(f"\nTest Set Performance (macro avg):")
print(f"  Precision: {prec:.3f}")
print(f"  Recall:    {rec:.3f}")
print(f"  F1 Score:  {f1:.3f}")

print(f"\nTest Set Classification Report:")
print(classification_report(y_test, y_test_pred, target_names=DISPLAY_LABELS))

# ==================== CONFUSION MATRIX ====================

cm     = confusion_matrix(y_test, y_test_pred)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

print("Test Set Confusion Matrix (rows=actual, cols=predicted):")
header = "".join(f"{lbl:>14s}" for lbl in DISPLAY_LABELS)
print(f"{'':>16s}{header}")
for i, lbl in enumerate(DISPLAY_LABELS):
    row = "".join(f"  {cm[i,j]:5d}({cm_pct[i,j]:4.1f}%)" for j in range(len(CLASSES)))
    print(f"  {lbl:>14s}{row}")

# ==================== SAVE METRICS ====================

pl.DataFrame({
    'Metric': ['Precision (macro)', 'Recall (macro)', 'F1 Score (macro)',
               'Test Accuracy', 'Training Accuracy'],
    'Value':  [prec, rec, f1, test_acc, train_acc],
}).write_csv(os.path.join(OUTPUT_DIR, "test_performance_metrics.csv"))

pd.DataFrame(
    classification_report(y_test, y_test_pred, target_names=DISPLAY_LABELS, output_dict=True)
).transpose().to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

# Build long-format confusion matrix for ggplot
cm_rows = []
for i, actual in enumerate(DISPLAY_LABELS):
    for j, predicted in enumerate(DISPLAY_LABELS):
        count = int(cm[i, j])
        pct   = float(cm_pct[i, j])
        cm_rows.append({
            'actual':      actual,
            'predicted':   predicted,
            'count':       count,
            'percentage':  pct,
            'text_color':  'white' if pct > 50 else 'black',
            'count_label': str(count),
            'pct_label':   f'({pct:.1f}%)',
        })

cm_df = pl.DataFrame(cm_rows)

# Save raw confusion matrix CSV
pl.DataFrame(
    {**{'Actual': DISPLAY_LABELS},
     **{f'Predicted_{lbl}': [int(cm[i, j]) for i in range(len(CLASSES))]
        for j, lbl in enumerate(DISPLAY_LABELS)}}
).write_csv(os.path.join(OUTPUT_DIR, "confusion_matrix.csv"))

(
    pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
    + pln.geom_tile(color='#888888', size=1.0)
    + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
    + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=9, nudge_y=-0.18)
    + pln.scale_color_identity()
    + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
    + pln.scale_x_discrete(limits=DISPLAY_LABELS)
    + pln.scale_y_discrete(limits=list(reversed(DISPLAY_LABELS)))
    + pln.labs(x='Predicted', y='Actual', fill='%')
    + pln.coord_fixed(ratio=1)
    + pln.theme_minimal()
    + pln.theme(figure_size=(6, 5),
                axis_text_x=pln.element_text(angle=35, hjust=1),
                legend_background=pln.element_rect(color='#888888', size=0.8))
).save(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*50}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Model directory:  {MODEL_DIR}")
