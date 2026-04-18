import os
import random
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

import numpy as np
import pandas as pd
import polars as pl

import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# ==================== SETUP ====================

output_dir = "outputs_toxClassv1MMseqs2_globalDownsample"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

seed = 1282026
np.random.seed(seed)
random.seed(seed)

# ==================== LOAD AND COMBINE TRAIN + TEST ====================

TRAIN_CSV = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_train.csv"
TEST_CSV  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_test.csv"

print(f"\nLoading train: {TRAIN_CSV}")
embed_df_train = pl.read_csv(TRAIN_CSV)
print(f"  {len(embed_df_train)} rows")

print(f"Loading test:  {TEST_CSV}")
embed_df_test = pl.read_csv(TEST_CSV)
print(f"  {len(embed_df_test)} rows")

embed_df = pl.concat([embed_df_train, embed_df_test])
print(f"\nCombined: {len(embed_df)} rows")
print(embed_df['label'].value_counts())

feature_cols = [f'column_{i}' for i in range(960)]
features_all = embed_df.select(feature_cols).to_numpy()

# ==================== PCA VISUALIZATION (COMBINED, UNBALANCED) ====================

n_components = 20
pca = PCA(n_components=n_components)
X_pca_all = pca.fit_transform(features_all)

pca_df = pl.DataFrame({
    'PC1': X_pca_all[:, 0],
    'PC2': X_pca_all[:, 1],
    'label': embed_df['label']
}).with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
).sort('Toxicity')

pca_plot = (
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.labs(title='PCA: Combined (Unbalanced)')
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot.save(os.path.join(output_dir, "pca_unbalanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_unbalanced.png')}")

# ==================== DOWNSAMPLE NONTOXIC CLASS (K-means, combined) ====================

print(f"\n{'='*60}")
print("DOWNSAMPLING NONTOXIC CLASS (combined dataset)")
print(f"{'='*60}")

toxic_mask    = embed_df['label'] == 1
nontoxic_mask = embed_df['label'] == 0

toxic_df    = embed_df.filter(toxic_mask)
nontoxic_df = embed_df.filter(nontoxic_mask)

toxic_features    = features_all[toxic_mask.to_numpy()]
nontoxic_features = features_all[nontoxic_mask.to_numpy()]

n_toxic    = len(toxic_df)
n_nontoxic = len(nontoxic_df)

print(f"\nToxic samples:    {n_toxic}")
print(f"Nontoxic samples: {n_nontoxic}")
print(f"Imbalance ratio:  {n_nontoxic/n_toxic:.2f}:1")

n_clusters = n_toxic
print(f"\nDownsampling using K-means clustering into {n_clusters} groups...")

kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
cluster_labels = kmeans.fit_predict(nontoxic_features)

selected_indices = []
for cluster_id in range(n_clusters):
    cluster_indices = np.where(cluster_labels == cluster_id)[0]
    if len(cluster_indices) > 0:
        centroid  = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(nontoxic_features[cluster_indices] - centroid, axis=1)
        selected_indices.append(cluster_indices[np.argmin(distances)])

nontoxic_downsampled_df = nontoxic_df[selected_indices]
embed_df_balanced = pl.concat([toxic_df, nontoxic_downsampled_df])

X_pca_balanced = np.vstack([
    X_pca_all[toxic_mask.to_numpy()],
    X_pca_all[nontoxic_mask.to_numpy()][selected_indices],
])
y_balanced = embed_df_balanced['label'].to_numpy()

print(f"\nBalanced class distribution:")
print(embed_df_balanced['label'].value_counts())
print(f"\n  Original: {n_nontoxic} nontoxic, {n_toxic} toxic")
print(f"  Balanced: {len(nontoxic_downsampled_df)} nontoxic, {n_toxic} toxic")

# ==================== VISUALIZE BALANCED PCA ====================

pca_df_balanced = pl.DataFrame({
    'PC1': X_pca_balanced[:, 0],
    'PC2': X_pca_balanced[:, 1],
    'label': embed_df_balanced['label']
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
    + pln.labs(title='PCA: Combined Balanced')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot_balanced.save(os.path.join(output_dir, "pca_balanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_balanced.png')}")

# ==================== RESTORE ORIGINAL CLUSTER-BASED SPLIT ====================

split_col = embed_df_balanced['split'].to_numpy()
train_mask = split_col == 'train'
test_mask  = split_col == 'test'

X_train, y_train = X_pca_balanced[train_mask], y_balanced[train_mask]
X_test,  y_test  = X_pca_balanced[test_mask],  y_balanced[test_mask]

# ==================== TRAIN SVM ====================

print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples:     {len(X_test)}")
print(f"\nTraining SVM on {n_components} principal components...")

clf = SVC(kernel='rbf', random_state=seed)
clf.fit(X_train, y_train)

y_train_pred = clf.predict(X_train)
y_test_pred  = clf.predict(X_test)

# ==================== EVALUATE ====================

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy  = accuracy_score(y_test,  y_test_pred)

print(f"\n{'='*50}")
print("CLASSIFICATION RESULTS (global downsample, original cluster-based split)")
print(f"{'='*50}")
print(f"Training Accuracy: {train_accuracy:.2%}")
print(f"Test Accuracy:     {test_accuracy:.2%}")

precision = precision_score(y_test, y_test_pred)
recall    = recall_score(y_test, y_test_pred)
f1        = f1_score(y_test, y_test_pred)

print(f"\nTest Set Performance:")
print(f"  Precision: {precision:.3f}")
print(f"  Recall:    {recall:.3f}")
print(f"  F1 Score:  {f1:.3f}")

print("\nTest Set Classification Report:")
print(classification_report(y_test, y_test_pred, target_names=['nontoxic', 'toxic']))

cm = confusion_matrix(y_test, y_test_pred)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

print("Test Set Confusion Matrix:")
print(f"                  Predicted")
print(f"               nontoxic        toxic")
print(f"Actual nontoxic     {cm[0,0]:3d}        {cm[0,1]:3d}")
print(f"                  ({cm_pct[0,0]:5.1f}%)    ({cm_pct[0,1]:5.1f}%)")
print(f"            toxic   {cm[1,0]:3d}        {cm[1,1]:3d}")
print(f"                  ({cm_pct[1,0]:5.1f}%)    ({cm_pct[1,1]:5.1f}%)")

# ==================== SAVE METRICS ====================

pl.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1 Score', 'Test Accuracy', 'Training Accuracy'],
    'Value':  [precision, recall, f1, test_accuracy, train_accuracy]
}).write_csv(os.path.join(output_dir, "test_performance_metrics.csv"))
print(f"Saved: {os.path.join(output_dir, 'test_performance_metrics.csv')}")

pd.DataFrame(
    classification_report(y_test, y_test_pred,
                          target_names=['nontoxic', 'toxic'],
                          output_dict=True)
).transpose().to_csv(os.path.join(output_dir, "classification_report.csv"))
print(f"Saved: {os.path.join(output_dir, 'classification_report.csv')}")

pl.DataFrame({
    'Actual':             ['nontoxic', 'toxic'],
    'Predicted_nontoxic': [cm[0, 0], cm[1, 0]],
    'Predicted_toxic':    [cm[0, 1], cm[1, 1]]
}).write_csv(os.path.join(output_dir, "confusion_matrix.csv"))
print(f"Saved: {os.path.join(output_dir, 'confusion_matrix.csv')}")

cm_df = pl.DataFrame({
    'actual':      ['nontoxic', 'nontoxic', 'toxic', 'toxic'],
    'predicted':   ['nontoxic', 'toxic', 'nontoxic', 'toxic'],
    'count':       [cm[0,0], cm[0,1], cm[1,0], cm[1,1]],
    'percentage':  [cm_pct[0,0], cm_pct[0,1], cm_pct[1,0], cm_pct[1,1]],
}).with_columns([
    pl.col('count').cast(pl.Utf8).alias('count_label'),
    pl.concat_str([
        pl.lit('('),
        pl.col('percentage').round(1).cast(pl.Utf8),
        pl.lit('%)')
    ]).alias('pct_label')
])

cm_plot = (
    pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
    + pln.geom_tile(color='white', size=1.5)
    + pln.geom_text(pln.aes(label='count_label'), size=20, color='white')
    + pln.geom_text(pln.aes(label='pct_label'), size=12, color='white', nudge_y=-0.15)
    + pln.scale_fill_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH)
    + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(5, 3.5))
)
cm_plot.save(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'confusion_matrix.png')}")

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*50}")
print(f"Output directory: {output_dir}")
