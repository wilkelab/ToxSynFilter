import os
import random
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

import numpy as np
import pandas as pd
import polars as pl
import torch

import plotnine as pln
from tqdm import tqdm

from sklearn.model_selection import train_test_split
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

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()

# ==================== SETUP ====================

# Create outputs directory if it doesn't exist
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

seed = 1282026  # Fixed seed for reproducibility 
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'Device: {device}')

# ==================== LOAD DATA & CREATE LABELS ====================

data_complete = pl.read_csv("data/Round1AcrToxData.csv")

#plot distribution
density_plot = (
    pln.ggplot(data_complete, pln.aes(x='log2FoldChange'))
    + pln.geom_density()
    + pln.geom_vline(
    xintercept=-1,
    linetype='dashed',
    color='red',
    alpha=0.7
)
    + pln.theme_bw()
    )
density_plot.save(os.path.join(output_dir, "density_plot.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'density_plot.png')}")

# Create toxicity label: toxic = padj < 0.05 AND log2FoldChange < -1
# 1 for toxic, 0 for nontoxic
data_complete = data_complete.with_columns(
    pl.when(
        (pl.col("padj") < 0.05) & (pl.col("log2FoldChange") < -1)
    )
    .then(pl.lit(1))
    .otherwise(pl.lit(0))
    .alias('label')
)

#check class imbalance
data_complete['label'].value_counts()

# ==================== EXTRACT EMBEDDINGS ====================

# Check if embeddings already exist
toxEmbeddingsSaved = os.path.join(output_dir, "embeddings.csv")

if os.path.exists(toxEmbeddingsSaved):
    print(f"\n{'='*50}")
    print(f"Found existing embeddings at {toxEmbeddingsSaved}")
    print("Loading embeddings from file (skipping extraction)...")
    print(f"{'='*50}")
    embed_df = pl.read_csv(toxEmbeddingsSaved)
else:
    print(f"\n{'='*50}")
    print("Extracting embeddings...")
    print(f"{'='*50}")
    
    # Load tokenizer and model
    print("\nLoading ESMC model...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
    model.eval()  # Put in evaluation mode
    
    mean_representations = {}

    with torch.no_grad():  # disable gradient calculations
        for seq_id, sequence in tqdm(  # iterate using a nice progress bar
            data_complete.select(["ID", "Protein_Sequence"]).iter_rows(),
            desc="Processing sequences",
            leave=False,
            total=len(data_complete),
        ):
            # tokenize without padding or truncation
            tokens = tokenizer([sequence], padding=False, truncation=False, return_tensors='pt')
            
            # move to device
            tokens = tokens['input_ids'].to(device)
            
            # get model output (embeddings from ESMC)
            output = model(sequence_tokens=tokens)
            
            # get the embeddings
            embeddings = output.embeddings[0]  # First and only sequence (batch size = 1)
            
            # extract the mean embeddings for the sequence, excluding [CLS] and [EOS]
            representations = embeddings[1:-1, :].detach().cpu()
            
            # compute mean representation of the sequence
            mean_representations[seq_id] = representations.mean(dim=0)

    # join embeddings and original data frame
    embed = pl.DataFrame(mean_representations).transpose(include_header=True, header_name='ID')
    embed_df = data_complete.join(embed, on='ID')
    
    # Save embeddings for future use
    embed_df.write_csv(toxEmbeddingsSaved)
    print(f"\nSaved embeddings to {toxEmbeddingsSaved}")
    print(f"Next time you run this script, embeddings will be loaded from this file!")

embed_df

# ==================== PCA ====================
# select only the embedding columns (there are 960 for the 300M parameter ESMC model)
features = embed_df.select(pl.col([f'column_{str(i)}' for i in range(960)]))

# run PCA and extract 20 components
n_components = 20
X_pca  = PCA(n_components=n_components).fit_transform(features)

# create data frame of first two components for visualization
pca_df = pl.DataFrame({
    'PC1': X_pca[:, 0],
    'PC2': X_pca[:, 1],
    'label': embed_df['label']
})

# Create toxicity label column (for Polars)
pca_df = pca_df.with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
)

# Sort so toxic points are plotted last (on top)
pca_df_sorted = pca_df.sort('Toxicity')  # 'nontoxic' comes before 'toxic' alphabetically

# Plot PCA
pca_plot = (
    pln.ggplot(pca_df_sorted, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.labs(title='PCA: Unbalanced Dataset')    
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.theme_bw()
    + pln.theme(
        figure_size = (5, 3.5)
    )
)
pca_plot.save(os.path.join(output_dir, "pca_unbalanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_unbalanced.png')}")

# ==================== Downsample Nontoxic Class (K-means cluster)=================

print(f"\n{'='*60}")
print("DOWNSAMPLING NONTOXIC CLASS")
print(f"{'='*60}")

# Check original class distribution
print("\nOriginal class distribution:")
print(embed_df['label'].value_counts())

# Separate toxic and nontoxic samples
toxic_mask = embed_df['label'] == 1
nontoxic_mask = embed_df['label'] == 0

toxic_df = embed_df.filter(toxic_mask)
nontoxic_df = embed_df.filter(nontoxic_mask)

toxic_features = features.filter(toxic_mask).to_numpy()
nontoxic_features = features.filter(nontoxic_mask).to_numpy()

n_toxic = len(toxic_df)
n_nontoxic = len(nontoxic_df)

print(f"\nToxic samples: {n_toxic}")
print(f"Nontoxic samples: {n_nontoxic}")
print(f"Imbalance ratio: {n_nontoxic/n_toxic:.2f}:1")

# Downsample nontoxic using K-means clustering
target_nontoxic = n_toxic
n_clusters = target_nontoxic
print(f"\nDownsampling using K-means clustering into {n_clusters} groups...")

kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
cluster_labels = kmeans.fit_predict(nontoxic_features)


selected_indices = []
for cluster_id in range(n_clusters):
    cluster_mask = cluster_labels == cluster_id
    cluster_indices = np.where(cluster_mask)[0]
    
    if len(cluster_indices) > 0:
        cluster_features = nontoxic_features[cluster_indices]
        centroid = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(cluster_features - centroid, axis=1)
        closest_idx = cluster_indices[np.argmin(distances)]
        selected_indices.append(closest_idx)

nontoxic_downsampled_df = nontoxic_df[selected_indices]
features_balanced = pl.concat([
    features.filter(toxic_mask),
    features.filter(nontoxic_mask)[selected_indices]
])

# Combine toxic and downsampled nontoxic
embed_df_balanced = pl.concat([toxic_df, nontoxic_downsampled_df])

print(f"\nDownsampled class distribution:")
print(embed_df_balanced['label'].value_counts())

# Update PCA with balanced data
print(f"\nRecomputing PCA on balanced dataset...")
X_pca_balanced = PCA(n_components=n_components).fit_transform(features_balanced)

# Update labels
y_balanced = embed_df_balanced['label']

print(f" Downsampling complete...")
print(f"  Original: {n_nontoxic} nontoxic, {n_toxic} toxic")
print(f"  Balanced: {len(nontoxic_downsampled_df)} nontoxic, {n_toxic} toxic")

# ==================== Visualize Balanced PCA ====================

# Create PCA dataframe for balanced data
pca_df_balanced = pl.DataFrame({
    'PC1': X_pca_balanced[:, 0],
    'PC2': X_pca_balanced[:, 1],
    'label': embed_df_balanced['label']
})

# Create toxicity label column
pca_df_balanced = pca_df_balanced.with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
)

# Sort so toxic points are plotted last
pca_df_balanced_sorted = pca_df_balanced.sort('Toxicity')

# Plot balanced PCA
pca_plot_balanced = (
    pln.ggplot(pca_df_balanced_sorted, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.labs(title='PCA: Balanced Dataset')
    + pln.theme_bw()
    + pln.theme(
        figure_size=(5, 3.5)
    )
)
pca_plot_balanced.save(os.path.join(output_dir, "pca_balanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_balanced.png')}")

# ==================== Train-test-split on balanced data PCA ====================
y = y_balanced
#we train model on dimension-reduced dataset due to not enough samples for this run.
X_train, X_test, y_train, y_test = train_test_split(
    X_pca_balanced, y, test_size=0.2, random_state=seed, stratify=y
)

# ======== Use SVM Classifier (was best-performing in multi-model analysis) ============
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# train SVM
print(f"\nTraining classifier on {n_components} principal components...")
clf = SVC(kernel='rbf', random_state=seed)
clf.fit(X_train, y_train)
    
# make predictions
y_train_pred = clf.predict(X_train)
y_test_pred = clf.predict(X_test)
    
# ==========================evaluate performance=================================
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
    
print(f"\n{'='*50}")
print("CLASSIFICATION RESULTS (using PCA components)")
print(f"{'='*50}")
print(f"Training Accuracy: {train_accuracy:.2%}")
print(f"Test Accuracy: {test_accuracy:.2%}")

# Calculate metrics
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

print(f"\nTest Set Performance:")
print(f"  Precision: {precision:.3f}")
print(f"  Recall:    {recall:.3f}")
print(f"  F1 Score:  {f1:.3f}")

print("\nTest Set Classification Report:")
print(classification_report(y_test, y_test_pred, 
                            target_names = ['nontoxic', 'toxic']))
    
print("Test Set Confusion Matrix:")
cm = confusion_matrix(y_test, y_test_pred)

# Calculate percentages
total = cm.sum()
cm_pct = (cm / total * 100)

print(f"                  Predicted")
print(f"               nontoxic        toxic")
print(f"Actual nontoxic     {cm[0,0]:3d}        {cm[0,1]:3d}")
print(f"                  ({cm_pct[0,0]:5.1f}%)    ({cm_pct[0,1]:5.1f}%)")
print(f"            toxic   {cm[1,0]:3d}        {cm[1,1]:3d}")
print(f"                  ({cm_pct[1,0]:5.1f}%)    ({cm_pct[1,1]:5.1f}%)")

# ==================== SAVE METRICS TO CSV ====================

# Save test set performance metrics
test_metrics = pl.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1 Score', 'Test Accuracy', 'Training Accuracy'],
    'Value': [precision, recall, f1, test_accuracy, train_accuracy]
})
test_metrics.write_csv(os.path.join(output_dir, "test_performance_metrics.csv"))
print(f"Saved: {os.path.join(output_dir, 'test_performance_metrics.csv')}")

# Save classification report as CSV
report_dict = classification_report(y_test, y_test_pred, 
                                   target_names=['nontoxic', 'toxic'],
                                   output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(os.path.join(output_dir, "classification_report.csv"))
print(f"Saved: {os.path.join(output_dir, 'classification_report.csv')}")

# Save confusion matrix as CSV
cm_csv = pl.DataFrame({
    'Actual': ['nontoxic', 'toxic'],
    'Predicted_nontoxic': [cm[0, 0], cm[1, 0]],
    'Predicted_toxic': [cm[0, 1], cm[1, 1]]
})
cm_csv.write_csv(os.path.join(output_dir, "confusion_matrix.csv"))
print(f"Saved: {os.path.join(output_dir, 'confusion_matrix.csv')}")
    
# =================create confusion matrix visualization==========================
cm_df = pl.DataFrame({
    'actual': ['nontoxic', 'nontoxic', 'toxic', 'toxic'],
    'predicted': ['nontoxic', 'toxic', 'nontoxic', 'toxic'],
    'count': [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]],
    'percentage': [cm_pct[0, 0], cm_pct[0, 1], cm_pct[1, 0], cm_pct[1, 1]]
})

# Create separate labels for count and percentage
cm_df = cm_df.with_columns([
    pl.col('count').cast(pl.Utf8).alias('count_label'),
    pl.concat_str([
        pl.lit('('),
        pl.col('percentage').round(1).cast(pl.Utf8),
        pl.lit('%)')
    ]).alias('pct_label')
])
    
cm_plot = (
    pln.ggplot(cm_df, pln.aes(x = 'predicted', y = 'actual', fill = 'count'))
    + pln.geom_tile(color = 'white', size = 1.5)
    + pln.geom_text(pln.aes(label = 'count_label'), size = 20, color = 'white')
    + pln.geom_text(pln.aes(label = 'pct_label'), size = 12, color = 'white', nudge_y = -0.15)
    + pln.scale_fill_gradient(low = TOX_CM_LOW, high = TOX_CM_HIGH)
    + pln.scale_x_discrete(limits = ['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits = ['nontoxic', 'toxic'])
    + pln.labs(
        x='Predicted',
        y='Actual',
        fill='Count'
    )
    + pln.theme_minimal()
    + pln.theme(
        figure_size = (5, 3.5)
    )
)

cm_plot.save(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'confusion_matrix.png')}")


# ==================== PREDICT FULL DATASET ====================
# Add this section after the existing confusion matrix visualization
# and before the "ALL OUTPUTS SAVED" block

print(f"\n{'='*60}")
print("FULL DATASET PREDICTION")
print(f"{'='*60}")

# PCA transform the full dataset using the PCA fitted on balanced training data
# We need to refit PCA on balanced data first (reuse the same pipeline)
pca_model = PCA(n_components=n_components)
pca_model.fit(features_balanced)  # fit on balanced training features

X_full_pca = pca_model.transform(features)  # transform ALL samples
y_full = embed_df['label'].to_numpy()

# Refit SVM with probability support on balanced PCA data
X_train_pca = pca_model.transform(features_balanced)
y_train_bal = embed_df_balanced['label'].to_numpy()

clf_proba = SVC(kernel='rbf', random_state=seed, probability=True)
clf_proba.fit(X_train_pca, y_train_bal)

# Predict on full dataset with probabilities
toxic_threshold = 0.83
y_full_proba = clf_proba.predict_proba(X_full_pca)[:, 1]  # P(toxic)
y_full_pred = (y_full_proba >= toxic_threshold).astype(int)

# Add predictions and probabilities to data
full_predictions = embed_df.select(['ID', 'label']).with_columns([
    pl.Series('predicted_label', y_full_pred),
    pl.Series('toxic_probability', y_full_proba),
    pl.when(pl.Series('predicted_label', y_full_pred) == 1)
      .then(pl.lit('toxic'))
      .otherwise(pl.lit('nontoxic'))
      .alias('predicted_class'),
    pl.when(pl.col('label') == 1)
      .then(pl.lit('toxic'))
      .otherwise(pl.lit('nontoxic'))
      .alias('actual_class')
])
# ==================== THRESHOLD ANALYSIS ====================
# Add after the full dataset prediction section (after y_full_proba is computed)

print(f"\n{'='*60}")
print("THRESHOLD ANALYSIS")
print(f"{'='*60}")

from sklearn.metrics import precision_recall_curve

# --- 1. Probability Distribution by Actual Class ---
prob_df = pl.DataFrame({
    'toxic_probability': y_full_proba,
    'Actual': ['toxic' if y == 1 else 'nontoxic' for y in y_full]
})

prob_density_plot = (
    pln.ggplot(prob_df, pln.aes(x='toxic_probability', fill='Actual'))
    + pln.geom_histogram(bins=50, alpha=0.6, position='identity')
    + pln.scale_fill_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.geom_vline(xintercept=0.5, linetype='dashed', color='black', alpha=0.5)
    + pln.labs(
        title='Predicted Toxic Probability by Actual Class',
        x='P(toxic)',
        y='Count',
        fill='Actual Class'
    )
    + pln.theme_bw()
    + pln.theme(figure_size=(7, 4))
)
prob_density_plot.save(os.path.join(output_dir, "probability_distribution.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'probability_distribution.png')}")

# --- 2. Precision, Recall, F1 vs Threshold ---
thresholds_range = np.arange(0.05, 1.0, 0.01)

precisions_t = []
recalls_t = []
f1s_t = []

for t in thresholds_range:
    y_pred_t = (y_full_proba >= t).astype(int)
    p = precision_score(y_full, y_pred_t, zero_division=0)
    r = recall_score(y_full, y_pred_t, zero_division=0)
    f = f1_score(y_full, y_pred_t, zero_division=0)
    precisions_t.append(p)
    recalls_t.append(r)
    f1s_t.append(f)

threshold_df = pl.DataFrame({
    'Threshold': np.tile(thresholds_range, 3),
    'Score': precisions_t + recalls_t + f1s_t,
    'Metric': ['Precision'] * len(thresholds_range) + ['Recall'] * len(thresholds_range) + ['F1'] * len(thresholds_range)
})

# Find optimal threshold (max F1)
best_idx = np.argmax(f1s_t)
best_threshold = thresholds_range[best_idx]
best_f1_val = f1s_t[best_idx]
print(f"\nOptimal threshold (max F1): {best_threshold:.2f} (F1 = {best_f1_val:.3f})")
print(f"  At this threshold -> Precision: {precisions_t[best_idx]:.3f}, Recall: {recalls_t[best_idx]:.3f}")

threshold_plot = (
    pln.ggplot(threshold_df, pln.aes(x='Threshold', y='Score', color='Metric'))
    + pln.geom_line(size=1)
    + pln.geom_vline(xintercept=best_threshold, linetype='dashed', color='black', alpha=0.7)
    + pln.annotate('text', x=best_threshold + 0.03, y=0.95, 
                   label=f'Best F1={best_f1_val:.2f}\n(t={best_threshold:.2f})',
                   size=8, ha='left')
    + pln.scale_color_manual(values={'Precision': TOX_CM_HIGH, 'Recall': TOX_CM_LOW, 'F1': NAT_CM_LOW})
    + pln.labs(
        title='Precision / Recall / F1 vs Classification Threshold',
        x='Threshold',
        y='Score'
    )
    + pln.theme_bw()
    + pln.theme(figure_size=(7, 4))
    + pln.ylim(0, 1)
)
threshold_plot.save(os.path.join(output_dir, "threshold_analysis.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'threshold_analysis.png')}")

# --- 3. Precision-Recall Curve (sklearn) ---
sk_precision, sk_recall, sk_thresholds = precision_recall_curve(y_full, y_full_proba)

pr_curve_df = pl.DataFrame({
    'Recall': sk_recall[:-1],
    'Precision': sk_precision[:-1],
    'Threshold': sk_thresholds
})

pr_curve_plot = (
    pln.ggplot(pr_curve_df, pln.aes(x='Recall', y='Precision', color='Threshold'))
    + pln.geom_line(size=1.2)
    + pln.scale_color_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH)
    + pln.labs(
        title='Precision-Recall Curve (Full Dataset)',
        x='Recall',
        y='Precision',
        color='Threshold'
    )
    + pln.theme_bw()
    + pln.theme(figure_size=(6, 5))
)
pr_curve_plot.save(os.path.join(output_dir, "precision_recall_curve.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'precision_recall_curve.png')}")

# Save predictions
full_predictions.write_csv(os.path.join(output_dir, "full_dataset_predictions.csv"))
print(f"Saved: {os.path.join(output_dir, 'full_dataset_predictions.csv')}")

# Full dataset metrics
full_acc = accuracy_score(y_full, y_full_pred)
full_prec = precision_score(y_full, y_full_pred)
full_rec = recall_score(y_full, y_full_pred)
full_f1 = f1_score(y_full, y_full_pred)

print(f"\nFull Dataset Performance (threshold={toxic_threshold}):")
print(f"  Accuracy:  {full_acc:.2%}")
print(f"  Precision: {full_prec:.3f}")
print(f"  Recall:    {full_rec:.3f}")
print(f"  F1 Score:  {full_f1:.3f}")
print(f"\nClassification Report (Full Dataset):")
print(classification_report(y_full, y_full_pred, target_names=['nontoxic', 'toxic']))

cm_full = confusion_matrix(y_full, y_full_pred)

# ==================== RANDOM BASELINE (Full Dataset) ====================

print(f"\n{'-'*60}")
print("Random Baseline (guessing based on class distribution)...")
print(f"{'-'*60}")

# Class prevalence from full dataset
toxic_prevalence = np.mean(y_full == 1)
print(f"  Toxic prevalence: {toxic_prevalence:.3f}")

# Random guessing: predict toxic with probability = prevalence
rng = np.random.RandomState(seed)
y_random_pred = rng.binomial(1, toxic_prevalence, size=len(y_full))

random_acc = accuracy_score(y_full, y_random_pred)
random_prec = precision_score(y_full, y_random_pred, zero_division=0)
random_rec = recall_score(y_full, y_random_pred)
random_f1 = f1_score(y_full, y_random_pred)

print(f"  Accuracy:  {random_acc:.2%}")
print(f"  Precision: {random_prec:.3f}")
print(f"  Recall:    {random_rec:.3f}")
print(f"  F1 Score:  {random_f1:.3f}")
print(f"\nClassification Report (Random Baseline):")
print(classification_report(y_full, y_random_pred, 
                            target_names=['nontoxic', 'toxic'], zero_division=0))

cm_random = confusion_matrix(y_full, y_random_pred)

# ==================== TRIPLE CONFUSION MATRIX VISUALIZATION ====================

# Build combined dataframe for all three matrices
confusion_matrices_all = {
    'Full Dataset': cm_full,
    'Random Baseline': cm_random
}

cm_all_data = []
for matrix_name, cm_mat in confusion_matrices_all.items():
    total = cm_mat.sum()
    cm_pct_mat = cm_mat / total * 100
    cm_all_data.extend([
        {'Source': matrix_name, 'actual': 'nontoxic', 'predicted': 'nontoxic',
         'count': int(cm_mat[0, 0]), 'percentage': cm_pct_mat[0, 0]},
        {'Source': matrix_name, 'actual': 'nontoxic', 'predicted': 'toxic',
         'count': int(cm_mat[0, 1]), 'percentage': cm_pct_mat[0, 1]},
        {'Source': matrix_name, 'actual': 'toxic', 'predicted': 'nontoxic',
         'count': int(cm_mat[1, 0]), 'percentage': cm_pct_mat[1, 0]},
        {'Source': matrix_name, 'actual': 'toxic', 'predicted': 'toxic',
         'count': int(cm_mat[1, 1]), 'percentage': cm_pct_mat[1, 1]},
    ])

cm_all_df = pl.DataFrame(cm_all_data)

# Create labels
cm_all_df = cm_all_df.with_columns([
    pl.col('count').cast(pl.Utf8).alias('count_label'),
    pl.concat_str([
        pl.lit('('),
        pl.col('percentage').round(1).cast(pl.Utf8),
        pl.lit('%)')
    ]).alias('pct_label')
])

# Set facet order
cm_all_df = cm_all_df.with_columns(
    pl.col('Source').cast(pl.Categorical)
)

cm_triple_plot = (
    pln.ggplot(cm_all_df, pln.aes(x='predicted', y='actual', fill='count'))
    + pln.geom_tile(color='white', size=1.5)
    + pln.geom_text(pln.aes(label='count_label'), size=14, color='white')
    + pln.geom_text(pln.aes(label='pct_label'), size=9, color='white', nudge_y=-0.15)
    + pln.facet_wrap('~Source', ncol=2)
    + pln.scale_fill_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH)
    + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(x='Predicted', y='Actual', fill='Count')
    + pln.theme_minimal()
    + pln.theme(
        figure_size=(9, 4),
        strip_text=pln.element_text(size=11, weight='bold')
    )
)
cm_triple_plot.save(os.path.join(output_dir, "confusion_matrices_comparison.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'confusion_matrices_comparison.png')}")

# Save full dataset metrics
full_metrics = pl.DataFrame({
    'Source': ['Test Set', 'Full Dataset', 'Random Baseline'],
    'Accuracy': [test_accuracy, full_acc, random_acc],
    'Precision': [precision, full_prec, random_prec],
    'Recall': [recall, full_rec, random_rec],
    'F1': [f1, full_f1, random_f1]
})
full_metrics.write_csv(os.path.join(output_dir, "full_dataset_metrics_comparison.csv"))
print(f"Saved: {os.path.join(output_dir, 'full_dataset_metrics_comparison.csv')}")