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
embedding_dir = "outputs"
output_dir = "outputs_NatTrainOnly"

models_dir = os.path.join("..", "models")
os.makedirs(models_dir, exist_ok=True)
# Name encodes: model type, kernel, PCA dims, balancing method, training set
model_output_path = os.path.join(models_dir, "svm_pca20_Round1_Nat_only_ToxFilter.pkl")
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
toxEmbeddingsSaved = os.path.join(embedding_dir, "embeddings.csv")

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
    
# --- Exclude T0 rows and any IDs containing "mpnn" ---
embed_df = embed_df.filter(
    ~pl.col("ID").str.starts_with("T0") &
    ~pl.col("ID").str.contains("mpnn") &
    ~pl.col("ID").str.contains(r"^F\d") #anything that starts with F with a number
)
    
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

# ==================== Train-test split (before balancing) ====================

print(f"\nOriginal class distribution:")
print(embed_df['label'].value_counts())

features_np = features.to_numpy()
labels = embed_df['label'].to_numpy()

# Split on raw features so test set is never touched during balancing or PCA fitting
X_train_raw, X_test_raw, y_train_raw, y_test_raw, idx_train, idx_test = train_test_split(
    features_np, labels, range(len(embed_df)),
    test_size=0.2, random_state=seed, stratify=labels
)

print(f"\nTraining samples (pre-balance): {len(X_train_raw)}")
print(f"Test samples: {len(X_test_raw)}")

# ==================== Downsample Nontoxic Class on TRAINING SET ONLY ====================

print(f"\n{'='*60}")
print("DOWNSAMPLING NONTOXIC CLASS (training set only)")
print(f"{'='*60}")

train_toxic_mask = y_train_raw == 1
train_nontoxic_mask = y_train_raw == 0

toxic_features_train = X_train_raw[train_toxic_mask]
nontoxic_features_train = X_train_raw[train_nontoxic_mask]

n_toxic = train_toxic_mask.sum()
n_nontoxic = train_nontoxic_mask.sum()

print(f"\nToxic samples: {n_toxic}")
print(f"Nontoxic samples: {n_nontoxic}")
print(f"Imbalance ratio: {n_nontoxic/n_toxic:.2f}:1")

n_clusters = n_toxic
print(f"\nDownsampling using K-means clustering into {n_clusters} groups...")

kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
cluster_labels = kmeans.fit_predict(nontoxic_features_train)

selected_indices = []
for cluster_id in range(n_clusters):
    cluster_mask = cluster_labels == cluster_id
    cluster_indices = np.where(cluster_mask)[0]
    if len(cluster_indices) > 0:
        cluster_features = nontoxic_features_train[cluster_indices]
        centroid = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(cluster_features - centroid, axis=1)
        closest_idx = cluster_indices[np.argmin(distances)]
        selected_indices.append(closest_idx)

features_balanced = np.vstack([
    toxic_features_train,
    nontoxic_features_train[selected_indices]
])
y_balanced = np.concatenate([
    y_train_raw[train_toxic_mask],
    y_train_raw[train_nontoxic_mask][selected_indices]
])

print(f"\nDownsampled training class distribution:")
unique, counts = np.unique(y_balanced, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {'toxic' if u == 1 else 'nontoxic'}: {c}")
print(f" Downsampling complete: {n_nontoxic} → {len(selected_indices)} nontoxic, {n_toxic} toxic kept")

# ==================== PCA: fit on balanced training set only ====================

print(f"\nFitting PCA on balanced training set...")
pca_balanced = PCA(n_components=n_components)
X_train = pca_balanced.fit_transform(features_balanced)
X_test = pca_balanced.transform(X_test_raw)   # transform only — never fit on test data

y_train = y_balanced
y_test = y_test_raw

# ==================== Visualize Balanced Training PCA ====================

pca_df_balanced = pl.DataFrame({
    'PC1': X_train[:, 0],
    'PC2': X_train[:, 1],
    'label': y_train.tolist()
})
pca_df_balanced = pca_df_balanced.with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
)
pca_df_balanced_sorted = pca_df_balanced.sort('Toxicity')

pca_plot_balanced = (
    pln.ggplot(pca_df_balanced_sorted, pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
    + pln.labs(title='PCA: Balanced Training Set')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot_balanced.save(os.path.join(output_dir, "pca_balanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_balanced.png')}")

# ======== Use SVM Classifier (was best-performing in multi-model analysis) ============
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# train SVM
print(f"\nTraining classifier on {n_components} principal components...")
clf = SVC(kernel='rbf', random_state=seed, probability=True)
clf.fit(X_train, y_train)

# save model
with open(model_output_path, 'wb') as f:
    pickle.dump({'pca': pca_balanced, 'clf': clf}, f)
print(f"Saved model to {model_output_path}")

# load model from pkl for predictions
with open(model_output_path, 'rb') as f:
    saved_model = pickle.load(f)
pca_loaded = saved_model['pca']
clf_loaded = saved_model['clf']
print(f"Loaded model from {model_output_path}")

# re-transform through loaded PCA to verify the full saved pipeline
X_train_loaded = pca_loaded.transform(features_balanced)
X_test_loaded = pca_loaded.transform(X_test_raw)

# make predictions
y_train_pred = clf_loaded.predict(X_train_loaded)
y_test_pred = clf_loaded.predict(X_test_loaded)

# probabilities: columns are [P(nontoxic), P(toxic)]
y_test_proba = clf_loaded.predict_proba(X_test_loaded)
y_test_proba_toxic = y_test_proba[:, 1]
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

# Save per-sample test set predictions with probabilities
test_predictions = pl.DataFrame({
    'actual': y_test.tolist(),
    'predicted': y_test_pred.tolist(),
    'prob_nontoxic': y_test_proba[:, 0].tolist(),
    'prob_toxic': y_test_proba[:, 1].tolist(),
})
test_predictions.write_csv(os.path.join(output_dir, "test_predictions_proba.csv"))
print(f"Saved: {os.path.join(output_dir, 'test_predictions_proba.csv')}")
    
    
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
    + pln.geom_text(pln.aes(label = 'count'), size = 20, color = 'white')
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

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*50}")
print(f"Output directory: {output_dir}")
print("Files saved:")
print("  - density_plot.png")
print("  - pca_unbalanced.png")
print("  - pca_balanced.png")
print("  - confusion_matrix.png")
print("  - test_performance_metrics.csv")
print("  - classification_report.csv")
print("  - confusion_matrix.csv")
print("  - test_predictions_proba.csv")
print("  - embeddings.csv (cached for future runs)")
print(f"  - {os.path.basename(model_output_path)} (trained PCA + SVM)")
