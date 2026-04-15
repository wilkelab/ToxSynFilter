import os
import random

import numpy as np
import pandas as pd
import polars as pl
import torch

import plotnine as pln
from tqdm import tqdm

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    make_scorer
)

import xgboost as xgb

from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

torch.cuda.empty_cache()

# ==================== SETUP ====================

embedding_dir = "outputs"
output_dir = "outputs_CV_NatOnly"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

seed = 1282026
toxic_threshold = 0.85  # probability threshold for classifying as toxic

np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'Device: {device}')

# ==================== LOAD DATA & CREATE LABELS ====================

data_complete = pl.read_csv("data/Round1AcrToxData.csv")

density_plot = (
    pln.ggplot(data_complete, pln.aes(x='log2FoldChange'))
    + pln.geom_density()
    + pln.geom_vline(xintercept=-1, linetype='dashed', color='red', alpha=0.7)
    + pln.theme_bw()
)
density_plot.save(os.path.join(output_dir, "density_plot.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'density_plot.png')}")

data_complete = data_complete.with_columns(
    pl.when(
        (pl.col("padj") < 0.05) & (pl.col("log2FoldChange") < -1)
    )
    .then(pl.lit(1))
    .otherwise(pl.lit(0))
    .alias('label')
)

# ==================== EXTRACT EMBEDDINGS ====================

toxEmbeddingsSaved = os.path.join(embedding_dir, "embeddings.csv")

if os.path.exists(toxEmbeddingsSaved):
    print(f"\nFound existing embeddings at {toxEmbeddingsSaved}, loading...")
    embed_df = pl.read_csv(toxEmbeddingsSaved)
else:
    print(f"\nExtracting embeddings...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
    model.eval()

    mean_representations = {}
    with torch.no_grad():
        for seq_id, sequence in tqdm(
            data_complete.select(["ID", "Protein_Sequence"]).iter_rows(),
            desc="Processing sequences",
            leave=False,
            total=len(data_complete),
        ):
            tokens = tokenizer([sequence], padding=False, truncation=False, return_tensors='pt')
            tokens = tokens['input_ids'].to(device)
            output = model(sequence_tokens=tokens)
            embeddings = output.embeddings[0]
            representations = embeddings[1:-1, :].detach().cpu()
            mean_representations[seq_id] = representations.mean(dim=0)

    embed = pl.DataFrame(mean_representations).transpose(include_header=True, header_name='ID')
    embed_df = data_complete.join(embed, on='ID')
    embed_df.write_csv(toxEmbeddingsSaved)
    print(f"Saved embeddings to {toxEmbeddingsSaved}")

# --- Exclude T0, mpnn, and F-followed-by-number (NaturalOnly filter) ---
embed_df = embed_df.filter(
    ~pl.col("ID").str.starts_with("T0") &
    ~pl.col("ID").str.contains("mpnn") &
    ~pl.col("ID").str.contains(r"^F\d")
)
print(f"\nSequences after filtering: {len(embed_df)}")

# ==================== PCA (on full filtered data for visualization only) ====================

feature_cols = [f'column_{str(i)}' for i in range(960)]
features = embed_df.select(pl.col(feature_cols))

n_components = 20
X_pca_full = PCA(n_components=n_components).fit_transform(features)

pca_df = pl.DataFrame({
    'PC1': X_pca_full[:, 0],
    'PC2': X_pca_full[:, 1],
    'label': embed_df['label']
}).with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
)

pca_plot = (
    pln.ggplot(pca_df.sort('Toxicity'), pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.labs(title='PCA: Unbalanced Dataset')
    + pln.scale_color_manual(values={'toxic': '#F8766D', 'nontoxic': '#00BFC4'})
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot.save(os.path.join(output_dir, "pca_unbalanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_unbalanced.png')}")

# ==================== TRAIN-TEST SPLIT (before balancing) ====================

print(f"\n{'='*60}")
print("TRAIN-TEST SPLIT (BEFORE BALANCING)")
print(f"{'='*60}")

X_all = features.to_numpy()
y_all = embed_df['label'].to_numpy()

X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
)

print(f"\nTotal samples: {len(X_all)}")
print(f"Training samples (pre-balance): {len(X_train_raw)}")
print(f"Test samples: {len(X_test_raw)}")

# ==================== BALANCE TRAINING SET ONLY ====================

print(f"\n{'='*60}")
print("DOWNSAMPLING NONTOXIC CLASS (TRAINING SET ONLY)")
print(f"{'='*60}")

train_toxic_mask = y_train_raw == 1
train_nontoxic_mask = y_train_raw == 0

X_train_toxic = X_train_raw[train_toxic_mask]
X_train_nontoxic = X_train_raw[train_nontoxic_mask]
y_train_toxic = y_train_raw[train_toxic_mask]
y_train_nontoxic = y_train_raw[train_nontoxic_mask]

n_toxic = len(X_train_toxic)
n_nontoxic = len(X_train_nontoxic)

print(f"\nToxic samples: {n_toxic}")
print(f"Nontoxic samples: {n_nontoxic}")
print(f"Imbalance ratio: {n_nontoxic/n_toxic:.2f}:1")

n_clusters = n_toxic
print(f"\nDownsampling using K-means clustering into {n_clusters} groups...")
kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
cluster_labels = kmeans.fit_predict(X_train_nontoxic)

selected_indices = []
for cluster_id in range(n_clusters):
    cluster_mask = cluster_labels == cluster_id
    cluster_indices = np.where(cluster_mask)[0]
    if len(cluster_indices) > 0:
        cluster_features = X_train_nontoxic[cluster_indices]
        centroid = kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(cluster_features - centroid, axis=1)
        closest_idx = cluster_indices[np.argmin(distances)]
        selected_indices.append(closest_idx)

X_train_balanced = np.vstack([X_train_toxic, X_train_nontoxic[selected_indices]])
y_train_balanced = np.concatenate([y_train_toxic, y_train_nontoxic[selected_indices]])

print(f"\nBalanced training set:")
unique, counts = np.unique(y_train_balanced, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {'toxic' if u == 1 else 'nontoxic'}: {c}")

# ==================== PCA: fit on balanced training set only ====================

print(f"\n{'='*60}")
print("PCA (fit on balanced training set, transform both)")
print(f"{'='*60}")

pca = PCA(n_components=n_components)
X_train = pca.fit_transform(X_train_balanced)
X_test = pca.transform(X_test_raw)
y_train = y_train_balanced

print(f"Training samples (balanced): {len(X_train)}")
print(f"Test samples: {len(X_test)}")

pca_df_balanced = pl.DataFrame({
    'PC1': X_train[:, 0],
    'PC2': X_train[:, 1],
    'label': y_train.tolist()
}).with_columns(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('toxic'))
    .otherwise(pl.lit('nontoxic'))
    .alias('Toxicity')
)

pca_plot_balanced = (
    pln.ggplot(pca_df_balanced.sort('Toxicity'), pln.aes(x='PC1', y='PC2', color='Toxicity'))
    + pln.geom_point(size=1.5, alpha=.7)
    + pln.scale_color_manual(values={'toxic': '#F8766D', 'nontoxic': '#00BFC4'})
    + pln.labs(title='PCA: Balanced Training Set')
    + pln.theme_bw()
    + pln.theme(figure_size=(5, 3.5))
)
pca_plot_balanced.save(os.path.join(output_dir, "pca_balanced.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'pca_balanced.png')}")

# ==================== K-FOLD CROSS-VALIDATION ====================

print(f"\n{'='*60}")
print("K-FOLD CROSS-VALIDATION FOR MODEL SELECTION")
print(f"{'='*60}")

k_folds = 5
print(f"\nUsing {k_folds}-fold stratified cross-validation on balanced training set")

scoring = {
    'precision': make_scorer(precision_score),
    'recall': make_scorer(recall_score),
    'f1': make_scorer(f1_score),
    'accuracy': make_scorer(accuracy_score),
    'mcc': make_scorer(matthews_corrcoef)
}

classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=seed),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=seed, eval_metric='logloss'),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=seed),
    'SVM': SVC(kernel='rbf', random_state=seed, probability=True)
}

cv_results = []

for name, clf in classifiers.items():
    print(f"\n{'-'*60}")
    print(f"Cross-validating {name}...")

    cv_scores = cross_validate(
        clf, X_train, y_train,
        cv=StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed),
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )

    results_dict = {
        'Model': name,
        'CV Precision (mean)': cv_scores['test_precision'].mean(),
        'CV Precision (std)': cv_scores['test_precision'].std(),
        'CV Recall (mean)': cv_scores['test_recall'].mean(),
        'CV Recall (std)': cv_scores['test_recall'].std(),
        'CV F1 (mean)': cv_scores['test_f1'].mean(),
        'CV F1 (std)': cv_scores['test_f1'].std(),
        'CV Accuracy (mean)': cv_scores['test_accuracy'].mean(),
        'CV Accuracy (std)': cv_scores['test_accuracy'].std(),
        'CV MCC (mean)': cv_scores['test_mcc'].mean(),
        'CV MCC (std)': cv_scores['test_mcc'].std(),
    }
    cv_results.append(results_dict)

    print(f"  Precision: {results_dict['CV Precision (mean)']:.3f} ± {results_dict['CV Precision (std)']:.3f}")
    print(f"  Recall:    {results_dict['CV Recall (mean)']:.3f} ± {results_dict['CV Recall (std)']:.3f}")
    print(f"  F1 Score:  {results_dict['CV F1 (mean)']:.3f} ± {results_dict['CV F1 (std)']:.3f}")
    print(f"  Accuracy:  {results_dict['CV Accuracy (mean)']:.3f} ± {results_dict['CV Accuracy (std)']:.3f}")
    print(f"  MCC:       {results_dict['CV MCC (mean)']:.3f} ± {results_dict['CV MCC (std)']:.3f}")

cv_results_df = pd.DataFrame(cv_results)
cv_results_sorted = cv_results_df.sort_values('CV F1 (mean)', ascending=False)

cv_results_df.to_csv(os.path.join(output_dir, "cv_results.csv"), index=False)
print(f"\nSaved: {os.path.join(output_dir, 'cv_results.csv')}")

print(f"\n{'='*60}")
print("CROSS-VALIDATION SUMMARY (sorted by F1)")
print(f"{'='*60}")
print(cv_results_sorted.to_string(index=False))

# ==================== EVALUATE ALL MODELS ON TEST SET ====================

print(f"\n{'='*60}")
print(f"ALL MODELS - TEST SET PERFORMANCE (threshold=0.5, matching CV)")
print(f"{'='*60}")

test_results = []
confusion_matrices = {}

for name, clf in classifiers.items():
    print(f"\nEvaluating {name}...")

    clf.fit(X_train, y_train)

    # use default 0.5 threshold to match what CV measured
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)
    y_test_proba = clf.predict_proba(X_test)[:, 1]  # kept for downstream use

    train_acc  = accuracy_score(y_train, y_train_pred)
    test_acc   = accuracy_score(y_test, y_test_pred)
    test_f1    = f1_score(y_test, y_test_pred, zero_division=0)
    test_prec  = precision_score(y_test, y_test_pred, zero_division=0)
    test_rec   = recall_score(y_test, y_test_pred, zero_division=0)
    test_mcc   = matthews_corrcoef(y_test, y_test_pred)

    cm = confusion_matrix(y_test, y_test_pred)
    confusion_matrices[name] = cm

    test_results.append({
        'Model': name,
        'Train Accuracy': train_acc,
        'Test Accuracy': test_acc,
        'Test Precision': test_prec,
        'Test Recall': test_rec,
        'Test F1': test_f1,
        'Test MCC': test_mcc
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

toxic_prevalence = np.mean(y_all == 1)
rng = np.random.RandomState(seed)
y_random_pred = rng.binomial(1, toxic_prevalence, size=len(y_test))

cm_random = confusion_matrix(y_test, y_random_pred)
confusion_matrices['Random Baseline'] = cm_random

test_results.append({
    'Model': 'Random Baseline',
    'Train Accuracy': np.nan,
    'Test Accuracy': accuracy_score(y_test, y_random_pred),
    'Test Precision': precision_score(y_test, y_random_pred, zero_division=0),
    'Test Recall': recall_score(y_test, y_random_pred, zero_division=0),
    'Test F1': f1_score(y_test, y_random_pred, zero_division=0),
    'Test MCC': matthews_corrcoef(y_test, y_random_pred)
})

test_results_df = pd.DataFrame(test_results)
test_results_sorted = test_results_df.sort_values('Test F1', ascending=False)

test_results_df.to_csv(os.path.join(output_dir, "test_results.csv"), index=False)
print(f"Saved: {os.path.join(output_dir, 'test_results.csv')}")

print(f"\n{'='*60}")
print("TEST SET SUMMARY (sorted by F1)")
print(f"{'='*60}")
print(test_results_sorted.to_string(index=False))

best_model_name = cv_results_sorted.iloc[0]['Model']
best_test_row = test_results_df[test_results_df['Model'] == best_model_name].iloc[0]

print(f"\n{'='*60}")
print(f"RECOMMENDED MODEL (best CV F1): {best_model_name}")
print(f"{'='*60}")
print(f"  Test Precision: {best_test_row['Test Precision']:.3f}")
print(f"  Test Recall:    {best_test_row['Test Recall']:.3f}")
print(f"  Test F1:        {best_test_row['Test F1']:.3f}")
print(f"  Test MCC:       {best_test_row['Test MCC']:.3f}")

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
    + pln.labs(title=f'{k_folds}-Fold CV: Model Comparison', x='Model', y='Score', fill='Metric')
    + pln.theme_minimal()
    + pln.theme(figure_size=(10, 6), axis_text_x=pln.element_text(rotation=45, ha='right'))
    + pln.ylim(0, 1)
)
cv_comparison_plot.save(os.path.join(output_dir, "cv_model_comparison.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'cv_model_comparison.png')}")

# Confusion matrices (faceted)
cm_data = []
for model_name, cm in confusion_matrices.items():
    cm_data.extend([
        {'Model': model_name, 'Actual': 'nontoxic', 'Predicted': 'nontoxic', 'Count': int(cm[0, 0])},
        {'Model': model_name, 'Actual': 'nontoxic', 'Predicted': 'toxic',    'Count': int(cm[0, 1])},
        {'Model': model_name, 'Actual': 'toxic',    'Predicted': 'nontoxic', 'Count': int(cm[1, 0])},
        {'Model': model_name, 'Actual': 'toxic',    'Predicted': 'toxic',    'Count': int(cm[1, 1])}
    ])

cm_all_df = pl.DataFrame(cm_data)

cm_comparison_plot = (
    pln.ggplot(cm_all_df, pln.aes(x='Predicted', y='Actual', fill='Count'))
    + pln.geom_tile(color='white', size=1)
    + pln.geom_text(pln.aes(label='Count'), size=10, color='white')
    + pln.facet_wrap('~Model', ncol=3)
    + pln.scale_fill_gradient(low='#3498db', high='#e74c3c', limits=(0, None))
    + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(title=f'Confusion Matrices: Test Set (threshold={toxic_threshold})', x='Predicted', y='Actual', fill='Count')
    + pln.theme_minimal()
    + pln.theme(figure_size=(12, 8), strip_text=pln.element_text(size=10, weight='bold'))
)
cm_comparison_plot.save(os.path.join(output_dir, "confusion_matrices_all.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'confusion_matrices_all.png')}")

# CV vs Test comparison
comparison_data = []
for _, cv_row in cv_results_df.iterrows():
    model_name = cv_row['Model']
    test_row = test_results_df[test_results_df['Model'] == model_name].iloc[0]
    comparison_data.extend([
        {'Model': model_name, 'Dataset': 'CV',   'Metric': 'Precision', 'Score': cv_row['CV Precision (mean)']},
        {'Model': model_name, 'Dataset': 'Test', 'Metric': 'Precision', 'Score': test_row['Test Precision']},
        {'Model': model_name, 'Dataset': 'CV',   'Metric': 'Recall',    'Score': cv_row['CV Recall (mean)']},
        {'Model': model_name, 'Dataset': 'Test', 'Metric': 'Recall',    'Score': test_row['Test Recall']},
        {'Model': model_name, 'Dataset': 'CV',   'Metric': 'F1',        'Score': cv_row['CV F1 (mean)']},
        {'Model': model_name, 'Dataset': 'Test', 'Metric': 'F1',        'Score': test_row['Test F1']},
    ])

cv_vs_test_plot = (
    pln.ggplot(pl.DataFrame(comparison_data), pln.aes(x='Model', y='Score', fill='Dataset'))
    + pln.geom_bar(stat='identity', position='dodge')
    + pln.facet_wrap('~Metric', ncol=3)
    + pln.scale_fill_manual(values={'CV': '#3498db', 'Test': '#e74c3c'})
    + pln.labs(title=f'CV vs Test Performance (threshold={toxic_threshold})', x='Model', y='Score', fill='Dataset')
    + pln.theme_minimal()
    + pln.theme(figure_size=(12, 5), axis_text_x=pln.element_text(rotation=45, ha='right'),
                strip_text=pln.element_text(size=10, weight='bold'))
    + pln.ylim(0, 1)
)
cv_vs_test_plot.save(os.path.join(output_dir, "cv_vs_test.png"), dpi=300)
print(f"Saved: {os.path.join(output_dir, 'cv_vs_test.png')}")

print(f"\n{'='*60}")
print("ALL OUTPUTS SAVED SUCCESSFULLY")
print(f"{'='*60}")
print(f"Output directory: {output_dir}")
print("Files saved:")
print("  - density_plot.png")
print("  - pca_unbalanced.png")
print("  - pca_balanced.png")
print("  - cv_model_comparison.png")
print("  - confusion_matrices_all.png")
print("  - cv_vs_test.png")
print("  - cv_results.csv")
print("  - test_results.csv")
print(f"\nRecommended model (best CV F1): {best_model_name}")
print(f"  Test Precision: {best_test_row['Test Precision']:.3f}")
print(f"  Test Recall:    {best_test_row['Test Recall']:.3f}")
print(f"  Test F1:        {best_test_row['Test F1']:.3f}")
print(f"  Test MCC:       {best_test_row['Test MCC']:.3f}")
