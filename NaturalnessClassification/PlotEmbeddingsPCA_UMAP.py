#%%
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

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import plotnine as pln
import plotly.express as px
from tqdm import tqdm

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from umap import UMAP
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

OUT_DIR = "outputs/PCA_UMAP"
os.makedirs(OUT_DIR, exist_ok=True)

seed = 1282026  # Fixed seed for reproducibility, was used for DARPA report
#seed = 2112026  # Fixed seed for reproducibility

model_threshold = 0.5  # Probability threshold for classifying (default would be 0.5)
highlight_dataset = "cdhit90PDB_embeddings"  # <-- dataset to highlight in teal, plotted on top

# Rename dataset labels in UMAP legend. Key = filename stem, value = display name.
# Add an entry for any dataset you want renamed; unlisted datasets keep their filename.
DATASET_LABELS = {
    # "cdhit90PDB_embeddings": "PDB (cd-hit 90%)",
     "30kembeddings":         "Metagenomically mined",
     "merged_BindCraft":      "BindCraft",
     "combined_RFDiffusion3": "RFDiffusion3",
     "combined_boltzgen": "Boltzgen",
     "uniref50_sample_embeddings": "Uniref50 (control)"
}

np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)

#device = 'cpu'
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'Device: {device}')

# Load tokenizer and model
print("\nLoading ESMC model...")
tokenizer = get_esmc_model_tokenizers()
model = ESMC.from_pretrained("esmc_300m").to(torch.float32).to(device)
model.eval()  # Put in evaluation mode

# ==================== LOAD EXTRACTED EMBEDDINGS ====================
embed_dir = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings"
toxEmbeddingsSaved = os.path.join(embed_dir, "embeddingsNaturalness.csv")
embed_df = pl.read_csv(toxEmbeddingsSaved)

# ==================== PCA (on full data for visualization only) ====================

# Select only the embedding columns (960 for the 300M parameter ESMC model)
feature_cols = [f'column_{str(i)}' for i in range(960)]
features = embed_df.select(pl.col(feature_cols))

# Run PCA for visualization (full dataset)
n_components = 20
pca_full = PCA(n_components=n_components)
X_pca_full = pca_full.fit_transform(features)

var = pca_full.explained_variance_ratio_
pc1_lbl = f'PC1 ({var[0]*100:.1f}%)'
pc2_lbl = f'PC2 ({var[1]*100:.1f}%)'
pc3_lbl = f'PC3 ({var[2]*100:.1f}%)'

# ==================== PROJECT ADDITIONAL EMBEDDINGS ONTO EXISTING PCA SPACE ====================

# Scan embeddings folder for CSVs, skipping the base file
skip_files = {"embeddingsNaturalness.csv", "synthetic_pdb_embeddings.csv", "combined_bindcraft.csv", "BC_R1_embeddings.csv"}
skip_prefixes = ("cdhit90",)
#"30kembeddings.csv" put back in if u want
# Seed with the base dataset already projected, split by naturalness label
base_nat_labels = embed_df.select(
    pl.when(pl.col('label') == 1)
    .then(pl.lit('generated'))
    .otherwise(pl.lit('natural'))
    .alias('Dataset')
)['Dataset']

umap_raw = []   # (label_name, raw_features_array) for UMAP at end
umap_ids = []   # sequence IDs matching each row in umap_raw

projected_frames = [pl.DataFrame({
    'PC1': X_pca_full[:, 0],
    'PC2': X_pca_full[:, 1],
    'PC3': X_pca_full[:, 2],
    'Dataset': base_nat_labels,
})]

for fname in sorted(os.listdir(embed_dir)):
    if not fname.endswith('.csv') or fname in skip_files or fname.startswith(skip_prefixes):
        continue

    fpath = os.path.join(embed_dir, fname)
    label_name = os.path.splitext(fname)[0]  # filename without .csv

    print(f"Loading {fname}...")
    df = pl.read_csv(fpath, ignore_errors=True)

    # Only process files that have the embedding columns
    df_clean = df.filter(pl.all_horizontal(pl.col(feature_cols).is_not_null()))
    n_dropped = len(df) - len(df_clean)
    if n_dropped > 0:
        print(f"  Dropped {n_dropped} rows with NaN values")
    feats = df_clean.select(pl.col(feature_cols)).to_numpy()
    # collect IDs for hover labels (use ID col if present, else Name, else index)
    if 'ID' in df_clean.columns:
        ids = df_clean['ID'].to_list()
    elif 'Name' in df_clean.columns:
        ids = df_clean['Name'].to_list()
    else:
        ids = [f"{label_name}_{i}" for i in range(len(df_clean))]
    umap_ids.extend(ids)
    umap_raw.append((label_name, feats))
    projected = pca_full.transform(feats)  # project into pre-existing PCA space

    projected_frames.append(pl.DataFrame({
        'PC1': projected[:, 0],
        'PC2': projected[:, 1],
        'PC3': projected[:, 2],
        'Dataset': [label_name] * len(projected),
    }))
    print(f"  Projected {len(projected)} sequences as '{label_name}'")

if projected_frames:
    all_projected = pl.concat(projected_frames)

    # Additional (non-base) rows — base is now split as 'generated'/'natural'
    base_datasets = {'generated', 'natural'}
    other_rows = all_projected.filter(~pl.col('Dataset').is_in(base_datasets))

    # ---- Naturalness overlay ----
    # Base rows already carry 'generated'/'natural' as Dataset — use directly
    nat_overlay_df = all_projected.sort('Dataset', descending=True)
    (
        pln.ggplot(nat_overlay_df, pln.aes(x='PC1', y='PC2', color='Dataset'))
        + pln.geom_point(size=1.5, alpha=0.7)
        + pln.scale_color_manual(values={'generated': GENERATED, 'natural': NATURAL})
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(x=pc1_lbl, y=pc2_lbl, title='Naturalness + projected datasets')
    ).save(os.path.join(OUT_DIR, "pca_naturalness.png"), dpi=150)

    # ---- Toxicity overlay ----
    tox_labels = pl.concat([
        embed_df.select(
            pl.when(pl.col('toxicity_label') == 1)
            .then(pl.lit('toxic'))
            .otherwise(pl.lit('nontoxic'))
            .alias('Category')
        )['Category'],
        other_rows.select(pl.col('Dataset').alias('Category'))['Category'],
    ])
    tox_overlay_df = all_projected.with_columns(tox_labels.alias('Category')).sort('Category')
    (
        pln.ggplot(tox_overlay_df, pln.aes(x='PC1', y='PC2', color='Category'))
        + pln.geom_point(size=1.5, alpha=0.25)
        + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(x=pc1_lbl, y=pc2_lbl, title='Toxicity + projected datasets')
    ).save(os.path.join(OUT_DIR, "pca_toxicity.png"), dpi=150)

    # reorder so highlight_dataset is drawn last (on top) in teal
    pca_others = all_projected.filter(pl.col('Dataset') != highlight_dataset)
    pca_highlight = all_projected.filter(pl.col('Dataset') == highlight_dataset)
    pca_ordered = pl.concat([pca_others, pca_highlight])

    datasets_ordered = pca_ordered['Dataset'].unique().to_list()
    color_map = {ds: (NATURAL if ds == highlight_dataset else 'gray') for ds in datasets_ordered}

    pca_multi_plot = (
        pln.ggplot(pca_ordered, pln.aes(x='PC1', y='PC2', color='Dataset'))
        + pln.geom_point(size=1.5, alpha=0.25)
        + pln.scale_color_manual(values=color_map)
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(title='Embeddings projected onto PCA space', x=pc1_lbl, y=pc2_lbl)
    )
    pca_multi_plot.save(os.path.join(OUT_DIR, "pca_multi.png"), dpi=150)

    # 3D projection
    df_pd = all_projected.to_pandas()
    datasets = df_pd['Dataset'].unique()
    colors = plt.cm.tab10.colors

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    for i, ds in enumerate(datasets):
        sub = df_pd[df_pd['Dataset'] == ds]
        ax.scatter(sub['PC1'], sub['PC2'], sub['PC3'],
                   label=ds, s=8, alpha=0.6, color=colors[i % len(colors)])
    ax.set_xlabel(pc1_lbl)
    ax.set_ylabel(pc2_lbl)
    ax.set_zlabel(pc3_lbl)
    ax.set_title('Embeddings projected onto PCA space (3D)')
    ax.legend(loc='upper left', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pca_3d.png"), dpi=150)
    plt.show()
else:
    print("No additional embedding files with 960 embedding columns found.")

# ==================== UMAP (additional CSVs only, no Naturalness base data) ====================
#%%
if umap_raw:
    all_feats_umap = np.vstack([f for _, f in umap_raw])
    all_labels_umap = np.concatenate([[name] * len(f) for name, f in umap_raw])

    print(f"\nRunning UMAP on {len(all_feats_umap)} sequences from {len(umap_raw)} dataset(s)...")
    reducer = UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
    umap_emb = reducer.fit_transform(all_feats_umap)

    umap_df = pl.DataFrame({
        'UMAP1': umap_emb[:, 0].tolist(),
        'UMAP2': umap_emb[:, 1].tolist(),
        'Dataset': all_labels_umap.tolist(),
        'ID': umap_ids,
    })

    # Sort largest group first (drawn underneath), smallest last (drawn on top)
    group_sizes = umap_df.group_by('Dataset').agg(pl.len().alias('n'))
    umap_df = (
        umap_df
        .join(group_sizes, on='Dataset')
        .sort('n', descending=True)
        .drop('n')
    )

    # Apply display-name remapping before plotting
    umap_df = umap_df.with_columns(
        pl.col('Dataset').replace(DATASET_LABELS).alias('Dataset')
    )

    # Build a shared color map so static and interactive plots match
    dataset_order = umap_df['Dataset'].unique().sort().to_list()
    palette = plt.cm.tab10.colors
    shared_colors = {ds: '#{:02x}{:02x}{:02x}'.format(
        int(palette[i % len(palette)][0] * 255),
        int(palette[i % len(palette)][1] * 255),
        int(palette[i % len(palette)][2] * 255),
    ) for i, ds in enumerate(dataset_order)}

    (
        pln.ggplot(umap_df, pln.aes(x='UMAP1', y='UMAP2', color='Dataset'))
        + pln.geom_point(size=0.5, alpha=0.7)
        + pln.scale_color_manual(values=shared_colors)
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1}))
        + pln.labs(title='UMAP of additional embedding datasets (excl. Naturalness)')
    ).save(os.path.join(OUT_DIR, "umap_all.png"), dpi=150)

    # Interactive plotly plot — hover to see sequence ID
    umap_pd_interactive = umap_df.to_pandas()
    fig_interactive = px.scatter(
        umap_pd_interactive,
        x='UMAP1', y='UMAP2',
        color='Dataset',
        hover_data={'ID': True, 'Dataset': True, 'UMAP1': False, 'UMAP2': False},
        color_discrete_map=shared_colors,
        title='UMAP (interactive — hover for sequence ID)',
        opacity=0.5,
    )
    fig_interactive.show()
    fig_interactive.write_html(os.path.join(OUT_DIR, "umap_interactive.html"))
else:
    print("No additional CSV files found for UMAP.")


# %%
