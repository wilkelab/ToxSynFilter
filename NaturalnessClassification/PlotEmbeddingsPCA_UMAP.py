#%%
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import plotnine as pln
import plotly.express as px
from sklearn.decomposition import PCA
from umap import UMAP

# ==================== SETUP ====================
RUN_PCA = False  # set True to also produce PCA plots

OUT_DIR = "outputs/PCA_UMAP"
os.makedirs(OUT_DIR, exist_ok=True)

seed = 1282026

DATASET_LABELS = {
    "GSAF_metagenomic":           "Metagenomically mined",
    "GSAF_bindcraft":             "BindCraft",
    "combined_RFDiffusion3":      "RFDiffusion3",
    "combined_boltzgen":          "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50 (control)",
}

np.random.seed(seed)
random.seed(seed)

# ==================== LOAD EMBEDDINGS ====================
embed_dir = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings"
feature_cols = [f'column_{i}' for i in range(960)]

skip_files = {"embeddingsNaturalness.csv", "synthetic_pdb_embeddings.csv", "combined_bindcraft.csv",  "merged_BindCraft.csv", "BC_R1_embeddings.csv", "30kembeddings.csv"}
skip_prefixes = ("cdhit90",)

umap_raw = []
umap_ids = []

if RUN_PCA:
    embed_df = pl.read_csv(os.path.join(embed_dir, "embeddingsNaturalness.csv"))
    features = embed_df.select(pl.col(feature_cols))
    pca_full = PCA(n_components=20)
    X_pca_full = pca_full.fit_transform(features)
    var = pca_full.explained_variance_ratio_
    pc1_lbl = f'PC1 ({var[0]*100:.1f}%)'
    pc2_lbl = f'PC2 ({var[1]*100:.1f}%)'
    pc3_lbl = f'PC3 ({var[2]*100:.1f}%)'
    base_nat_labels = embed_df.select(
        pl.when(pl.col('label') == 1)
        .then(pl.lit('generated'))
        .otherwise(pl.lit('natural'))
        .alias('Dataset')
    )['Dataset']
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
    label_name = os.path.splitext(fname)[0]

    print(f"Loading {fname}...")
    df = pl.read_csv(fpath, ignore_errors=True)

    df_clean = df.filter(pl.all_horizontal(pl.col(feature_cols).is_not_null()))
    n_dropped = len(df) - len(df_clean)
    if n_dropped > 0:
        print(f"  Dropped {n_dropped} rows with NaN values")
    feats = df_clean.select(pl.col(feature_cols)).to_numpy()

    if 'ID' in df_clean.columns:
        ids = df_clean['ID'].to_list()
    elif 'Name' in df_clean.columns:
        ids = df_clean['Name'].to_list()
    else:
        ids = [f"{label_name}_{i}" for i in range(len(df_clean))]
    umap_ids.extend(ids)
    umap_raw.append((label_name, feats))

    if RUN_PCA:
        projected = pca_full.transform(feats)
        projected_frames.append(pl.DataFrame({
            'PC1': projected[:, 0],
            'PC2': projected[:, 1],
            'PC3': projected[:, 2],
            'Dataset': [label_name] * len(projected),
        }))

    print(f"  Loaded {len(feats)} sequences as '{label_name}'")

# ==================== PCA (optional) ====================
if RUN_PCA and projected_frames:
    all_projected = pl.concat(projected_frames)
    base_datasets = {'generated', 'natural'}
    other_rows = all_projected.filter(~pl.col('Dataset').is_in(base_datasets))

    (
        pln.ggplot(all_projected.sort('Dataset', descending=True), pln.aes(x='PC1', y='PC2', color='Dataset'))
        + pln.geom_point(size=1.5, alpha=0.7)
        + pln.scale_color_manual(values={'generated': GENERATED, 'natural': NATURAL})
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(x=pc1_lbl, y=pc2_lbl, title='Naturalness + projected datasets')
    ).save(os.path.join(OUT_DIR, "pca_naturalness.png"), dpi=150)

    tox_labels = pl.concat([
        embed_df.select(
            pl.when(pl.col('toxicity_label') == 1)
            .then(pl.lit('toxic'))
            .otherwise(pl.lit('nontoxic'))
            .alias('Category')
        )['Category'],
        other_rows.select(pl.col('Dataset').alias('Category'))['Category'],
    ])
    (
        pln.ggplot(all_projected.with_columns(tox_labels.alias('Category')).sort('Category'),
                   pln.aes(x='PC1', y='PC2', color='Category'))
        + pln.geom_point(size=1.5, alpha=0.25)
        + pln.scale_color_manual(values={'toxic': TOXIC, 'nontoxic': NONTOXIC})
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(x=pc1_lbl, y=pc2_lbl, title='Toxicity + projected datasets')
    ).save(os.path.join(OUT_DIR, "pca_toxicity.png"), dpi=150)

    datasets_unique = all_projected['Dataset'].unique().to_list()
    (
        pln.ggplot(all_projected, pln.aes(x='PC1', y='PC2', color='Dataset'))
        + pln.geom_point(size=1.5, alpha=0.25)
        + pln.scale_color_manual(values={ds: 'gray' for ds in datasets_unique})
        + pln.theme_bw()
        + pln.theme(figure_size=(7, 5))
        + pln.labs(title='Embeddings projected onto PCA space', x=pc1_lbl, y=pc2_lbl)
    ).save(os.path.join(OUT_DIR, "pca_multi.png"), dpi=150)

    df_pd = all_projected.to_pandas()
    colors_tab = plt.cm.tab10.colors
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    for i, ds in enumerate(df_pd['Dataset'].unique()):
        sub = df_pd[df_pd['Dataset'] == ds]
        ax.scatter(sub['PC1'], sub['PC2'], sub['PC3'],
                   label=ds, s=8, alpha=0.6, color=colors_tab[i % len(colors_tab)])
    ax.set_xlabel(pc1_lbl)
    ax.set_ylabel(pc2_lbl)
    ax.set_zlabel(pc3_lbl)
    ax.set_title('Embeddings projected onto PCA space (3D)')
    ax.legend(loc='upper left', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pca_3d.png"), dpi=150)
    plt.show()

# ==================== UMAP ====================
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

    group_sizes = umap_df.group_by('Dataset').agg(pl.len().alias('n'))
    umap_df = (
        umap_df
        .join(group_sizes, on='Dataset')
        .sort('n', descending=True)
        .drop('n')
    )

    umap_df = umap_df.with_columns(
        pl.col('Dataset').replace(DATASET_LABELS).alias('Dataset')
    )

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
        + pln.labs(title='UMAP of embedding datasets')
    ).save(os.path.join(OUT_DIR, "umap_all.png"), dpi=150)

    umap_pd = umap_df.to_pandas()
    fig_interactive = px.scatter(
        umap_pd,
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
    print("No CSV files found for UMAP.")

# %%
