#%%
# Variant of PlotEmbeddingsPCA_UMAP.py that overlays the sentinel sequences
# (ToxNatFilterPipeline/sentinel_ids.csv) as stars on the UMAP.
# Sentinels live in the BindCraft library embeddings (GSAF_bindcraft.csv), keyed by ID.
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL  # noqa: F401
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import plotnine as pln
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from umap import UMAP

# ==================== SETUP ====================
RUN_PCA = False  # set True to also produce PCA plots (sentinel overlay is UMAP-only)

OUT_DIR = "outputs/PCA_UMAP"
os.makedirs(OUT_DIR, exist_ok=True)

SENTINEL_CSV = str(
    Path(__file__).resolve().parents[1] / "ToxNatFilterPipeline" / "sentinel_ids.csv"
)

seed = 1282026

DATASET_LABELS = {
    "GSAF_metagenomic":           "Metagenomically mined",
    "GSAF_bindcraft":             "BindCraft",
    "bindcraft_joint_embeddings":  "BindCraft (untested)",
    "rfdiffusion3_joint_embeddings":      "RFDiffusion3",
    "boltzgen_joint_embeddings":          "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50 (control)",
}

np.random.seed(seed)
random.seed(seed)

# ==================== LOAD SENTINELS ====================
sentinel_df = pl.read_csv(SENTINEL_CSV)
sentinel_ids = set(sentinel_df["ID"].to_list())
print(f"Loaded {len(sentinel_ids)} sentinel IDs from {SENTINEL_CSV}")

# ==================== LOAD EMBEDDINGS ====================
embed_dir = "/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP"
feature_cols = [f'column_{i}' for i in range(960)]

skip_files = {}
skip_prefixes = ()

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

# ==================== PCA (optional, unchanged — no sentinel overlay) ====================
if RUN_PCA and projected_frames:
    all_projected = pl.concat(projected_frames)
    base_datasets = {'generated', 'natural'}
    other_rows = all_projected.filter(~pl.col('Dataset').is_in(base_datasets))

    _pca_plot = (
        pln.ggplot(all_projected.sort('Dataset', descending=True), pln.aes(x='PC1', y='PC2', color='Dataset'))
        + pln.geom_point(size=1.5, alpha=0.7)
        + pln.scale_color_manual(values={'generated': GENERATED, 'natural': NATURAL})
        + pln.theme_bw()
        + paper_theme()
        + pln.labs(x=pc1_lbl, y=pc2_lbl, title='Naturalness + projected datasets')
    )
    save_plotnine(_pca_plot, os.path.join(OUT_DIR, "pca_naturalness"),
                  width_class="intermediate", aspect=5 / 7)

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

    # ---- flag sentinels + attach reason (sentinels are in the BindCraft embeddings) ----
    umap_df = (
        umap_df
        .with_columns(pl.col('ID').is_in(sentinel_ids).alias('is_sentinel'))
        .join(sentinel_df, on='ID', how='left')  # adds 'reason' (null for non-sentinels)
    )
    sentinel_umap = (
        umap_df.filter(pl.col('is_sentinel'))
        .with_columns(pl.lit('Sentinel').alias('Highlight'))
    )
    n_found = len(sentinel_umap)
    print(f"Matched {n_found}/{len(sentinel_ids)} sentinels in the UMAP embedding.")
    if n_found < len(sentinel_ids):
        missing = sentinel_ids - set(sentinel_umap['ID'].to_list())
        print(f"  WARNING: sentinels not found in embeddings: {sorted(missing)}")

    dataset_order = umap_df['Dataset'].unique().sort().to_list()
    palette = plt.cm.tab10.colors
    shared_colors = {ds: '#{:02x}{:02x}{:02x}'.format(
        int(palette[i % len(palette)][0] * 255),
        int(palette[i % len(palette)][1] * 255),
        int(palette[i % len(palette)][2] * 255),
    ) for i, ds in enumerate(dataset_order)}

    # ---- static plot: base points colored by dataset, sentinels overlaid as stars ----
    _umap_plot = (
        pln.ggplot(umap_df, pln.aes(x='UMAP1', y='UMAP2'))
        + pln.geom_point(pln.aes(color='Dataset'), size=0.5, alpha=0.7)
        + pln.geom_point(
            data=sentinel_umap,
            mapping=pln.aes(shape='Highlight'),
            color='black', size=4.5, stroke=0.6,
        )
        + pln.scale_color_manual(values=shared_colors)
        + pln.scale_shape_manual(values={'Sentinel': '*'})
        + pln.theme_bw()
        + paper_theme()
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1}))
        + pln.labs(title='UMAP of embedding datasets (sentinels = stars)', shape='')
    )
    save_plotnine(_umap_plot, os.path.join(OUT_DIR, "umap_all_sentinels"),
                  width_class="intermediate", aspect=5 / 7)

    # ---- interactive: dataset scatter + sentinel star trace (hover shows ID + reason) ----
    umap_pd = umap_df.to_pandas()
    fig_interactive = px.scatter(
        umap_pd,
        x='UMAP1', y='UMAP2',
        color='Dataset',
        hover_data={'ID': True, 'Dataset': True, 'UMAP1': False, 'UMAP2': False},
        color_discrete_map=shared_colors,
        title='UMAP (interactive — sentinels = stars, hover for ID/reason)',
        opacity=0.5,
    )

    sent_pd = sentinel_umap.to_pandas()
    fig_interactive.add_trace(go.Scatter(
        x=sent_pd['UMAP1'], y=sent_pd['UMAP2'],
        mode='markers',
        marker=dict(symbol='star', size=16, color='black',
                    line=dict(width=1, color='white')),
        name='Sentinel',
        text=[f"{i}<br>{r}" for i, r in zip(sent_pd['ID'], sent_pd['reason'])],
        hoverinfo='text',
    ))
    # NOTE: no fig_interactive.show() — it blocks on headless servers (tries to
    # launch a browser). Open the written HTML manually instead.
    fig_interactive.write_html(os.path.join(OUT_DIR, "umap_interactive_sentinels.html"))
else:
    print("No CSV files found for UMAP.")

# %%
