#%%
import os
import random
import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



sys.path.insert(0, str(_find_repo_root()))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402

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

# Repo-anchored: see the note in makePieChart.py. FIGURES.md used to say this one runs
# from the repo root, which would have put Fig 4b in <repo>/outputs/PCA_UMAP/ while the
# real file -- and collect_figures.py -- expect ToxNatFilterPipeline/outputs/PCA_UMAP/.
OUT_DIR = str(_find_repo_root() / "ToxNatFilterPipeline/outputs/PCA_UMAP")
UMAP_COORDS_CACHE = os.path.join(OUT_DIR, "umap_coords_cache.csv")  # fit-once UMAP coords
os.makedirs(OUT_DIR, exist_ok=True)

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

# ==================== LOAD EMBEDDINGS ====================
embed_dir = str(EMBEDDINGS_PCA_UMAP)
feature_cols = [f'column_{i}' for i in range(960)]

skip_files = {"bindcraft_joint_embeddings.csv"}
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
    # UMAP coordinate cache (mirrors 07_plot_rescue_umap.py): fit once, then reuse the
    # saved coordinates so re-runs are reproducible and styling tweaks are instant.
    # Delete UMAP_COORDS_CACHE to force a refit (e.g. if the input datasets change).
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(UMAP_COORDS_CACHE):
        print(f"\nLoading cached UMAP coordinates: {UMAP_COORDS_CACHE}")
        umap_df = pl.read_csv(UMAP_COORDS_CACHE)
    else:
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
        umap_df.write_csv(UMAP_COORDS_CACHE)
        print(f"Saved UMAP coordinates cache: {UMAP_COORDS_CACHE}")

    umap_df = umap_df.with_columns(
        pl.col('Dataset').replace(DATASET_LABELS).alias('Dataset')
    )

    # Draw order: first row drawn first = bottom layer. Uniref at the bottom,
    # BindCraft on top. Datasets not listed here fall to the bottom (rank -1).
    draw_order = ["Uniref50 (control)", "Metagenomically mined",
                "RFDiffusion3", "Boltzgen", "BindCraft"]
    umap_df = (
        umap_df
        .with_columns(
            pl.col('Dataset')
            .replace_strict(draw_order, list(range(len(draw_order))), default=-1)
            .alias('_draw_rank')
        )
        .sort('_draw_rank')
        .drop('_draw_rank')
    )


    # Colors: identical assignment to 07_plot_rescue_umap.py (friendly labels sorted
    # alphabetically -> tab10), so this palette matches the rescue-pipeline UMAP.
    color_order = umap_df['Dataset'].unique().sort().to_list()
    palette = plt.cm.tab10.colors
    shared_colors = {
        "BindCraft":              "#8b5a9d",
        "Boltzgen":               "#6468a4",
        "RFDiffusion3":           "#287497",
        "Metagenomically mined":  "#A0D6AD",
        "Uniref50 (control)":     "#dfc69d",
    }


    # Legend order (decoupled from the color assignment above so reordering the legend
    # does not change any dataset's color): BindCraft, Boltzgen, RFDiffusion3, meta, uniref.
    legend_order = [lbl for lbl in ["BindCraft", "Boltzgen", "RFDiffusion3",
                                    "Metagenomically mined", "Uniref50 (control)"]
                    if lbl in shared_colors]

    (
        pln.ggplot(umap_df, pln.aes(x='UMAP1', y='UMAP2', color='Dataset'))
        + pln.geom_point(size=0.2, alpha=0.2)
        + pln.scale_color_manual(values=shared_colors, limits=legend_order)
        + pln.theme_bw()
        + pln.theme(figure_size=(5.25, 5.25), aspect_ratio=1)
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1}))
    ).save(os.path.join(OUT_DIR, "umap_all.png"), dpi=300, bbox_inches="tight")

    umap_pd = umap_df.to_pandas()
    """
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
    """
else:
    print("No CSV files found for UMAP.")

# %%
