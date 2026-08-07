#%%
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import plotnine as pln
import plotly.express as px
from sklearn.decomposition import PCA
from umap import UMAP

# ==================== SETUP ====================
RUN_PCA = False  # set True to also produce PCA plots

# --- blended-density UMAP (umap_blended.png) ---
# Grid resolution. Higher = finer detail but sparse groups (RFDiffusion3, n=2418)
# go grainy; lower = smoother but blocky. Replaces point size/alpha.
BLEND_BINS = 300
# Full-colour reference percentile, over each group's OCCUPIED cells. Normalising
# by the raw max washes the panel out: at 600 bins the median occupied cell holds
# 1 point while the max is 33-45, so a typical cell renders at ~20% colour. Cells
# at or above this percentile saturate; the rest scale linearly below it.
BLEND_NORM_PCT = 95
# Density is still peaked within that range, so lift the low-density tail.
# 1.0 = linear, < 1 = progressively more lift.
BLEND_GAMMA = 0.5

OUT_DIR = "outputs/PCA_UMAP"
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
                  "Boltzgen", "BindCraft","RFDiffusion3"]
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
        "Boltzgen":               "#BB76D2",
        "RFDiffusion3":           "#DB8DF6",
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
        + pln.geom_point(size=0.1, alpha=0.2)
        + pln.scale_color_manual(values=shared_colors, limits=legend_order)
        + pln.theme_bw()
        + pln.theme(figure_size=(5.25, 5.25), aspect_ratio=1)
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1}))
    ).save(os.path.join(OUT_DIR, "umap_all.png"), dpi=300, bbox_inches="tight")

    # ==================== BLENDED-DENSITY UMAP ====================
    # Overplotting fix. Drawing ~91k semi-transparent points makes the result
    # depend on draw order, and the dense groups bury the sparse ones. Instead:
    # bin each dataset onto a shared grid and composite the groups with a
    # MULTIPLY (subtractive) blend on a white canvas. Multiplication commutes, so
    # no group can hide another -- this panel is order-independent by construction
    # (verified identical across all 120 group orderings) and the draw_order sort
    # above does not affect it. Colours come from shared_colors, so this panel
    # always matches umap_all.png.
    present = set(umap_df['Dataset'].unique().to_list())
    blend_groups = [ds for ds in legend_order if ds in present]
    missing = sorted(present - set(shared_colors))
    if missing:
        print(f"  blend: no color for {missing} -- omitted from umap_blended.png")

    if blend_groups:
        x_all = umap_df['UMAP1'].to_numpy()
        y_all = umap_df['UMAP2'].to_numpy()
        # Shared extent so every group's histogram lands on the same grid.
        rng = [[float(x_all.min()), float(x_all.max())],
               [float(y_all.min()), float(y_all.max())]]

        canvas = np.ones((BLEND_BINS, BLEND_BINS, 3))
        for ds in blend_groups:
            sub = umap_df.filter(pl.col('Dataset') == ds)
            counts, _, _ = np.histogram2d(
                sub['UMAP1'].to_numpy(), sub['UMAP2'].to_numpy(),
                bins=BLEND_BINS, range=rng,
            )
            if counts.max() == 0:
                continue
            # Per-group normalisation: each dataset is scaled against its OWN
            # density, so a 2.4k group stays as visible as a 50k one. This
            # DISCARDS relative abundance on purpose -- the panel answers "where
            # does each group sit?", not "how much of each is there?".
            ref = max(float(np.percentile(counts[counts > 0], BLEND_NORM_PCT)), 1.0)
            inten = np.clip(counts / ref, 0.0, 1.0) ** BLEND_GAMMA
            color = np.array(to_rgb(shared_colors[ds]))
            # histogram2d indexes [x, y]; imshow wants [row=y, col=x].
            canvas *= 1 - inten.T[..., None] * (1 - color)

        canvas = np.clip(canvas, 0.0, 1.0)

        fig_b, ax_b = plt.subplots(figsize=(5.25, 5.25))
        ax_b.imshow(canvas, origin='lower', aspect='auto', interpolation='nearest',
                    extent=[rng[0][0], rng[0][1], rng[1][0], rng[1][1]])
        ax_b.set_xlabel('UMAP1')
        ax_b.set_ylabel('UMAP2')
        ax_b.legend(
            handles=[Patch(facecolor=shared_colors[ds], label=ds) for ds in blend_groups],
            title='Dataset', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False,
        )
        fig_b.savefig(os.path.join(OUT_DIR, "umap_blended.png"), dpi=300, bbox_inches="tight")
        plt.close(fig_b)
        print(f"Saved blended-density UMAP ({len(blend_groups)} groups, "
              f"{BLEND_BINS} bins, p{BLEND_NORM_PCT} norm, gamma={BLEND_GAMMA})")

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
