#%%
import os
import random
import sys
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


sys.path.insert(0, str(_REPO))
from colors import UMAP_DATASET_COLORS
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402

import numpy as np
import polars as pl
import plotnine as pln
from umap import UMAP

# ==================== SETUP ====================

# Anchor outputs to the pipeline directory expected by the figure collector.
OUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs/PCA_UMAP")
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

    print(f"  Loaded {len(feats)} sequences as '{label_name}'")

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


    # Colors live in colors.UMAP_DATASET_COLORS so the n_neighbors sweep and the
    # before/after-clustering panel draw the same library in the same colour as this
    # panel. Editing them here no longer works -- edit colors.py.
    shared_colors = dict(UMAP_DATASET_COLORS)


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
else:
    print("No CSV files found for UMAP.")

# %%
