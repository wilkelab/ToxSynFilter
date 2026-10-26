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
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

import numpy as np
import polars as pl
import plotnine as pln
from mizani.breaks import breaks_width
from umap import UMAP

# ==================== SETUP ====================

# Output directory is pinned to the repo, so the panel lands here from any working directory.
OUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs/PCA_UMAP")
UMAP_COORDS_CACHE = os.path.join(OUT_DIR, "umap_coords_cache.csv")
os.makedirs(OUT_DIR, exist_ok=True)

seed = 1282026

# Marker ink. plotnine scatters a point at (size + stroke) ** 2 * pi square points, so a
# zero stroke makes `size` the radius and POINT_AREA_PT2 the drawn area; the legend key is
# a line marker, whose diameter is (size + stroke) * sqrt(pi) points.
POINT_AREA_PT2 = 1.65
POINT_SIZE = (POINT_AREA_PT2 / np.pi) ** 0.5
POINT_ALPHA = 0.3
KEY_DIAMETER_PT = 3.0
KEY_SIZE = KEY_DIAMETER_PT / np.pi ** 0.5

# Frame the point cloud instead of letting the scale pad it: PAD is a fraction of each
# axis's own extent. A 128-row metagenomic island sits near UMAP2 = -7 and on its own costs
# a quarter of the panel height, so the frame stops at Y_FLOOR and those rows (0.14% of the
# cache, no designed sequence among them) are the only ones drawn off-frame.
PAD = 0.02
Y_FLOOR = -4.0
UMAP_TICK_STEP = 5

DATASET_LABELS = {
    "GSAF_metagenomic":           "Metagenomic",
    "GSAF_bindcraft":             "BindCraft",
    "bindcraft_joint_embeddings":  "BindCraft (untested)",
    "rfdiffusion3_joint_embeddings":      "RFDiffusion3",
    "boltzgen_joint_embeddings":          "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50",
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

# Load every embedding CSV except those in skip_files, keeping only rows whose feature
# columns are all non-null. Each file becomes one (name, features) entry in umap_raw.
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
    # Fit UMAP once, then redraw from the cached coordinates so the panel stays identical.
    # Deleting UMAP_COORDS_CACHE refits on the embedding CSVs as they stand now; if any has
    # been rebuilt since, the panel changes and the published one cannot be recovered.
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
    draw_order = ["Uniref50", "Metagenomic",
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


    # The shared palette is keyed by the long dataset names the rescue UMAP scripts use;
    # rekey it to this panel's short legend labels so every entry keeps its colour.
    _PALETTE_RENAME = {"Metagenomically mined": "Metagenomic", "Uniref50 (control)": "Uniref50"}
    shared_colors = {_PALETTE_RENAME.get(k, k): v for k, v in UMAP_DATASET_COLORS.items()}


    # Legend row order, set independently of the palette dict. A label with no color in
    # shared_colors is filtered out here and never appears in the legend.
    legend_order = [lbl for lbl in ["BindCraft", "Boltzgen", "RFDiffusion3",
                                    "Metagenomic", "Uniref50"]
                    if lbl in shared_colors]

    x_lo, x_hi = umap_df['UMAP1'].min(), umap_df['UMAP1'].max()
    y_lo, y_hi = umap_df['UMAP2'].min(), umap_df['UMAP2'].max()
    xlim = (x_lo - PAD * (x_hi - x_lo), x_hi + PAD * (x_hi - x_lo))
    ylim = (Y_FLOOR, y_hi + PAD * (y_hi - y_lo))

    p = (
        pln.ggplot(umap_df, pln.aes(x='UMAP1', y='UMAP2', color='Dataset'))
        + pln.geom_point(size=POINT_SIZE, stroke=0, alpha=POINT_ALPHA)
        + pln.scale_color_manual(values=shared_colors, limits=legend_order)
        # expand=(0, 0) because a continuous scale otherwise re-pads the coord_cartesian
        # window by 5% at each end, which would undo PAD and reopen the Y_FLOOR crop.
        # coord_cartesian, not scale limits: it hides the off-frame rows without dropping
        # them, so every dataset keeps the count it is drawn with.
        + pln.scale_x_continuous(breaks=breaks_width(UMAP_TICK_STEP), expand=(0, 0))
        + pln.scale_y_continuous(breaks=breaks_width(UMAP_TICK_STEP), expand=(0, 0))
        + pln.coord_cartesian(xlim=xlim, ylim=ylim)
        + pln.theme_bw()
        # A shared panel rectangle already fixes the panel's proportions, and keeping
        # aspect_ratio as well lets plotnine size the panel instead of the rectangle.
        + pln.theme(**({} if os.environ.get("FIG_STD_PANEL") else {"aspect_ratio": 1}))
        + paper_theme()          # after theme_bw so the manuscript text sizes win
        # The five keys name the datasets themselves, so the block carries no title. The
        # title rides on the guide, not the scale: an empty scale name falls back to the
        # mapped column's name, while an empty guide title draws nothing.
        + pln.guides(color=pln.guide_legend(
            title="", override_aes={'size': KEY_SIZE, 'stroke': 0, 'alpha': 1}))
    )
    save_plotnine(p, os.path.join(OUT_DIR, "umap_all"), width_in=5.25, aspect=1.0)
else:
    print("No CSV files found for UMAP.")

# %%
