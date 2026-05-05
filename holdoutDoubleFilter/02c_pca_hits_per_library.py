"""
holdoutDoubleFilter/02c_pca_hits_per_library.py

PCA plots for BindCraft and Metagenomic training splits separately,
colored by toxicity, with confirmed functional hits overlaid in gold.

Usage:
    python 02c_pca_hits_per_library.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR   = "outputs_pca_hits_per_library"
SEED         = 5022026
N_PCA        = 20
N_EMBED_DIMS = 960

HIT_IDS  = {"T08A0445", "T08A0263", "T08A0152", "T03A0593"}
HIT_COLOR = "#FFD700"
# =======================================================

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import plotnine as pln
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]
TOX_COLORS   = {'nontoxic': NONTOXIC, 'toxic': TOXIC, 'unlabeled': '#888888'}
TOX_ORDER    = ['unlabeled', 'nontoxic', 'toxic']


def load_split(path):
    df = pl.read_csv(path)
    X  = df.select(feature_cols).to_numpy()
    ids = df['ID'].to_list()
    tox = (
        df['label']
        .cast(pl.Int32, strict=False)
        .map_elements(lambda v: 'nontoxic' if v == 0 else ('toxic' if v == 1 else 'unlabeled'),
                      return_dtype=pl.Utf8)
        .to_list()
    )
    return X, ids, tox


for library, fname in [("bindcraft", "Train_bindcraft.csv"),
                       ("metagenomic", "Train_metagenomic.csv")]:
    print(f"\n── {library} ──")
    X, ids, tox = load_split(os.path.join(SPLITS_DIR, fname))
    print(f"  {len(ids):,} sequences  "
          f"(nontoxic={tox.count('nontoxic')}, toxic={tox.count('toxic')}, "
          f"unlabeled={tox.count('unlabeled')})")

    pca = PCA(n_components=N_PCA, random_state=SEED)
    X_pca = pca.fit_transform(X)
    var = pca.explained_variance_ratio_[:2] * 100

    hit_mask = np.array([id_ in HIT_IDS for id_ in ids])
    n_hits   = hit_mask.sum()
    print(f"  Hits present: {n_hits} / {len(HIT_IDS)}")

    order_map = {v: i for i, v in enumerate(TOX_ORDER)}
    plot_df = pl.DataFrame({
        'x': X_pca[:, 0], 'y': X_pca[:, 1], 'toxicity': tox,
    }).with_columns(
        pl.col('toxicity').map_elements(lambda v: order_map.get(v, 999),
                                        return_dtype=pl.Int32).alias('_ord')
    ).sort('_ord').drop('_ord')

    labeled_df = plot_df.filter(pl.col('toxicity') != 'unlabeled').to_pandas()

    p = (
        pln.ggplot(plot_df, pln.aes(x='x', y='y', color='toxicity'))
        + pln.geom_point(size=0.5, alpha=0.15)
        + pln.stat_density_2d(
            data=labeled_df,
            mapping=pln.aes(x='x', y='y', fill='toxicity'),
            geom='polygon', alpha=0.35, inherit_aes=False, show_legend=False,
        )
        + pln.scale_color_manual(values=TOX_COLORS)
        + pln.scale_fill_manual(values={'nontoxic': NONTOXIC, 'toxic': TOXIC})
        + pln.labs(
            title=f'PCA — {library} (PC1+PC2={var[0]:.1f}%+{var[1]:.1f}%)',
            x=f'PC1 ({var[0]:.1f}%)', y=f'PC2 ({var[1]:.1f}%)', color='toxicity',
        )
        + pln.theme_bw()
        + pln.theme(figure_size=(5, 5))
    )

    if n_hits > 0:
        hit_df = pl.DataFrame({
            'x': X_pca[hit_mask, 0].tolist(),
            'y': X_pca[hit_mask, 1].tolist(),
        }).to_pandas()
        p = p + pln.geom_point(
            data=hit_df, mapping=pln.aes(x='x', y='y'),
            color=HIT_COLOR, size=2, alpha=1.0,
            inherit_aes=False, stroke=0.5,
        )

    out = os.path.join(OUTPUT_DIR, f'pca_{library}_toxicity_hits.png')
    p.save(out, dpi=300)
    print(f"  Saved: {out}")
