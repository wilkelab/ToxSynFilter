"""
holdoutDoubleFilter/02b_plot_PCA_toxNontox_vs_BCMeta.py

Loads Train_metagenomic.csv + Train_bindcraft.csv, concatenates them, then:
  1. PCA (N_PCA components) — two plots:
       a. Colored by toxicity label  (0=nontoxic, 1=toxic; NaN→unlabeled)
       b. Colored by library origin  (source_class: bindcraft / metagenomic)
  2. UMAP on raw ESMC embeddings — same two plots, standard parameters.
  3. UMAP sweep over n_neighbors × min_dist — enabled with --sweep.
       Sweep produces one matplotlib panel figure per min_dist value,
       colored by library origin.

Usage:
    python 02b_plot_PCA_toxNontox_vs_BCMeta.py
    python 02b_plot_PCA_toxNontox_vs_BCMeta.py --sweep
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513"
OUTPUT_DIR = "outputs_pca_umap_tox_vs_lib"
SEED       = 5022026
N_PCA      = 20
N_EMBED_DIMS = 960

# Default UMAP parameters (non-sweep)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1

# Sweep grid
SWEEP_N_NEIGHBORS = [4, 5, 6, 8, 10, 12, 16, 20]
SWEEP_MIN_DIST    = [0.01, 0.1, 0.5]
# =======================================================

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import plotnine as pln
from sklearn.decomposition import PCA
from tqdm import tqdm
from umap import UMAP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL

_parser = argparse.ArgumentParser()
_parser.add_argument('--splits-dir', default=SPLITS_DIR)
_parser.add_argument('--output-dir', default=OUTPUT_DIR)
_parser.add_argument('--sweep', action='store_true', default=False,
                     help='Run UMAP n_neighbors × min_dist sweep')
_parser.add_argument('--show-hits', action='store_true', default=False,
                     help='Overlay confirmed functional hits in gold on top layer')
_args, _ = _parser.parse_known_args()
SPLITS_DIR = _args.splits_dir
OUTPUT_DIR = _args.output_dir
DO_SWEEP   = _args.sweep
SHOW_HITS  = _args.show_hits

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

# Functional hits — confirmed nontoxic, inhibitory activity
HIT_IDS   = {"T08A0445", "T08A0263", "T08A0152", "T03A0593"}
HIT_COLOR = "#FFD700"   # gold
HIT_SIZE  = 3

# ── color palettes ─────────────────────────────────────────────────────────────
TOX_COLORS = {'nontoxic': NONTOXIC, 'toxic': TOXIC}
LIB_COLORS = {'bindcraft': GENERATED, 'metagenomic': NATURAL}

# ── load + concatenate ─────────────────────────────────────────────────────────
print("Loading splits...")
dfs = []
for fname in ("Train_combined.csv", "Test_combined.csv"):
    df = pl.read_csv(os.path.join(SPLITS_DIR, fname))
    dfs.append(df)
df_all = pl.concat(dfs, how="diagonal")

# Drop uniref and unlabeled rows
df_all = df_all.filter(pl.col('source_class') != 'uniref')
df_all = df_all.filter(pl.col('label').is_not_null())

X_raw    = df_all.select(feature_cols).to_numpy()
ids_all  = df_all['ID'].to_list()

tox_labels = (
    df_all['label']
    .cast(pl.Int32, strict=False)
    .map_elements(lambda v: 'nontoxic' if v == 0 else 'toxic', return_dtype=pl.Utf8)
    .to_list()
)
lib_labels = df_all['source_class'].to_list()

n_nontox = tox_labels.count('nontoxic')
n_toxic  = tox_labels.count('toxic')
n_bc     = lib_labels.count('bindcraft')
n_meta   = lib_labels.count('metagenomic')
print(f"  Total: {len(X_raw):,} sequences")
print(f"  Toxicity — nontoxic: {n_nontox:,}  toxic: {n_toxic:,}")
print(f"  Library  — bindcraft: {n_bc:,}  metagenomic: {n_meta:,}")


# ── helpers ────────────────────────────────────────────────────────────────────
def make_scatter_df(x, y, color_col, labels):
    return pl.DataFrame({'x': x, 'y': y, color_col: labels})


def pln_scatter(df, color_col, color_map, x_label, y_label, title, fname, alpha=0.5,
                draw_order=None, hit_xy=None, legend_order=None):
    present = [k for k in color_map if k in df[color_col].to_list()]
    colors  = [color_map[k] for k in present]
    if draw_order:
        order_map = {v: i for i, v in enumerate(draw_order)}
        df = df.with_columns(
            pl.col(color_col).map_elements(lambda v: order_map.get(v, 999),
                                           return_dtype=pl.Int32).alias('_draw_order')
        ).sort('_draw_order').drop('_draw_order')
    else:
        df = df.sort(color_col)
    legend_breaks = [k for k in legend_order if k in present] if legend_order else present
    p = (
        pln.ggplot(df, pln.aes(x='x', y='y', color=color_col))
        + pln.geom_point(size=0.8, alpha=alpha)
        + pln.scale_color_manual(values=dict(zip(present, colors)), breaks=legend_breaks)
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1.0}))
        + pln.labs(title=title, x=x_label, y=y_label, color=color_col)
        + pln.theme_bw()
        + pln.theme(figure_size=(5, 5), aspect_ratio=1)
    )
    if hit_xy is not None and len(hit_xy[0]) > 0:
        hit_df = pl.DataFrame({'x': hit_xy[0].tolist(), 'y': hit_xy[1].tolist()}).to_pandas()
        p = (p + pln.geom_point(data=hit_df, mapping=pln.aes(x='x', y='y'),
                                color=HIT_COLOR, size=HIT_SIZE, alpha=1.0,
                                inherit_aes=False, stroke=0.5))
    p.save(fname, dpi=300)
    print(f"  Saved: {fname}")


# ── PCA ────────────────────────────────────────────────────────────────────────
print(f"\nFitting PCA (n_components={N_PCA})...")
pca = PCA(n_components=N_PCA, random_state=SEED)
X_pca = pca.fit_transform(X_raw)
var_exp = pca.explained_variance_ratio_[:2] * 100
pc1_lab = f"PC1 ({var_exp[0]:.1f}%)"
pc2_lab = f"PC2 ({var_exp[1]:.1f}%)"

pca_tox_df = make_scatter_df(X_pca[:, 0], X_pca[:, 1], 'toxicity', tox_labels)
pca_lib_df = make_scatter_df(X_pca[:, 0], X_pca[:, 1], 'library',  lib_labels)

hit_mask_pca = np.array([id_ in HIT_IDS for id_ in ids_all])
hit_xy_pca   = (X_pca[hit_mask_pca, 0], X_pca[hit_mask_pca, 1]) if SHOW_HITS else None
if SHOW_HITS:
    print(f"  Hits in PCA: {hit_mask_pca.sum()} / {len(HIT_IDS)}")

print("Saving PCA plots...")
pln_scatter(pca_tox_df, 'toxicity', TOX_COLORS, pc1_lab, pc2_lab,
            f'PCA — toxicity (n={N_PCA})',
            os.path.join(OUTPUT_DIR, 'pca_toxicity.png'),
            draw_order=['nontoxic', 'toxic'],
            hit_xy=hit_xy_pca,
            legend_order=['toxic', 'nontoxic'])
pln_scatter(pca_lib_df, 'library', LIB_COLORS, pc1_lab, pc2_lab,
            f'PCA — library origin (n={N_PCA})',
            os.path.join(OUTPUT_DIR, 'pca_library.png'),
            draw_order=['metagenomic', 'bindcraft'],
            hit_xy=hit_xy_pca,
            legend_order=['bindcraft', 'metagenomic'])


# ── UMAP (standard) ────────────────────────────────────────────────────────────
print(f"\nFitting UMAP (n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST})...")
emb = UMAP(
    n_components=2,
    n_neighbors=UMAP_N_NEIGHBORS,
    min_dist=UMAP_MIN_DIST,
    random_state=SEED,
    verbose=True,
).fit_transform(X_raw)

umap_tox_df = make_scatter_df(emb[:, 0], emb[:, 1], 'toxicity', tox_labels)
umap_lib_df = make_scatter_df(emb[:, 0], emb[:, 1], 'library',  lib_labels)

hit_xy_umap = (emb[hit_mask_pca, 0], emb[hit_mask_pca, 1]) if SHOW_HITS else None

print("Saving UMAP plots...")
pln_scatter(umap_tox_df, 'toxicity', TOX_COLORS, 'UMAP 1', 'UMAP 2',
            f'UMAP — toxicity (nn={UMAP_N_NEIGHBORS}, md={UMAP_MIN_DIST})',
            os.path.join(OUTPUT_DIR, 'umap_toxicity.png'),
            draw_order=['nontoxic', 'toxic'],
            hit_xy=hit_xy_umap,
            legend_order=['toxic', 'nontoxic'])
pln_scatter(umap_lib_df, 'library', LIB_COLORS, 'UMAP 1', 'UMAP 2',
            f'UMAP — library origin (nn={UMAP_N_NEIGHBORS}, md={UMAP_MIN_DIST})',
            os.path.join(OUTPUT_DIR, 'umap_library.png'),
            draw_order=['metagenomic', 'bindcraft'],
            hit_xy=hit_xy_umap,
            legend_order=['bindcraft', 'metagenomic'])


# ── UMAP sweep ─────────────────────────────────────────────────────────────────
if DO_SWEEP:
    print(f"\nRunning UMAP sweep ({len(SWEEP_MIN_DIST)} min_dist × "
          f"{len(SWEEP_N_NEIGHBORS)} n_neighbors = "
          f"{len(SWEEP_MIN_DIST) * len(SWEEP_N_NEIGHBORS)} runs)...")

    sweep_dir = os.path.join(OUTPUT_DIR, "umap_sweep")
    os.makedirs(sweep_dir, exist_ok=True)

    lib_order  = sorted(set(lib_labels))
    palette    = [GENERATED, NATURAL]
    color_map  = {ds: palette[i] for i, ds in enumerate(lib_order)}
    lib_arr    = np.array(lib_labels)

    outer = tqdm(SWEEP_MIN_DIST, desc="min_dist", position=0)
    for min_dist in outer:
        outer.set_description(f"min_dist={min_dist}")
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        inner = tqdm(zip(axes.flatten(), SWEEP_N_NEIGHBORS), desc="  n_neighbors",
                     total=len(SWEEP_N_NEIGHBORS), position=1, leave=False)
        for ax, n_nbrs in inner:
            inner.set_description(f"  n_neighbors={n_nbrs}")
            sweep_emb = UMAP(
                n_components=2,
                n_neighbors=n_nbrs,
                min_dist=min_dist,
                random_state=SEED,
                verbose=False,
            ).fit_transform(X_raw)

            for ds in lib_order:
                mask = lib_arr == ds
                ax.scatter(sweep_emb[mask, 0], sweep_emb[mask, 1],
                           s=1, alpha=0.5, color=color_map[ds],
                           label=ds, rasterized=True)

            ax.set_title(f"n = {n_nbrs}", fontsize=10, pad=4)
            ax.set_xlabel("UMAP 1", fontsize=7)
            ax.set_ylabel("UMAP 2", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])

        handles, leg_labels = axes.flatten()[0].get_legend_handles_labels()
        fig.legend(handles, leg_labels, loc="lower center",
                   ncol=len(lib_order), fontsize=9, markerscale=6,
                   framealpha=0.9, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle(f"UMAP sweep — min_dist = {min_dist}  (library origin)",
                     fontsize=13, y=1.01)
        plt.tight_layout()

        out_path = os.path.join(sweep_dir,
                                f"umap_sweep_mindist{str(min_dist).replace('.', 'p')}.png")
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close()
        tqdm.write(f"  Saved: {out_path}")

print(f"\nDone. All outputs in: {OUTPUT_DIR}")
