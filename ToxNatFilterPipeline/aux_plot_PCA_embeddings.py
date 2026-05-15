"""
ToxNatFilterPipeline/aux_plot_PCA_embeddings.py

Loads Train_combined.csv + Test_combined.csv, drops uniref and unlabeled rows, then:
  1. PCA (N_PCA components) — two plots:
       a. Colored by toxicity label  (0=nontoxic, 1=toxic)
       b. Colored by library origin  (source_class: bindcraft / metagenomic)

Use --show-hits to overlay confirmed functional hits in gold.
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513"
OUTPUT_DIR = "outputs_0513"
SEED       = 5022026
N_PCA      = 20
N_EMBED_DIMS = 960
# =======================================================

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import polars as pl
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL

_parser = argparse.ArgumentParser()
_parser.add_argument('--splits-dir', default=SPLITS_DIR)
_parser.add_argument('--output-dir', default=OUTPUT_DIR)
_parser.add_argument('--show-hits', action='store_true', default=False,
                     help='Overlay confirmed functional hits in gold on top layer')
_args, _ = _parser.parse_known_args()
SPLITS_DIR = _args.splits_dir
OUTPUT_DIR = _args.output_dir
SHOW_HITS  = _args.show_hits

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

_sentinel_csv = Path(__file__).resolve().parent / "sentinel_ids.csv"
HIT_IDS   = set(pl.read_csv(_sentinel_csv)['ID'].to_list())
HIT_COLOR = "#FFD700"
POINT_SIZE = 3
HIT_SIZE  = 3

# ── color palettes ─────────────────────────────────────────────────────────────
TOX_COLORS = {'nontoxic': NONTOXIC, 'toxic': TOXIC}
LIB_COLORS = {'bindcraft': GENERATED, 'metagenomic': NATURAL}

# ── load + concatenate ─────────────────────────────────────────────────────────
print("Loading splits...")
dfs = []
for fname in ("Train_bindcraft.csv", "Train_metagenomic.csv", "Test_combined.csv"):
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


PANEL_SIZE = 3.5  # fixed axes panel size in inches
SAVE_DPI = 300
PANEL_LEFT = 0.80
PANEL_BOTTOM = 0.70
PANEL_TOP = 0.50
LEGEND_GAP = 0.25
LEGEND_RIGHT_PAD = 0.15


def make_legend_handles(labels, color_map):
    return [
        Line2D([0], [0], marker='o', linestyle='None', markersize=6,
               markerfacecolor=color_map[label], markeredgecolor=color_map[label],
               alpha=1.0)
        for label in labels
    ]


def draw_matplotlib_scatter(df, color_col, color_map, x_label, y_label, title, fname,
                            alpha=0.5, draw_order=None, hit_xy=None,
                            legend_order=None):
    present = [k for k in color_map if k in df[color_col].to_list()]
    if draw_order:
        draw_labels = [k for k in draw_order if k in present]
        draw_labels += [k for k in present if k not in draw_labels]
    else:
        draw_labels = present
    legend_labels = [k for k in legend_order if k in present] if legend_order else present

    legend_handles = make_legend_handles(legend_labels, color_map)
    fig_h = PANEL_BOTTOM + PANEL_SIZE + PANEL_TOP
    fig_w = PANEL_LEFT + PANEL_SIZE + LEGEND_GAP + 1.5 + LEGEND_RIGHT_PAD
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([
        PANEL_LEFT / fig_w,
        PANEL_BOTTOM / fig_h,
        PANEL_SIZE / fig_w,
        PANEL_SIZE / fig_h,
    ])

    for label in draw_labels:
        sub = df.filter(pl.col(color_col) == label)
        ax.scatter(sub['x'].to_numpy(), sub['y'].to_numpy(),
                   s=POINT_SIZE ** 2, c=color_map[label], alpha=alpha,
                   linewidths=0, rasterized=True)

    if hit_xy is not None and len(hit_xy[0]) > 0:
        ax.scatter(hit_xy[0], hit_xy[1], s=HIT_SIZE ** 2, c=HIT_COLOR,
                   alpha=1.0, linewidths=0.5, edgecolors=HIT_COLOR,
                   rasterized=True)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.set_facecolor('white')
    ax.grid(True, color='#E5E5E5', linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#333333')
        spine.set_linewidth(0.8)

    def add_legend(width):
        return fig.legend(
            legend_handles,
            legend_labels,
            title=color_col,
            loc='center left',
            bbox_to_anchor=((PANEL_LEFT + PANEL_SIZE + LEGEND_GAP) / width,
                            (PANEL_BOTTOM + PANEL_SIZE / 2) / fig_h),
            bbox_transform=fig.transFigure,
            frameon=False,
        )

    legend = add_legend(fig_w)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_width = legend.get_window_extent(renderer).transformed(
        fig.dpi_scale_trans.inverted()
    ).width
    needed_w = PANEL_LEFT + PANEL_SIZE + LEGEND_GAP + legend_width + LEGEND_RIGHT_PAD
    if needed_w > fig_w:
        legend.remove()
        fig_w = needed_w
        fig.set_size_inches(fig_w, fig_h, forward=True)
        ax.set_position([
            PANEL_LEFT / fig_w,
            PANEL_BOTTOM / fig_h,
            PANEL_SIZE / fig_w,
            PANEL_SIZE / fig_h,
        ])
        legend = add_legend(fig_w)
        fig.canvas.draw()

    bbox = ax.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.dpi_scale_trans.inverted()
    )
    fig.savefig(fname, dpi=SAVE_DPI)
    plt.close(fig)
    print(
        f"  Saved: {fname} "
        f"(panel {bbox.width * SAVE_DPI:.1f} x {bbox.height * SAVE_DPI:.1f} px)"
    )


def pln_scatter(df, color_col, color_map, x_label, y_label, title, fname, alpha=0.5,
                draw_order=None, hit_xy=None, legend_order=None):
    draw_matplotlib_scatter(df, color_col, color_map, x_label, y_label, title, fname,
                            alpha=alpha, draw_order=draw_order, hit_xy=hit_xy,
                            legend_order=legend_order)


# ── PCA ────────────────────────────────────────────────────────────────────────
print(f"\nFitting PCA (n_components={N_PCA})...")
pca = PCA(n_components=N_PCA, random_state=SEED)
X_pca = pca.fit_transform(X_raw)
var_exp = pca.explained_variance_ratio_[:2] * 100
pc1_lab = f"PC1 ({var_exp[0]:.1f}%)"
pc2_lab = f"PC2 ({var_exp[1]:.1f}%)"

pca_tox_df = make_scatter_df(X_pca[:, 0], X_pca[:, 1], 'toxicity', tox_labels)
pca_lib_df = make_scatter_df(X_pca[:, 0], X_pca[:, 1], 'library',  lib_labels)

hit_xy_pca = None
if SHOW_HITS:
    hit_mask = np.array([id_ in HIT_IDS for id_ in ids_all])
    hit_xy_pca = (X_pca[hit_mask, 0], X_pca[hit_mask, 1])
    print(f"  Hits in PCA: {hit_mask.sum()} / {len(HIT_IDS)}")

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


print(f"\nDone. All outputs in: {OUTPUT_DIR}")
