"""
ToxNatFilterPipeline/aux_plot_PCA_embeddings.py

Loads the split CSVs, drops uniref and unlabeled rows, then:
  1. PCA (N_PCA components) — two-panel plot:
       a. Colored by toxicity label  (0=nontoxic, 1=toxic)
       b. Colored by library origin  (source_class: bindcraft / metagenomic)

Use --show-hits to overlay confirmed functional hits in gold.

Rendering: plotnine + the shared figures/ style package.
Ported from plotly on 2026-08-04. plotly's static export goes through kaleido, which
since kaleido 1.x drives a REAL headless Chrome subprocess (kaleido 0.2.x bundled its
own Chromium). On this host that hung indefinitely at 0% CPU with no error while
software-rasterising ~35k points, twice. Nothing else in the repo needs Chrome, and
this was also the only manuscript panel outside the shared typography convention
(it hardcoded FONT_SIZE=24 / PANEL_SIZE=500 px and emitted no audit sidecar).
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/splits_mfix0611_seed5132026"
OUTPUT_DIR = "outputs_Fig2_PCA_embeddings"
SEED       = 5022026
N_PCA      = 20
N_EMBED_DIMS = 960
POINT_SIZE = 1.6           # plotnine units. NOT px: the old plotly version used 6 px markers
                           # on a 2160 px canvas; this renders at 600 dpi (~4200 px), so the
                           # equivalent is ~1.6. Retune visually if the width class changes.
FONT_BUMP  = 2             # pt added to every FS size (panel is read at ~half two-col width)
# =======================================================

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC                                  # noqa: E402
from figures.plotnine_style import paper_theme                       # noqa: E402
from figures.figure_style import save_figure, FS                     # noqa: E402


def _strip_alpha(hex_color):
    """Convert 8-digit hex (#RRGGBBAA) to 6-digit (#RRGGBB)."""
    h = hex_color.lstrip('#')
    return '#' + h[:6] if len(h) == 8 else hex_color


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

DISPLAY_NAMES = {
    'nontoxic': 'Nontoxic', 'toxic': 'Toxic',
    'metagenomic': 'Metagenomic', 'bindcraft': 'BindCraft',
}

TOX_COLORS = {'Nontoxic': _strip_alpha(NONTOXIC), 'Toxic': _strip_alpha(TOXIC)}
LIB_COLORS = {'BindCraft': "#9a4cb2", 'Metagenomic': "#A0D6AD"}

# Draw order: the second entry is plotted last, i.e. on top (matches the plotly version,
# which added traces in this order).
TOX_ORDER = ['Nontoxic', 'Toxic']
LIB_ORDER = ['Metagenomic', 'BindCraft']

# ── load + concatenate ─────────────────────────────────────────────────────────
print("Loading splits...")
dfs = []
for fname in ("Train_bindcraft.csv", "Train_metagenomic.csv", "Test_combined.csv"):
    dfs.append(pl.read_csv(os.path.join(SPLITS_DIR, fname)))
df_all = pl.concat(dfs, how="diagonal")

df_all = df_all.filter(pl.col('source_class') != 'uniref')
df_all = df_all.filter(pl.col('label').is_not_null())

X_raw   = df_all.select(feature_cols).to_numpy()
ids_all = df_all['ID'].to_list()

tox_labels = (
    df_all['label']
    .cast(pl.Int32, strict=False)
    .map_elements(lambda v: 'nontoxic' if v == 0 else 'toxic', return_dtype=pl.Utf8)
    .to_list()
)
lib_labels = df_all['source_class'].to_list()

print(f"  Total: {len(X_raw):,} sequences")
print(f"  Toxicity — nontoxic: {tox_labels.count('nontoxic'):,}  toxic: {tox_labels.count('toxic'):,}")
print(f"  Library  — bindcraft: {lib_labels.count('bindcraft'):,}  metagenomic: {lib_labels.count('metagenomic'):,}")

# ── PCA ────────────────────────────────────────────────────────────────────────
print(f"\nFitting PCA (n_components={N_PCA})...")
pca = PCA(n_components=N_PCA, random_state=SEED)
X_pca = pca.fit_transform(X_raw)
var_exp = pca.explained_variance_ratio_[:2] * 100
pc1_lab = f"PC1 ({var_exp[0]:.1f}%)"
pc2_lab = f"PC2 ({var_exp[1]:.1f}%)"

df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Toxicity": [DISPLAY_NAMES[t] for t in tox_labels],
    "Library":  [DISPLAY_NAMES[l] for l in lib_labels],
    "is_hit":   [i in HIT_IDS for i in ids_all],
})

if SHOW_HITS:
    print(f"  Hits in PCA: {int(df['is_hit'].sum())} / {len(HIT_IDS)}")


def panel(col, order, colors, alpha):
    """One PCA panel coloured by `col`. Rows are ordered so `order[-1]` draws on top."""
    d = df.copy()
    d[col] = pd.Categorical(d[col], categories=order, ordered=True)
    d = d.sort_values(col)                       # last category ends up on top
    p = (
        pln.ggplot(d, pln.aes("PC1", "PC2", color=col))
        + pln.geom_point(size=POINT_SIZE, alpha=alpha, stroke=0)
        + pln.scale_color_manual(values=colors, limits=order)
        + pln.labs(x=pc1_lab, y=pc2_lab, color="")            # no per-panel title
        + pln.theme_minimal()
        + paper_theme()
        + pln.theme(
            legend_position="bottom", legend_direction="horizontal",
            aspect_ratio=1,                                   # square panel
            panel_border=pln.element_rect(                     # closed box on all 4 sides
                color="#333333", fill="none", size=0.6),
            # Every text element bumped by FONT_BUMP pt. Kept as one offset so the whole
            # figure stays inside the project's "all text within 2 pt" rule.
            axis_title=pln.element_text(size=FS["axis"] + FONT_BUMP),
            axis_text=pln.element_text(size=FS["tick"] + FONT_BUMP),
            legend_text=pln.element_text(size=FS["legend"] + FONT_BUMP),
            # Per-side margins, not a single plot_margin. Each half of the composition
            # carries its own margin box: the LEFT one must clear the y-axis label (a flat
            # 0.005 left the "PC2 (12.8%)" label 21 px from the canvas edge, which reads as
            # clipping), while the RIGHT one is what shows up as the gap between panels.
            plot_margin_left=0.030,
            plot_margin_right=0.005,
            plot_margin_top=0.010,
            plot_margin_bottom=0.010,
            legend_box_margin=0,
        )
        + pln.guides(color=pln.guide_legend(override_aes={"size": 3, "alpha": 1}))
    )
    if SHOW_HITS and d["is_hit"].any():
        p = p + pln.geom_point(
            data=d[d["is_hit"]], mapping=pln.aes("PC1", "PC2"),
            color=HIT_COLOR, size=POINT_SIZE * 2, alpha=1.0, stroke=0, inherit_aes=False,
        )
    return p


p_tox = panel("Toxicity", TOX_ORDER, TOX_COLORS, alpha=0.5)
p_lib = panel("Library",  LIB_ORDER, LIB_COLORS, alpha=0.8)

# plotnine's Compose.save() ignores width/height, so draw to a matplotlib Figure and hand
# it to save_figure(), which scales uniformly to the exact two-column width.
fig = (p_tox | p_lib).draw()
fig.set_size_inches(10.0, 5.4)                   # sets the aspect; save_figure rescales width

# Force square panels at the matplotlib level. plotnine's theme(aspect_ratio=1) does NOT
# survive this path: matplotlib axes hold *fractional* positions, so set_size_inches() and
# save_figure()'s uniform rescale both re-stretch the panel afterwards. set_box_aspect pins
# the drawn box to 1:1 regardless of canvas size. Data axes only (skips the legend axes).
for _ax in fig.axes:
    if _ax.collections:
        _ax.set_box_aspect(1)

# NOTE: fig.tight_layout() cannot be used here -- plotnine's Compose builds a custom
# p9GridSpec that lacks matplotlib's locally_modified_subplot_params hook, so it raises.

out_stem = os.path.join(OUTPUT_DIR, 'pca_combined')
size = save_figure(fig, out_stem, width_class="two_col")

print(f"\nSaved: {out_stem}.png / .pdf  at {size[0]}x{size[1]} in")
print(f"Done. All outputs in: {OUTPUT_DIR}")
