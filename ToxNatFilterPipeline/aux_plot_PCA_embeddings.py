"""
ToxNatFilterPipeline/aux_plot_PCA_embeddings.py

Loads Train_combined.csv + Test_combined.csv, drops uniref and unlabeled rows, then:
  1. PCA (N_PCA components) — two-panel plot:
       a. Colored by toxicity label  (0=nontoxic, 1=toxic)
       b. Colored by library origin  (source_class: bindcraft / metagenomic)

Use --show-hits to overlay confirmed functional hits in gold.
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR = "outputs_0513"
SEED       = 5022026
N_PCA      = 20
N_EMBED_DIMS = 960
FONT_SIZE  = 24
PANEL_SIZE = 500  # px per panel
# =======================================================

import argparse
import colorsys
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL

def _strip_alpha(hex_color):
    """Convert 8-digit hex (#RRGGBBAA) to 6-digit (#RRGGBB) for plotly compatibility."""
    h = hex_color.lstrip('#')
    return '#' + h[:6] if len(h) == 8 else hex_color

def _lighten(hex_color, amount=0.10):
    """Shift HSL lightness by `amount` (additive; negative darkens), clamped to [0,1]. Returns 6-digit hex."""
    h = _strip_alpha(hex_color).lstrip('#')
    r, g, b = (int(h[i:i+2], 16) / 255 for i in (0, 2, 4))
    hue, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hue, max(0.0, min(1.0, l + amount)), s)
    return '#' + ''.join(f'{round(c * 255):02X}' for c in (r, g, b))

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
POINT_SIZE = 6

DISPLAY_NAMES = {
    'nontoxic': 'Nontoxic', 'toxic': 'Toxic',
    'metagenomic': 'Metagenomic', 'bindcraft': 'BindCraft',
}

TOX_COLORS = {'nontoxic': _strip_alpha(NONTOXIC), 'toxic': _strip_alpha(TOXIC)}
LIB_COLORS = {'bindcraft': "#9a4cb2", 'metagenomic': "#A0D6AD"}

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

tox_arr = np.array(tox_labels)
lib_arr = np.array(lib_labels)

hit_mask = np.array([id_ in HIT_IDS for id_ in ids_all]) if SHOW_HITS else None
if SHOW_HITS:
    print(f"  Hits in PCA: {hit_mask.sum()} / {len(HIT_IDS)}")

# ── build two-panel plotly figure ──────────────────────────────────────────────
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=["Toxicity", "Library origin"],
    horizontal_spacing=0.20,
)
for ann in fig.layout.annotations:
    ann.font.size = FONT_SIZE

axis_style = dict(
    showgrid=True, gridcolor='#E5E5E5', gridwidth=1,
    showline=True, linecolor='#333333', linewidth=1,
    mirror=True,
    ticks='outside',
    title_font=dict(size=FONT_SIZE),
    tickfont=dict(size=FONT_SIZE - 1),
)

def add_scatter_traces(fig, x, y, labels, color_map, draw_order, col, opacity=0.5):
    for label in draw_order:
        mask = labels == label
        fig.add_trace(
            go.Scattergl(
                x=x[mask], y=y[mask],
                mode='markers',
                marker=dict(size=POINT_SIZE, color=color_map[label], opacity=opacity, line=dict(width=0)),
                name=DISPLAY_NAMES.get(label, label),
                legendgroup=f"col{col}_{label}",
                legend="legend" if col == 1 else f"legend{col}",
                showlegend=True,
            ),
            row=1, col=col,
        )

add_scatter_traces(fig, X_pca[:, 0], X_pca[:, 1], tox_arr, TOX_COLORS,
                   ['nontoxic', 'toxic'], col=1)
add_scatter_traces(fig, X_pca[:, 0], X_pca[:, 1], lib_arr, LIB_COLORS,
                   ['metagenomic', 'bindcraft'], col=2, opacity=0.8)

if SHOW_HITS and hit_mask.sum() > 0:
    for col in (1, 2):
        fig.add_trace(
            go.Scattergl(
                x=X_pca[hit_mask, 0], y=X_pca[hit_mask, 1],
                mode='markers',
                marker=dict(size=POINT_SIZE, color=HIT_COLOR, opacity=1.0, line=dict(width=0.5, color=HIT_COLOR)),
                name='hits',
                legendgroup=f"col{col}_hits",
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )

fig.update_xaxes(title_text=pc1_lab, **axis_style)
fig.update_yaxes(title_text=pc2_lab, **axis_style)
# Two horizontal legends, one centered beneath each panel (like the UMAP figure).
_legend_common = dict(
    orientation='h',
    y=-0.22, yanchor='top',
    xanchor='center',
    font=dict(size=FONT_SIZE - 1),
    itemsizing='constant',
    bgcolor='rgba(0,0,0,0)',
)
fig.update_layout(
    width=PANEL_SIZE * 2 + 80,
    height=PANEL_SIZE + 90,
    plot_bgcolor='white',
    paper_bgcolor='white',
    font=dict(size=FONT_SIZE, family="DejaVu Sans"),
    margin=dict(t=60, b=130, l=70, r=30),
    legend={**_legend_common, 'x': 0.20},   # under left panel (Toxicity)
    legend2={**_legend_common, 'x': 0.80},  # under right panel (Library origin)
)

out_path = os.path.join(OUTPUT_DIR, 'pca_combined.png')
fig.write_image(out_path, scale=2)
print(f"\nSaved: {out_path}")
print(f"Done. All outputs in: {OUTPUT_DIR}")
