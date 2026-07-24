#%%
"""Two-panel UMAP of the Leah 12k library, colored by whether MPNN was used.

Panel A — UMAP fit on the Leah 12k sequences ONLY, colored MPNN used / not used.
Panel B — UMAP fit on the Leah 12k PLUS the five reference datasets used in
          PlotEmbeddingsPCA_UMAP.py (BindCraft, Boltzgen, RFDiffusion3,
          Metagenomically mined, Uniref50 control).

The two panels are INDEPENDENT UMAP fits (user's choice), so their coordinates are
NOT comparable point-for-point — Panel A shows Leah's internal structure at full
resolution, Panel B shows where Leah sits relative to the other libraries.

The five reference datasets keep the exact tab10 colors they have in
PlotEmbeddingsPCA_UMAP.py, so Panel B is visually continuous with that figure.

Both fits are cached to CSV; delete the cache files to force a refit.
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import plotnine as pln
from umap import UMAP

# ==================== SETUP ====================
OUT_DIR = "outputs/PCA_UMAP"
LEAH_ONLY_CACHE  = os.path.join(OUT_DIR, "umap_coords_leah_only.csv")
LEAH_JOINT_CACHE = os.path.join(OUT_DIR, "umap_coords_leah_joint.csv")
os.makedirs(OUT_DIR, exist_ok=True)

seed = 1282026
np.random.seed(seed)
random.seed(seed)

embed_dir  = "/stor/home/dhc837/ToxFilter_data/embeddings_PCA_UMAP"
LEAH_CSV   = "/stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv"
feature_cols = [f'column_{i}' for i in range(960)]

# Same skip list as PlotEmbeddingsPCA_UMAP.py (bindcraft_joint is the untested set).
skip_files = {"bindcraft_joint_embeddings.csv"}

DATASET_LABELS = {
    "GSAF_metagenomic":              "Metagenomically mined",
    "GSAF_bindcraft":                "BindCraft",
    "rfdiffusion3_joint_embeddings": "RFDiffusion3",
    "boltzgen_joint_embeddings":     "Boltzgen",
    "uniref50_sample_embeddings":    "Uniref50 (control)",
}

MPNN_YES = "MPNN used"
MPNN_NO  = "MPNN not used"
TOXIC_LBL = "Predicted toxic (BC)"

# ToxFilter BC-head predictions to overlay. Same seed/bundle/threshold for both subsets
# (LogReg, PCA300, threshold 0.8316 @ 75% precision target) — see bundle_summary.csv in
# each dir. Both are included because the UMAP contains both MPNN classes; overlaying only
# the mpnn subset would make the no-MPNN points look as if they were all predicted nontoxic
# when in fact they simply had not been plotted.
PRED_DIRS = [
    "/home/dhc837/ToxicityFilter_mfix/ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04_LEAH_mpnn",
    "/home/dhc837/ToxicityFilter_mfix/ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04_LEAH_no_mpnn",
]

# tab10 index per label. Indices 0-4 reproduce the alphabetical tab10 assignment in
# PlotEmbeddingsPCA_UMAP.py exactly (BindCraft blue, Boltzgen orange, meta green,
# RFDiffusion3 red, Uniref50 purple); the two Leah classes take the next two slots.
TAB10_INDEX = {
    "BindCraft":             0,
    "Boltzgen":              1,
    "Metagenomically mined": 2,
    "RFDiffusion3":          3,
    "Uniref50 (control)":    4,
    MPNN_YES:                5,   # brown
    MPNN_NO:                 6,   # pink
}
_tab10 = plt.cm.tab10.colors
COLORS = {lbl: '#{:02x}{:02x}{:02x}'.format(*(int(c * 255) for c in _tab10[i]))
          for lbl, i in TAB10_INDEX.items()}
# Black, not the repo TOXIC red: tab10 red is already RFDiffusion3, and the overlay is only
# ~219 of 103,355 points so it needs maximum contrast against every base color.
COLORS[TOXIC_LBL] = "#000000"

LEGEND_ORDER = [MPNN_YES, MPNN_NO, TOXIC_LBL, "BindCraft", "Boltzgen", "RFDiffusion3",
                "Metagenomically mined", "Uniref50 (control)"]


def load_features(df: pl.DataFrame, source: str):
    """Drop rows with any null embedding column, return (features float32, n_dropped)."""
    clean = df.filter(pl.all_horizontal(pl.col(feature_cols).is_not_null()))
    n_dropped = len(df) - len(clean)
    if n_dropped:
        print(f"  [{source}] dropped {n_dropped} rows with null embedding values")
    return clean, clean.select(pl.col(feature_cols)).to_numpy().astype(np.float32)


def run_umap(feats, labels, ids, cache_path, tag):
    """Fit UMAP (or load cached coords) and return a polars DataFrame of coordinates."""
    if os.path.exists(cache_path):
        print(f"Loading cached UMAP coordinates ({tag}): {cache_path}")
        # ID must be forced to str: Leah global_ids are numeric but the reference
        # datasets' IDs are alphanumeric, so schema inference on the first rows
        # picks i64 and then fails partway through the file.
        return pl.read_csv(cache_path, schema_overrides={'ID': pl.Utf8})

    print(f"Running UMAP ({tag}) on {len(feats)} sequences...")
    reducer = UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
    emb = reducer.fit_transform(feats)

    df = pl.DataFrame({
        'UMAP1': emb[:, 0].tolist(),
        'UMAP2': emb[:, 1].tolist(),
        'Dataset': list(labels),
        'ID': list(ids),
    })
    df.write_csv(cache_path)
    print(f"Saved UMAP coordinates cache: {cache_path}")
    return df


def draw_order(df: pl.DataFrame) -> pl.DataFrame:
    """Order rows so the biggest reference groups are plotted first (underneath) and the
    two Leah classes are plotted last (on top).

    PlotEmbeddingsPCA_UMAP.py sorts purely largest-first. That convention is kept for the
    reference datasets, but Leah is the subject of THIS figure and only 12k of 103k points,
    so plotting it strictly by size would bury it under UniRef50 (50k) and the metagenomic
    set (28k). Leah is therefore forced to the top layer.
    """
    sizes = df.group_by('Dataset').agg(pl.len().alias('n'))
    return (
        df.join(sizes, on='Dataset')
        .with_columns(pl.col('Dataset').is_in([MPNN_YES, MPNN_NO]).alias('_leah'))
        .sort(['_leah', 'n'], descending=[False, True])
        .drop(['n', '_leah'])
    )


def toxic_layer(df: pl.DataFrame) -> pl.DataFrame:
    """Rows to redraw on top as the predicted-toxic overlay.

    Restricted to the two Leah classes: only Leah sequences were scored, and a reference
    sequence must never pick up a toxic marker through an ID coincidence.
    """
    return (
        df.filter(pl.col('Dataset').is_in([MPNN_YES, MPNN_NO]) & pl.col('ID').is_in(TOXIC_IDS))
        .with_columns(pl.lit(TOXIC_LBL).alias('Dataset'))
    )


def panel(df: pl.DataFrame, title: str):
    tox = toxic_layer(df)
    present = set(df['Dataset'].unique().to_list()) | ({TOXIC_LBL} if len(tox) else set())
    order = [lbl for lbl in LEGEND_ORDER if lbl in present]
    return (
        pln.ggplot(draw_order(df), pln.aes(x='UMAP1', y='UMAP2', color='Dataset'))
        + pln.geom_point(size=0.5, alpha=0.7)
        # Drawn last => on top of every base layer, and larger since it is a tiny minority.
        + pln.geom_point(data=tox, size=1.3, alpha=0.95)
        + pln.scale_color_manual(values=COLORS, limits=order)
        + pln.theme_bw()
        + pln.theme(figure_size=(5.25, 3.75), plot_title=pln.element_text(ha='left', x=0.02))
        + pln.labs(title=title)
        + pln.guides(color=pln.guide_legend(override_aes={'size': 4, 'alpha': 1}))
    )


# ==================== LOAD ToxFilter BC PREDICTIONS ====================
# Note on coverage: 04_predict_leah.py applies a Twist-DNA-detected filter (line 482), so
# sequences absent from the INPUT library pool are never scored. Those are library
# synthesis/representation failures, not biology, and they simply carry no overlay marker.
TOXIC_IDS: set[str] = set()
_n_scored = 0
for pred_dir in PRED_DIRS:
    pred = pl.read_csv(os.path.join(pred_dir, "predictions.csv"))
    _n_scored += len(pred)
    ids = (
        pred.filter(pl.col('pred_BC') == 1)['global_id'].cast(pl.Utf8).to_list()
    )
    TOXIC_IDS.update(ids)
    print(f"BC predictions {os.path.basename(pred_dir)}: {len(pred)} scored, "
          f"{len(ids)} predicted toxic (threshold {pred['threshold_BC'][0]:.4f})")
print(f"Total: {_n_scored} of 12000 Leah sequences scored, {len(TOXIC_IDS)} predicted toxic")

# ==================== LOAD LEAH 12k ====================
print(f"Loading Leah 12k: {LEAH_CSV}")
leah = pl.read_csv(LEAH_CSV, ignore_errors=True)
leah_clean, leah_feats = load_features(leah, "leah_12k")

leah_labels = (
    leah_clean
    .select(pl.when(pl.col('mpnn_used')).then(pl.lit(MPNN_YES)).otherwise(pl.lit(MPNN_NO)))
    .to_series()
    .to_list()
)
leah_ids = leah_clean['global_id'].cast(pl.Utf8).to_list()
print(f"  {len(leah_feats)} sequences: "
      f"{leah_labels.count(MPNN_YES)} {MPNN_YES}, {leah_labels.count(MPNN_NO)} {MPNN_NO}")

# ==================== LOAD REFERENCE DATASETS ====================
ref_blocks = []   # (friendly_label, feats, ids)
for fname in sorted(os.listdir(embed_dir)):
    if not fname.endswith('.csv') or fname in skip_files:
        continue
    stem = os.path.splitext(fname)[0]
    print(f"Loading {fname}...")
    df = pl.read_csv(os.path.join(embed_dir, fname), ignore_errors=True)
    clean, feats = load_features(df, stem)

    if 'ID' in clean.columns:
        ids = clean['ID'].cast(pl.Utf8).to_list()
    elif 'Name' in clean.columns:
        ids = clean['Name'].cast(pl.Utf8).to_list()
    else:
        ids = [f"{stem}_{i}" for i in range(len(clean))]

    ref_blocks.append((DATASET_LABELS.get(stem, stem), feats, ids))
    print(f"  Loaded {len(feats)} sequences as '{DATASET_LABELS.get(stem, stem)}'")

# ==================== PANEL A — Leah only ====================
#%%
df_a = run_umap(leah_feats, leah_labels, leah_ids, LEAH_ONLY_CACHE, "Leah only")

# ==================== PANEL B — Leah + reference datasets ====================
joint_feats  = np.vstack([leah_feats] + [f for _, f, _ in ref_blocks])
joint_labels = leah_labels + [lbl for lbl, f, _ in ref_blocks for _ in range(len(f))]
joint_ids    = leah_ids + [i for _, _, ids in ref_blocks for i in ids]
df_b = run_umap(joint_feats, joint_labels, joint_ids, LEAH_JOINT_CACHE, "Leah + references")

# ==================== PLOT ====================
#%%
p_a = panel(df_a, "A  Leah 12k library only")
p_b = panel(df_b, "B  Leah 12k + reference libraries")

p_a.save(os.path.join(OUT_DIR, "umap_leah_mpnn_panelA.png"), dpi=150, bbox_inches="tight")
p_b.save(os.path.join(OUT_DIR, "umap_leah_mpnn_panelB.png"), dpi=150, bbox_inches="tight")

# Compose.save() IGNORES width/height/bbox_inches (they land in **kwargs and are dropped);
# the figure size comes from the theme of the last plot in the composition, and savefig is
# called with no bbox_inches. So the full-composition size must be set via a theme, and it
# must be large enough that nothing is clipped.
combined = (p_a | p_b) + pln.theme(figure_size=(12.5, 4.0))
combined.save(os.path.join(OUT_DIR, "umap_leah_mpnn_2panel.png"), dpi=150)
print(f"Wrote {OUT_DIR}/umap_leah_mpnn_2panel.png (+ panelA/panelB)")

# %%
