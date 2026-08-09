"""
ToxNatFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py

Figure 2b, step 1 of 2 — COMPUTE ONLY.

Loads the split CSVs, drops uniref and unlabeled rows, fits PCA over the 960-d ESMC
embeddings, and writes the first two components plus the two labellings to a small CSV.
The figure itself is rendered by R:

    python ToxNatFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py   # this script -> pca_coords.csv
    Rscript R_scripts/plot_Fig2_PCA.R                           # -> pca_combined.png

Why the split: PCA stays in Python so the published coordinates are unchanged (re-running
prcomp in R risks component sign flips and LAPACK differences), and R only has to read a
~2 MB coordinate table instead of ~380 MB of 960-column embeddings.

History: this script used to render the figure itself, first via plotly (dropped 2026-08-04
— plotly's static export needs kaleido, which since v1 drives a real headless Chrome and
hung indefinitely at 0% CPU on this host) and then briefly via plotnine.
"""

import argparse
import os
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



# ==================== CONFIGURATION ====================
_REPO = _find_repo_root()
import sys as _sys
_sys.path.insert(0, str(_REPO))
from data_paths import splits_dir  # noqa: E402

SPLITS_DIR = str(splits_dir(5132026))
# Anchored to the repo root on purpose, NOT relative to cwd: R_scripts/plot_Fig2_PCA.R has
# to find this directory too, and a cwd-relative default silently put the two steps in
# different places (which is also how earlier figures ended up in the wrong checkout).
OUTPUT_DIR = str(_find_repo_root() / "ToxNatFilterPipeline" / "outputs/Fig2_PCA_embeddings")
SEED       = 5022026
N_PCA      = 20
N_EMBED_DIMS = 960
# =======================================================

import numpy as np
import pandas as pd
import polars as pl
from sklearn.decomposition import PCA

_parser = argparse.ArgumentParser()
_parser.add_argument('--splits-dir', default=SPLITS_DIR)
_parser.add_argument('--output-dir', default=OUTPUT_DIR)
_args, _ = _parser.parse_known_args()
SPLITS_DIR = _args.splits_dir
OUTPUT_DIR = _args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

_sentinel_csv = _find_repo_root() / "ToxNatFilterPipeline" / "sentinel_ids.csv"
HIT_IDS = set(pl.read_csv(_sentinel_csv)['ID'].to_list())

DISPLAY_NAMES = {
    'nontoxic': 'Nontoxic', 'toxic': 'Toxic',
    'metagenomic': 'Metagenomic', 'bindcraft': 'BindCraft',
}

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

out = pd.DataFrame({
    "ID":       ids_all,
    "PC1":      X_pca[:, 0],
    "PC2":      X_pca[:, 1],
    "Toxicity": [DISPLAY_NAMES[t] for t in tox_labels],
    "Library":  [DISPLAY_NAMES[l] for l in lib_labels],
    "is_hit":   [i in HIT_IDS for i in ids_all],
})

coords_path = os.path.join(OUTPUT_DIR, "pca_coords.csv")
out.to_csv(coords_path, index=False)

# The axis labels carry the variance explained, so R must not have to recompute it.
meta_path = os.path.join(OUTPUT_DIR, "pca_meta.csv")
pd.DataFrame([{"pc1_var_pct": round(float(var_exp[0]), 1),
               "pc2_var_pct": round(float(var_exp[1]), 1),
               "n_sequences": int(len(out)),
               "splits_dir":  SPLITS_DIR}]).to_csv(meta_path, index=False)

print(f"\nSaved: {coords_path}  ({len(out):,} rows)")
print(f"Saved: {meta_path}  (PC1 {var_exp[0]:.1f}%, PC2 {var_exp[1]:.1f}%)")
print("\nNow render the figure:  Rscript R_scripts/plot_Fig2_PCA.R")
