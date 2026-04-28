"""
NaturalnessClassification/umap_neighbors_sweep.py

Sweeps UMAP n_neighbors over [4, 5, 6, 8, 10, 12, 16, 20] for three min_dist
values (0.01, 0.1, 0.5), producing one 2x4 panel figure per min_dist.

Data: identical to the UMAP section of PlotEmbeddingsPCA_UMAP.py —
      additional embedding CSVs only (embeddingsNaturalness.csv excluded).

Usage (from repo root or script directory):
    python NaturalnessClassification/umap_neighbors_sweep.py

Output: NaturalnessClassification/outputs/neighbors_sweep/
    umap_sweep_mindist0p01.png
    umap_sweep_mindist0p1.png
    umap_sweep_mindist0p5.png

24 UMAP runs total — expect ~10–30 min depending on dataset size.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from tqdm import tqdm
from umap import UMAP

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))

# ── config (mirrors PlotEmbeddingsPCA_UMAP.py) ────────────────────────────────
EMBED_DIR = "/stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings"
OUT_DIR   = str(Path(__file__).resolve().parent / "outputs" / "neighbors_sweep")

N_NEIGHBORS_LIST = [4, 5, 6, 8, 10, 12, 16, 20]
MIN_DIST_LIST    = [0.01, 0.1, 0.5]

SKIP_FILES    = {"embeddingsNaturalness.csv", "synthetic_pdb_embeddings.csv",
                 "combined_bindcraft.csv", "BC_R1_embeddings.csv"}
SKIP_PREFIXES = ("cdhit90",)
FEATURE_COLS  = [f"column_{i}" for i in range(960)]

DATASET_LABELS = {
    "30kembeddings":              "Metagenomically mined",
    "merged_BindCraft":           "BindCraft",
    "combined_RFDiffusion3":      "RFDiffusion3",
    "combined_boltzgen":          "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50 (control)",
}

# ── load embeddings ───────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)


umap_raw = []
for fname in sorted(os.listdir(EMBED_DIR)):
    if not fname.endswith(".csv") or fname in SKIP_FILES or fname.startswith(SKIP_PREFIXES):
        continue
    label = os.path.splitext(fname)[0]
    print(f"Loading {fname} ...")
    df = pl.read_csv(os.path.join(EMBED_DIR, fname), ignore_errors=True)
    df = df.filter(pl.all_horizontal(pl.col(FEATURE_COLS).is_not_null()))
    feats = df.select(pl.col(FEATURE_COLS)).to_numpy()
    umap_raw.append((label, feats))
    print(f"  {len(feats):,} sequences as '{DATASET_LABELS.get(label, label)}'")

if not umap_raw:
    raise RuntimeError("No embedding CSVs found.")

all_feats  = np.vstack([f for _, f in umap_raw])
all_labels = np.concatenate(
    [[DATASET_LABELS.get(name, name)] * len(f) for name, f in umap_raw]
)
print(f"\nTotal: {len(all_feats):,} sequences across {len(umap_raw)} dataset(s)\n")

# ── shared color map ──────────────────────────────────────────────────────────
dataset_order = sorted(set(all_labels))
palette   = plt.cm.tab10.colors
color_map = {ds: palette[i % len(palette)] for i, ds in enumerate(dataset_order)}

# ── sweep ─────────────────────────────────────────────────────────────────────
outer = tqdm(MIN_DIST_LIST, desc="min_dist", position=0)
for min_dist in outer:
    outer.set_description(f"min_dist={min_dist}")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    inner = tqdm(zip(axes.flatten(), N_NEIGHBORS_LIST), desc="  n_neighbors",
                 total=len(N_NEIGHBORS_LIST), position=1, leave=False)
    for ax, n_nbrs in inner:
        inner.set_description(f"  n_neighbors={n_nbrs}")
        emb = UMAP(
            n_components=2,
            n_neighbors=n_nbrs,
            min_dist=min_dist,
            verbose=False,
        ).fit_transform(all_feats)

        for ds in dataset_order:
            mask = all_labels == ds
            ax.scatter(
                emb[mask, 0], emb[mask, 1],
                s=1, alpha=0.5, color=color_map[ds],
                label=ds, rasterized=True,
            )

        ax.set_title(f"n = {n_nbrs}", fontsize=10, pad=4)
        ax.set_xlabel("UMAP 1", fontsize=7)
        ax.set_ylabel("UMAP 2", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    # single shared legend below the panels
    handles, leg_labels = axes.flatten()[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="lower center",
        ncol=len(dataset_order),
        fontsize=9,
        markerscale=6,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        f"UMAP  —  min_dist = {min_dist}",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, f"umap_sweep_mindist{str(min_dist).replace('.', 'p')}.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    tqdm.write(f"Saved: {out_path}")

print("Done.")