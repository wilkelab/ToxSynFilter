"""
ToxNatFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py

Sweeps UMAP n_neighbors over [4, 5, 6, 8, 10, 12, 16, 20] for three min_dist
values (0.01, 0.1, 0.5), producing one 2x4 panel figure per min_dist.

Data: identical to the UMAP section of PlotEmbeddingsPCA_UMAP.py —
      additional embedding CSVs only (embeddingsNaturalness.csv excluded).

Usage (from repo root or script directory):
    python ToxNatFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py

Output: ToxNatFilterPipeline/outputs/neighbors_sweep/
    umap_sweep_mindist0p01.png
    umap_sweep_mindist0p1.png
    umap_sweep_mindist0p5.png

24 UMAP runs total — expect ~10–30 min depending on dataset size.
"""

import csv
import os
import sys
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



import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from umap import UMAP

_repo_root = _find_repo_root()
sys.path.insert(0, str(_repo_root))
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402

# ── config (mirrors PlotEmbeddingsPCA_UMAP.py) ────────────────────────────────
EMBED_DIR = str(EMBEDDINGS_PCA_UMAP)
OUT_DIR   = str(_find_repo_root() / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep")

N_NEIGHBORS_LIST = [4, 5, 6, 8, 10, 12, 16, 20]
MIN_DIST_LIST    = [0.01, 0.1, 0.5]

SKIP_FILES    = {"bindcraft_joint_embeddings.csv"}
SKIP_PREFIXES = ()
FEATURE_COLS  = [f"column_{i}" for i in range(960)]

DATASET_LABELS = {
    "GSAF_metagenomic":           "Metagenomically mined",
    "GSAF_bindcraft":             "BindCraft",
    "rfdiffusion3_joint_embeddings":      "RFDiffusion3",
    "boltzgen_joint_embeddings":          "Boltzgen",
    "uniref50_sample_embeddings": "Uniref50 (control)",
}

# ID column name per file stem (fallback: f"{label}_{i}")     "merged_BindCraft":           "ID",
ID_COLS = {
    "GSAF_bindcraft":             "ID",
    "boltzgen_joint_embeddings":          "design_id",
    "rfdiffusion3_joint_embeddings":      "design_id",
    "GSAF_metagenomic":           "ID",
    "uniref50_sample_embeddings": "ID",
}

# canonical UMAP used for the overlap report (separate from the sweep)
REPORT_N_NEIGHBORS_UMAP = 10
REPORT_MIN_DIST_UMAP    = 0.1
REPORT_RANDOM_STATE     = 0    # seeded so the CSV is reproducible
REPORT_KNN_K            = 10   # nearest neighbors in 2-D to inspect per sequence

NATURAL_DATASETS   = {"Metagenomically mined", "Uniref50 (control)"}
SYNTHETIC_DATASETS = {"BindCraft", "Boltzgen", "RFDiffusion3"}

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
    id_col = ID_COLS.get(label)
    if id_col and id_col in df.columns:
        ids = [str(v) for v in df[id_col].to_list()]
    else:
        ids = [f"{label}_{i}" for i in range(len(feats))]
    umap_raw.append((label, feats, ids))
    print(f"  {len(feats):,} sequences as '{DATASET_LABELS.get(label, label)}'")

if not umap_raw:
    raise RuntimeError("No embedding CSVs found.")

all_feats  = np.vstack([f for _, f, _ in umap_raw])
all_labels = np.concatenate(
    [[DATASET_LABELS.get(name, name)] * len(f) for name, f, _ in umap_raw]
)
all_ids = np.array([sid for _, _, ids in umap_raw for sid in ids])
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

# ── overlap report ─────────────────────────────────────────────────────────────
print(
    f"\nRunning canonical UMAP for overlap report "
    f"(n_neighbors={REPORT_N_NEIGHBORS_UMAP}, min_dist={REPORT_MIN_DIST_UMAP}, "
    f"random_state={REPORT_RANDOM_STATE}) ..."
)
report_emb = UMAP(
    n_components=2,
    n_neighbors=REPORT_N_NEIGHBORS_UMAP,
    min_dist=REPORT_MIN_DIST_UMAP,
    random_state=REPORT_RANDOM_STATE,
    verbose=False,
).fit_transform(all_feats)

print(f"Computing {REPORT_KNN_K}-NN in 2-D UMAP space ...")
nn_model = NearestNeighbors(n_neighbors=REPORT_KNN_K + 1, algorithm="auto")
nn_model.fit(report_emb)
_, nn_indices = nn_model.kneighbors(report_emb)

ds_col_names = {
    ds: "nn_" + ds.replace(" ", "_").replace("(", "").replace(")", "").rstrip("_")
    for ds in dataset_order
}

rows = []
for i, (seq_id, src_ds) in enumerate(zip(all_ids, all_labels)):
    neighbor_ds = all_labels[nn_indices[i, 1:]]  # exclude self
    nn_counts = {ds: int((neighbor_ds == ds).sum()) for ds in dataset_order}
    natural_nn   = sum(nn_counts[ds] for ds in NATURAL_DATASETS   if ds in nn_counts)
    synthetic_nn = sum(nn_counts[ds] for ds in SYNTHETIC_DATASETS if ds in nn_counts)
    crosses = (
        (src_ds in SYNTHETIC_DATASETS and natural_nn > 0) or
        (src_ds in NATURAL_DATASETS   and synthetic_nn > 0)
    )
    row = {
        "seq_id":                          seq_id,
        "source_dataset":                  src_ds,
        "umap1":                           round(float(report_emb[i, 0]), 4),
        "umap2":                           round(float(report_emb[i, 1]), 4),
        "natural_nn_count":                natural_nn,
        "synthetic_nn_count":              synthetic_nn,
        "crosses_natural_synthetic_boundary": crosses,
    }
    for ds in dataset_order:
        row[ds_col_names[ds]] = nn_counts.get(ds, 0)
    rows.append(row)

report_path = os.path.join(OUT_DIR, "umap_overlap_report.csv")
fieldnames = list(rows[0].keys())
with open(report_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved overlap report ({len(rows):,} rows): {report_path}")