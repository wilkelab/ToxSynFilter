"""
ToxNatFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py

Sweeps UMAP n_neighbors over [4, 5, 6, 8, 10, 12, 16, 20] for three min_dist
values (0.01, 0.1, 0.5), producing one 2x4 panel figure per min_dist.

The **min_dist = 0.1 panel is the canonical supplemental**; the other two are kept as
the sensitivity context it is read against. All three use the shared library palette
(colors.UMAP_DATASET_COLORS), so a dataset is the same colour here, in Fig 4b and in
umap_before_after_clustering.py.

Data: identical to the UMAP section of PlotEmbeddingsPCA_UMAP.py —
      additional embedding CSVs only (embeddingsNaturalness.csv excluded).

Coordinate cache
----------------
Every (min_dist, n_neighbors) UMAP is cached under CACHE_DIR as an N x 2 .npy next to
one meta.csv holding the sequence IDs and dataset labels. A cached sweep replots in
seconds and never touches the ~1 GB of embedding CSVs:

    python umap_neighbors_sweep.py --replot                 # figures only, from cache
    python umap_neighbors_sweep.py --min-dist 0.1           # compute/plot one condition
    python umap_neighbors_sweep.py --recompute              # ignore the cache, refit all

UMAP is run **unseeded** here (as it always has been), so it is multi-threaded and the
coordinates are not bit-reproducible across runs. The cache is what makes the published
panel reproducible: keep it, and the figure can always be redrawn from the exact
coordinates it was made from.

The overlap report (umap_overlap_report.csv) is NOT regenerated when it already exists.
It is an *input* to analyze_lookalike_toxicity.py -> summarize_overlap_report.py and to
the lookalike log2FC supplemental, so silently recomputing it would redefine the
lookalike sets underneath figures that are already collected. Pass --force-report to
overwrite it deliberately.

Usage (from repo root or script directory):
    python ToxNatFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py

Output: ToxNatFilterPipeline/outputs/neighbors_sweep/
    umap_sweep_mindist0p01.png
    umap_sweep_mindist0p1.png      <- canonical supplemental
    umap_sweep_mindist0p5.png

24 UMAP runs total on a cold cache — expect hours, so launch it in tmux.
"""

import argparse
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
import matplotlib.lines as mlines
import numpy as np
import polars as pl
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from umap import UMAP

_REPO = _find_repo_root()
sys.path.insert(0, str(_REPO))
from colors import UMAP_DATASET_COLORS  # noqa: E402
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402

# ── config (mirrors PlotEmbeddingsPCA_UMAP.py) ────────────────────────────────
EMBED_DIR = str(EMBEDDINGS_PCA_UMAP)
OUT_DIR   = _REPO / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep"
CACHE_DIR = OUT_DIR / "umap_sweep_cache"
META_CSV  = CACHE_DIR / "meta.csv"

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

# Draw order: first entry drawn first = bottom layer, so the two large natural sets sit
# under the three synthetic ones. Same stacking as Fig 4b.
DRAW_ORDER = ["Uniref50 (control)", "Metagenomically mined",
              "RFDiffusion3", "Boltzgen", "BindCraft"]
# Legend order is decoupled from the draw order so reordering one cannot change the other.
LEGEND_ORDER = ["BindCraft", "Boltzgen", "RFDiffusion3",
                "Metagenomically mined", "Uniref50 (control)"]

POINT_SIZE  = 0.6
POINT_ALPHA = 0.35

# canonical UMAP used for the overlap report (separate from the sweep)
REPORT_N_NEIGHBORS_UMAP = 10
REPORT_MIN_DIST_UMAP    = 0.1
REPORT_RANDOM_STATE     = 0    # seeded so the CSV is reproducible
REPORT_KNN_K            = 10   # nearest neighbors in 2-D to inspect per sequence

NATURAL_DATASETS   = {"Metagenomically mined", "Uniref50 (control)"}
SYNTHETIC_DATASETS = {"BindCraft", "Boltzgen", "RFDiffusion3"}


def _md_tag(min_dist):
    """0.01 -> 'mindist0p01'. Matches the historical output filenames."""
    return f"mindist{str(min_dist).replace('.', 'p')}"


def _coords_path(min_dist, n_nbrs):
    return CACHE_DIR / f"coords_{_md_tag(min_dist)}_nn{n_nbrs}.npy"


# ── load embeddings ───────────────────────────────────────────────────────────
def load_embeddings():
    """Return (features, dataset labels, sequence ids) concatenated across the CSVs."""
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
    return all_feats, all_labels, all_ids


def load_meta():
    """Sequence ids + dataset labels from the cache (written on the first compute run)."""
    df = pl.read_csv(META_CSV)
    return np.array(df["dataset"].to_list()), np.array([str(v) for v in df["seq_id"].to_list()])


def save_meta(all_labels, all_ids):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"seq_id": all_ids, "dataset": all_labels}).write_csv(META_CSV)
    print(f"Cached labels: {META_CSV}  ({len(all_ids):,} rows)")


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_sweep(min_dist, n_neighbors_list, all_labels):
    """One 2x4 panel figure for a single min_dist, drawn entirely from cached coords."""
    apply_style()
    ncol = 4
    nrow = int(np.ceil(len(n_neighbors_list) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.008, 1.05 * 7.008 / ncol * nrow + 0.6))
    axes = np.atleast_1d(axes).flatten()

    for i, (ax, n_nbrs) in enumerate(zip(axes, n_neighbors_list)):
        emb = np.load(_coords_path(min_dist, n_nbrs))
        if len(emb) != len(all_labels):
            raise RuntimeError(
                f"{_coords_path(min_dist, n_nbrs)} has {len(emb):,} rows but meta.csv has "
                f"{len(all_labels):,}. The input CSVs changed since the cache was written "
                f"-- rerun with --recompute."
            )
        for ds in DRAW_ORDER:
            mask = all_labels == ds
            if not mask.any():
                continue
            ax.scatter(
                emb[mask, 0], emb[mask, 1],
                s=POINT_SIZE, alpha=POINT_ALPHA, color=UMAP_DATASET_COLORS[ds],
                rasterized=True,
            )
        ax.set_title(f"n = {n_nbrs}", fontsize=FS["subtitle"], pad=3)
        # Axis titles only on the outer edge: eight copies of "UMAP 1"/"UMAP 2" at 8 pt
        # is more text than data on panels this size.
        if i % ncol == 0:
            ax.set_ylabel("UMAP 2", fontsize=FS["axis"])
        if i // ncol == nrow - 1:
            ax.set_xlabel("UMAP 1", fontsize=FS["axis"])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[len(n_neighbors_list):]:
        ax.set_visible(False)

    # Proxy handles: the scatter markers are 0.6 pt and invisible at legend scale.
    handles = [
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=4,
                      color=UMAP_DATASET_COLORS[ds], label=ds)
        for ds in LEGEND_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=FS["legend"], frameon=False)
    fig.suptitle(f"UMAP — min_dist = {min_dist}", fontsize=FS["title"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))

    stem = OUT_DIR / f"umap_sweep_{_md_tag(min_dist)}"
    w, h = save_figure(fig, stem, width_class="two_col")
    plt.close(fig)
    print(f"Saved: {stem}.png  ({w:.2f} x {h:.2f} in)")


# ── overlap report ────────────────────────────────────────────────────────────
def write_overlap_report(all_feats, all_labels, all_ids):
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

    dataset_order = sorted(set(all_labels))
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

    report_path = OUT_DIR / "umap_overlap_report.csv"
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved overlap report ({len(rows):,} rows): {report_path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-dist", nargs="+", type=float, default=MIN_DIST_LIST,
                    help="min_dist values to compute/plot (default: all three).")
    ap.add_argument("--n-neighbors", nargs="+", type=int, default=N_NEIGHBORS_LIST)
    ap.add_argument("--replot", action="store_true",
                    help="Draw from the cache only; never fit a UMAP or read the "
                         "embedding CSVs. Fails if a required cache file is missing.")
    ap.add_argument("--recompute", action="store_true",
                    help="Refit every requested UMAP even if it is already cached.")
    ap.add_argument("--force-report", action="store_true",
                    help="Regenerate umap_overlap_report.csv. It is a downstream INPUT "
                         "(lookalike analysis) -- overwriting it moves those figures.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    todo = [(md, nn) for md in args.min_dist for nn in args.n_neighbors
            if args.recompute or not _coords_path(md, nn).exists()]
    report_path = OUT_DIR / "umap_overlap_report.csv"
    want_report = args.force_report or (not report_path.exists() and not args.replot)

    if args.replot:
        if todo:
            missing = ", ".join(_coords_path(md, nn).name for md, nn in todo)
            sys.exit(f"--replot but these cache files are missing: {missing}")
        if not META_CSV.exists():
            sys.exit(f"--replot but {META_CSV} is missing; run once without --replot.")

    need_feats = bool(todo) or want_report
    if need_feats:
        all_feats, all_labels, all_ids = load_embeddings()
        save_meta(all_labels, all_ids)
    else:
        all_feats = None
        all_labels, all_ids = load_meta()
        print(f"Using cached coordinates for {len(all_labels):,} sequences "
              f"(no embedding CSVs read).\n")

    # ── sweep ─────────────────────────────────────────────────────────────────
    # Unseeded on purpose: random_state forces UMAP single-threaded, and on 91k x 960
    # that turns a sweep into an overnight job. The cache carries reproducibility.
    for md, nn in tqdm(todo, desc="UMAP fits"):
        emb = UMAP(n_components=2, n_neighbors=nn, min_dist=md, verbose=False)\
            .fit_transform(all_feats)
        np.save(_coords_path(md, nn), np.asarray(emb, dtype=np.float32))
        tqdm.write(f"  cached {_coords_path(md, nn).name}")

    for md in args.min_dist:
        plot_sweep(md, args.n_neighbors, all_labels)

    if want_report:
        write_overlap_report(all_feats, all_labels, all_ids)
    elif report_path.exists():
        print(f"\nSkipping overlap report: {report_path} already exists.\n"
              f"  It feeds analyze_lookalike_toxicity.py and the lookalike log2FC "
              f"supplemental,\n  so it is not silently recomputed. Use --force-report "
              f"to overwrite it.")
    print("Done.")


if __name__ == "__main__":
    main()
