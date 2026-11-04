"""Render UMAP n_neighbors sweep panels and the per-sequence overlap reports.

Fits every uncached (min_dist, n_neighbors) pair from MIN_DIST_LIST x N_NEIGHBORS_LIST and
saves one panel figure per min_dist; the min_dist=0.1 figure is the manuscript supplemental.
The sweep fits are unseeded, so a refit lands on different coordinates -- keep the caches if
you need the published panel. --replot redraws from cache; --recompute refits.

--report-only writes one overlap report per requested seed and skips the sweep. An existing
report is never overwritten without --force-report, because downstream analysis reads these
CSVs.
Plots and overlap reports go to ToxSynFilterPipeline/outputs/neighbors_sweep/; the tracked
coordinate cache is read from paper/data/figure_inputs/neighbors_sweep/umap_sweep_cache/.

Three different numbers here are all called "n_neighbors":
  N_NEIGHBORS_LIST         UMAP n_neighbors values swept for the panels (4-20).
  REPORT_N_NEIGHBORS_UMAP  UMAP n_neighbors for the report fit (15); report
                           filenames abbreviate it as "nn15".
  REPORT_KNN_K             how many 2-D neighbours are counted per sequence in
                           the report (10). Every neighbour count in the report
                           CSV is out of 10, not out of 15.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

from data_paths import REPO as _REPO


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import polars as pl
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from umap import UMAP

sys.path.insert(0, str(_REPO))
from colors import UMAP_DATASET_COLORS  # noqa: E402
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402

# ── config ────────────────────────────────────────────────────────────────────
EMBED_DIR = str(EMBEDDINGS_PCA_UMAP)
OUT_DIR   = _REPO / "ToxSynFilterPipeline" / "outputs" / "neighbors_sweep"
CACHE_DIR = _REPO / "paper/data/figure_inputs" / "neighbors_sweep" / "umap_sweep_cache"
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

# ID column name per file stem (fallback: f"{label}_{i}").
ID_COLS = {
    "GSAF_bindcraft":             "ID",
    "boltzgen_joint_embeddings":          "design_id",
    "rfdiffusion3_joint_embeddings":      "design_id",
    "GSAF_metagenomic":           "ID",
    "uniref50_sample_embeddings": "ID",
}

# Draw order: first entry drawn first = bottom layer, so the two large natural sets sit
# under the three synthetic ones.
DRAW_ORDER = ["Uniref50 (control)", "Metagenomically mined",
              "RFDiffusion3", "Boltzgen", "BindCraft"]
# Legend order is the reverse of DRAW_ORDER, so the synthetic sets are listed first.
LEGEND_ORDER = ["BindCraft", "Boltzgen", "RFDiffusion3",
                "Metagenomically mined", "Uniref50 (control)"]

POINT_SIZE  = 0.6
POINT_ALPHA = 0.35

# UMAP n_neighbors for the overlap-report fit; the "nn15" in report filenames.
REPORT_N_NEIGHBORS_UMAP = 15
REPORT_MIN_DIST_UMAP    = 0.1
REPORT_RANDOM_STATE     = 0    # seeded so the CSV is reproducible
REPORT_KNN_K            = 10   # nearest neighbors in 2-D to inspect per sequence
# random_state values for the report fit; seed 0 is the canonical one. Seeds 1-9 show how
# far the lookalike sets move under a different UMAP draw. They re-analyse the same
# sequences with the same labels, so their spread is not an experimental error bar.
REPORT_SEEDS            = list(range(10))

NATURAL_DATASETS   = {"Metagenomically mined", "Uniref50 (control)"}
SYNTHETIC_DATASETS = {"BindCraft", "Boltzgen", "RFDiffusion3"}


def _md_tag(min_dist):
    """0.01 -> 'mindist0p01'."""
    return f"mindist{str(min_dist).replace('.', 'p')}"


def _coords_path(min_dist, n_nbrs):
    return CACHE_DIR / f"coords_{_md_tag(min_dist)}_nn{n_nbrs}.npy"


def _report_tag(n_nbrs, random_state):
    """Filename tag for one report fit: 'nn15_rs0' means n_neighbors=15, random_state=0."""
    return f"nn{n_nbrs}_rs{random_state}"


def _report_csv_path(n_nbrs, random_state):
    return OUT_DIR / f"umap_overlap_report_{_report_tag(n_nbrs, random_state)}.csv"


def _report_coords_path(n_nbrs, random_state):
    """Cached 2-D report coordinates, so the report CSV can be rebuilt without a refit."""
    return CACHE_DIR / f"coords_report_{_report_tag(n_nbrs, random_state)}.npy"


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
    """Read the dataset labels and sequence ids back from meta.csv in the cache dir.

    save_meta() writes that file on any run that loads the embedding CSVs. "meta" is
    short for metadata here, not metagenomic.
    """
    df = pl.read_csv(META_CSV)
    return np.array(df["dataset"].to_list()), np.array([str(v) for v in df["seq_id"].to_list()])


def save_meta(all_labels, all_ids):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"seq_id": all_ids, "dataset": all_labels}).write_csv(META_CSV)
    print(f"Cached labels: {META_CSV}  ({len(all_ids):,} rows)")


# ── plotting ──────────────────────────────────────────────────────────────────
def plot_sweep(min_dist, n_neighbors_list, all_labels):
    """One 4-column panel grid for a single min_dist, drawn only from cached coordinates."""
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
        # Axis titles only on the outer edge.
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
def write_overlap_report(all_feats, all_labels, all_ids,
                         n_neighbors=REPORT_N_NEIGHBORS_UMAP,
                         random_state=REPORT_RANDOM_STATE,
                         report_path=None):
    """Write the per-sequence neighbour table for one seeded report UMAP.

    Called once per replicate seed. Reuses that seed's cached coordinates when present,
    otherwise fits and caches them, then counts each sequence's REPORT_KNN_K nearest
    neighbours in the 2-D embedding. ``report_path`` defaults to _report_csv_path().
    """

    if report_path is None:
        report_path = _report_csv_path(n_neighbors, random_state)
    t0 = time.time()
    print(
        f"\nRunning canonical UMAP for overlap report "
        f"(n_neighbors={n_neighbors}, min_dist={REPORT_MIN_DIST_UMAP}, "
        f"random_state={random_state}) ..."
    )
    coords_path = _report_coords_path(n_neighbors, random_state)
    if coords_path.exists():
        report_emb = np.load(coords_path)
        print(f"  reusing cached embedding {coords_path.name}")
    else:
        report_emb = UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=REPORT_MIN_DIST_UMAP,
            random_state=random_state,
            verbose=False,
        ).fit_transform(all_feats)
        np.save(coords_path, np.asarray(report_emb, dtype=np.float32))
        print(f"  fit in {time.time() - t0:.1f}s, cached {coords_path.name}")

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

    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved overlap report ({len(rows):,} rows): {report_path}")
    return report_path


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-dist", nargs="+", type=float, default=MIN_DIST_LIST,
                    help="min_dist values to compute/plot (default: all three).")
    ap.add_argument("--n-neighbors", nargs="+", type=int, default=N_NEIGHBORS_LIST)
    ap.add_argument("--replot", action="store_true",
                    help="Draw from the cache only; never fit a UMAP or read the "
                         "embedding CSVs. A min_dist whose cache is incomplete is "
                         "skipped with a notice.")
    ap.add_argument("--recompute", action="store_true",
                    help="Refit every requested UMAP even if it is already cached.")
    ap.add_argument("--force-report", action="store_true",
                    help="Regenerate the overlap report(s) even if the CSVs already exist. "
                         "They are a downstream INPUT (lookalike analysis) -- overwriting "
                         "them moves those figures.")
    ap.add_argument("--report-n-neighbors", type=int, default=REPORT_N_NEIGHBORS_UMAP,
                    help=f"n_neighbors for the overlap-report UMAP "
                         f"(default {REPORT_N_NEIGHBORS_UMAP}, matching every other "
                         f"manuscript UMAP).")
    ap.add_argument("--report-seeds", nargs="+", type=int, default=REPORT_SEEDS,
                    help="random_state values for the report UMAP. The first is canonical; "
                         "the rest are replicates (default: 0-9).")
    ap.add_argument("--report-only", action="store_true",
                    help="Only build the overlap report(s): skip the sweep fits and skip "
                         "replotting. Use this to add replicate seeds cheaply.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    todo = [] if args.report_only else [
        (md, nn) for md in args.min_dist for nn in args.n_neighbors
        if args.recompute or not _coords_path(md, nn).exists()]

    # One report per requested seed; a seed whose CSV already exists is skipped unless
    # --force-report.
    report_todo = [s for s in args.report_seeds
                   if args.force_report
                   or not _report_csv_path(args.report_n_neighbors, s).exists()]
    if args.replot:
        report_todo = []

    if args.replot:
        # Only the min_dist=0.1 grid is cached in the repo, so draw whichever grids are
        # complete and name the rest rather than requiring all of MIN_DIST_LIST.
        complete = [md for md in args.min_dist
                    if all(_coords_path(md, nn).exists() for nn in args.n_neighbors)]
        if not complete:
            missing = ", ".join(_coords_path(md, nn).name for md, nn in todo)
            sys.exit(f"--replot but no min_dist grid is fully cached. Missing: {missing}")
        incomplete = [md for md in args.min_dist if md not in complete]
        if incomplete:
            print(f"--replot: min_dist {incomplete} skipped, their cache is incomplete; "
                  f"run without --replot to fit them.\n")
        args.min_dist = complete
        todo = []                       # --replot never fits
        if not META_CSV.exists():
            sys.exit(f"--replot but {META_CSV} is missing; run once without --replot.")

    # A cached report embedding means that seed needs no features, only the kNN pass.
    need_feats = bool(todo) or any(
        not _report_coords_path(args.report_n_neighbors, s).exists() for s in report_todo)
    if need_feats:
        all_feats, all_labels, all_ids = load_embeddings()
        save_meta(all_labels, all_ids)
    else:
        all_feats = None
        all_labels, all_ids = load_meta()
        print(f"Using cached coordinates for {len(all_labels):,} sequences "
              f"(no embedding CSVs read).\n")

    # No random_state here: UMAP only multithreads when unseeded. A refit therefore gives
    # different coordinates, so the cached .npy files are the only way to redraw a panel.
    for md, nn in tqdm(todo, desc="UMAP fits"):
        emb = UMAP(n_components=2, n_neighbors=nn, min_dist=md, verbose=False)\
            .fit_transform(all_feats)
        np.save(_coords_path(md, nn), np.asarray(emb, dtype=np.float32))
        tqdm.write(f"  cached {_coords_path(md, nn).name}")

    if not args.report_only:
        for md in args.min_dist:
            plot_sweep(md, args.n_neighbors, all_labels)

    for s in report_todo:
        write_overlap_report(all_feats, all_labels, all_ids,
                             n_neighbors=args.report_n_neighbors, random_state=s)
    skipped = [s for s in args.report_seeds if s not in report_todo]
    if skipped and not args.replot:
        print(f"\nSkipping overlap-report seeds {skipped}: their CSVs already exist.\n"
              f"  They feed analyze_lookalike_toxicity.py and the lookalike log2FC "
              f"supplemental,\n  so they are not silently recomputed. Use --force-report "
              f"to overwrite.")
    print("Done.")


if __name__ == "__main__":
    main()
