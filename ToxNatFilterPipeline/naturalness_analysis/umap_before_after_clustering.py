"""
ToxNatFilterPipeline/naturalness_analysis/umap_before_after_clustering.py

Shows how MMseqs2 clustering reduces redundancy:
  BEFORE: UMAP of all sequences in INPUT_CSV + UNIREF_CSV
  AFTER:  UMAP of only the cluster representatives

Both panels are colored by library origin (bindcraft / metagenomic / uniref).

Revived from the archived holdoutDoubleFilter_paper/ copy. Two changes vs. that
version: the default input is the mfix-corrected df_original (matching
ToxNatFilterPipeline/data_prep/00_cluster_and_split.py), and typography/saving go through
figures.figure_style instead of hard-coded fontsize= values.

Usage:
    python umap_before_after_clustering.py
    python umap_before_after_clustering.py --show-hits
    python umap_before_after_clustering.py --recompute        # ignore the coords cache
"""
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



_REPO = _find_repo_root()

import argparse
import os
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from umap import UMAP

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from colors import UMAP_DATASET_COLORS
from data_paths import DF_ORIGINAL, UNIREF_EMBEDDINGS  # noqa: E402

# ── config ────────────────────────────────────────────────────────────────────
INPUT_CSV        = str(DF_ORIGINAL)  # mfix-corrected (BC MM fix)
UNIREF_CSV       = str(UNIREF_EMBEDDINGS)
OUT_DIR          = _REPO / "ToxNatFilterPipeline/outputs/PCA_UMAP"
COORDS_CACHE     = OUT_DIR / "umap_coords_before_after_clustering.csv"
FIG_STEM         = OUT_DIR / "umap_before_after_clustering"
BINDCRAFT_PREFIX = "T0"
MIN_SEQ_ID       = 0.30
COVERAGE         = 0.80
N_PCA            = 50
UMAP_NEIGHBORS   = 15
UMAP_MIN_DIST    = 0.1
UMAP_SEED        = 1282026
POINT_SIZE       = 1
POINT_ALPHA      = 0.4
MMSEQS_THREADS   = os.cpu_count()

# Functional hits — confirmed nontoxic, inhibitory activity
HIT_IDS   = {"T08A0445", "T08A0263", "T08A0152", "T03A0593"}
HIT_COLOR = "#FFD700"   # gold
HIT_SIZE  = 8

EMBED_COLS = [f"column_{i}" for i in range(960)]

# Legend text is the key into the shared palette, so this panel names and colours each
# library exactly as Fig 4b and the n_neighbors sweep do. The three source_class values
# below are this script's internal codes; the display labels are what the reader sees.
# Legend order, matching umap_neighbors_sweep.py: synthetic first, then the two natural
# sets. It does NOT set the draw order -- scatter_panel draws largest group first so the
# small ones stay visible.
SOURCE_ORDER  = ["bindcraft", "metagenomic", "uniref"]
SOURCE_LABELS = {
    "bindcraft":   "BindCraft",
    "metagenomic": "Metagenomically mined",
    "uniref":      "Uniref50 (control)",
}
SOURCE_COLORS = {src: UMAP_DATASET_COLORS[lbl] for src, lbl in SOURCE_LABELS.items()}
# ─────────────────────────────────────────────────────────────────────────────


def load_and_combine(input_csv, uniref_csv):
    print("Loading INPUT_CSV ...")
    df = pl.read_csv(input_csv, ignore_errors=True)
    df = df.filter(~pl.any_horizontal(pl.col(EMBED_COLS).is_null()))
    df = df.filter(~pl.col("ID").str.contains(r"^F\d"))
    seq_col = next(c for c in ["Protein_Sequence", "Protein", "sequence"] if c in df.columns)
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})
    if "source_class" not in df.columns:
        df = df.with_columns(
            pl.when(pl.col("ID").str.starts_with(BINDCRAFT_PREFIX))
            .then(pl.lit("bindcraft"))
            .otherwise(pl.lit("metagenomic"))
            .alias("source_class")
        )
    df = df.select(["ID", "sequence", "source_class"] + EMBED_COLS)
    n_bc   = df.filter(pl.col("source_class") == "bindcraft").height
    n_meta = df.filter(pl.col("source_class") == "metagenomic").height
    print(f"  {len(df):,} sequences  (bindcraft={n_bc:,}, metagenomic={n_meta:,})")

    print("Loading UNIREF_CSV ...")
    df_u = pl.read_csv(uniref_csv, ignore_errors=True)
    df_u = df_u.filter(~pl.any_horizontal(pl.col(EMBED_COLS).is_null()))
    seq_col_u = next(c for c in ["Protein_Sequence", "Protein", "sequence"] if c in df_u.columns)
    if seq_col_u != "sequence":
        df_u = df_u.rename({seq_col_u: "sequence"})
    df_u = df_u.with_columns(pl.lit("uniref").alias("source_class"))
    df_u = df_u.select(["ID", "sequence", "source_class"] + EMBED_COLS)
    print(f"  {len(df_u):,} uniref sequences")

    combined = pl.concat([df, df_u], how="diagonal")
    print(f"  Combined: {len(combined):,} sequences total")
    return combined


def write_fasta(df, path):
    with open(path, "w") as f:
        for sid, seq in df.select(["ID", "sequence"]).iter_rows():
            f.write(f">{sid}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp):
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id", str(MIN_SEQ_ID),
        "--cov-mode", "0",
        "-c", str(COVERAGE),
        "--cluster-mode", "0",
        "--threads", str(MMSEQS_THREADS),
    ]
    print(f"  Running MMseqs2 (identity={MIN_SEQ_ID}, coverage={COVERAGE}) ...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def get_cluster_reps(tsv):
    cluster_df = pl.read_csv(tsv, separator="\t", has_header=False,
                             new_columns=["rep", "member"])
    sizes      = cluster_df.group_by("rep").agg(pl.len().alias("size"))
    n_seq      = cluster_df.height
    n_clusters = sizes.height
    n_single   = (sizes["size"] == 1).sum()
    print(f"  {n_seq:,} seqs → {n_clusters:,} clusters  "
          f"(avg {n_seq/n_clusters:.1f}, max {sizes['size'].max()}, "
          f"singletons {n_single:,} = {100*n_single/n_clusters:.1f}%)")
    return set(cluster_df["rep"].to_list())


def run_umap(embeddings, label):
    print(f"  PCA {embeddings.shape[1]}→{N_PCA} dims ...")
    pca = PCA(n_components=N_PCA, random_state=UMAP_SEED)
    reduced = pca.fit_transform(embeddings)
    print(f"  UMAP on {reduced.shape[0]:,} sequences ...")
    emb = UMAP(
        n_components=2,
        n_neighbors=UMAP_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=UMAP_SEED,
        verbose=False,
    ).fit_transform(reduced)
    print(f"  UMAP done ({label})")
    return emb


def compute_coords(input_csv, uniref_csv):
    """Full pipeline: load → UMAP(all) → MMseqs2 → UMAP(reps). Returns a long
    dataframe with one row per (panel, sequence)."""
    combined = load_and_combine(input_csv, uniref_csv)
    embeddings_all = combined.select(EMBED_COLS).to_numpy().astype(np.float32)
    source_all     = np.array(combined["source_class"].to_list())
    ids_all        = np.array(combined["ID"].to_list())

    print(f"\n{'='*55}\nBEFORE clustering UMAP ({len(combined):,} sequences)\n{'='*55}")
    emb_before = run_umap(embeddings_all, "before")

    print(f"\n{'='*55}\nCLUSTERING\n{'='*55}")
    with tempfile.TemporaryDirectory(prefix="mmseqs_before_after_") as tmp_dir:
        fasta = os.path.join(tmp_dir, "seqs.fa")
        pfx   = os.path.join(tmp_dir, "out")
        write_fasta(combined, fasta)
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"))
        rep_ids = get_cluster_reps(tsv)

    rep_mask = np.array([sid in rep_ids for sid in ids_all])
    n_after  = int(rep_mask.sum())
    print(f"\n  Cluster reps: {n_after:,} / {len(combined):,} "
          f"({100*rep_mask.mean():.1f}% retained)")
    for src in SOURCE_ORDER:
        n_b = (source_all == src).sum()
        n_a = (source_all[rep_mask] == src).sum()
        print(f"    {SOURCE_LABELS[src]:15s}: {n_b:,} → {n_a:,}  ({100*n_a/n_b:.1f}%)")

    print(f"\n{'='*55}\nAFTER clustering UMAP ({n_after:,} sequences)\n{'='*55}")
    emb_after = run_umap(embeddings_all[rep_mask], "after")

    return pl.concat([
        pl.DataFrame({
            "panel": ["before"] * len(ids_all),
            "ID": ids_all, "source_class": source_all,
            "umap1": emb_before[:, 0], "umap2": emb_before[:, 1],
        }),
        pl.DataFrame({
            "panel": ["after"] * n_after,
            "ID": ids_all[rep_mask], "source_class": source_all[rep_mask],
            "umap1": emb_after[:, 0], "umap2": emb_after[:, 1],
        }),
    ])


def scatter_panel(ax, coords, title, show_hits):
    emb    = coords.select(["umap1", "umap2"]).to_numpy()
    labels = np.array(coords["source_class"].to_list())
    ids    = np.array(coords["ID"].to_list())

    # Draw largest group first so smaller groups appear on top
    counts = {src: (labels == src).sum() for src in SOURCE_ORDER}
    for src in sorted(SOURCE_ORDER, key=lambda s: counts[s], reverse=True):
        mask = labels == src
        if not mask.any():
            continue
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            s=POINT_SIZE, alpha=POINT_ALPHA,
            color=SOURCE_COLORS[src],
            rasterized=True,
        )
    if show_hits:
        hit_mask = np.isin(ids, list(HIT_IDS))
        print(f"  Hits in {coords['panel'][0]}-UMAP: {hit_mask.sum()} / {len(HIT_IDS)}")
        if hit_mask.any():
            ax.scatter(
                emb[hit_mask, 0], emb[hit_mask, 1],
                s=HIT_SIZE, alpha=1.0, color=HIT_COLOR,
                edgecolors="black", linewidths=0.3,
                zorder=10, rasterized=False,
            )
    ax.set_title(title, fontsize=FS["subtitle"], pad=4)
    ax.set_xlabel("UMAP 1", fontsize=FS["axis"])
    ax.set_ylabel("UMAP 2", fontsize=FS["axis"])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT_CSV)
    parser.add_argument("--uniref", default=UNIREF_CSV)
    parser.add_argument("--show-hits", action="store_true",
                        help="Overlay confirmed functional hits in gold on top layer")
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute UMAP coords even if the cache exists")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if COORDS_CACHE.exists() and not args.recompute:
        print(f"Loading cached coords: {COORDS_CACHE}")
        coords = pl.read_csv(COORDS_CACHE)
    else:
        coords = compute_coords(args.input, args.uniref)
        coords.write_csv(COORDS_CACHE)
        print(f"\nCached coords: {COORDS_CACHE}")

    before = coords.filter(pl.col("panel") == "before")
    after  = coords.filter(pl.col("panel") == "after")

    print("\nPlotting ...")
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))

    scatter_panel(axes[0], before,
                  f"Before clustering\n({len(before):,} sequences)", args.show_hits)
    scatter_panel(axes[1], after,
                  f"After clustering ({int(MIN_SEQ_ID*100)}% identity)\n"
                  f"({len(after):,} cluster representatives)", args.show_hits)

    handles = [
        mpatches.Patch(color=SOURCE_COLORS[src], label=SOURCE_LABELS[src])
        for src in SOURCE_ORDER
    ]
    if args.show_hits:
        handles.append(mpatches.Patch(color=HIT_COLOR, label="Functional hits"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        fontsize=FS["legend"],
        framealpha=0.9,
        frameon=False,
    )
    fig.suptitle("ESMC embedding UMAP — before vs. after sequence clustering",
                 fontsize=FS["title"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))

    w, h = save_figure(fig, FIG_STEM, width_class="two_col")
    plt.close(fig)
    print(f"\nSaved: {FIG_STEM}.png  ({w:.2f} x {h:.2f} in)")


if __name__ == "__main__":
    main()
