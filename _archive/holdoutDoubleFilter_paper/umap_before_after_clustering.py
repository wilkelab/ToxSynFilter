"""
holdoutDoubleFilter/umap_before_after_clustering.py

Shows how MMseqs2 clustering reduces redundancy:
  BEFORE: UMAP of all sequences in INPUT_CSV + UNIREF_CSV
  AFTER:  UMAP of only the cluster representatives

Both plots are colored by library origin (bindcraft / metagenomic / uniref).

Usage:
    python umap_before_after_clustering.py
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from umap import UMAP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import GENERATED, NATURAL

# ── config ────────────────────────────────────────────────────────────────────
INPUT_CSV        = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
UNIREF_CSV       = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"
OUT_DIR          = Path(__file__).resolve().parent / "outputs_umap_clustering_redundancy"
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
HIT_SIZE  = 40

EMBED_COLS = [f"column_{i}" for i in range(960)]

_parser = argparse.ArgumentParser()
_parser.add_argument("--show-hits", action="store_true",
                     help="Overlay confirmed functional hits in gold on top layer")
_args = _parser.parse_args()
SHOW_HITS = _args.show_hits

SOURCE_COLORS = {
    "bindcraft":   GENERATED,   # salmon
    "metagenomic": NATURAL,     # teal
    "uniref":      "#9B59B6",   # purple
}
SOURCE_ORDER  = ["metagenomic", "bindcraft", "uniref"]
SOURCE_LABELS = {
    "bindcraft":   "BindCraft",
    "metagenomic": "Metagenomic",
    "uniref":      "UniRef50",
}
# ─────────────────────────────────────────────────────────────────────────────


def load_and_combine():
    print("Loading INPUT_CSV ...")
    df = pl.read_csv(INPUT_CSV, ignore_errors=True)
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
    df_u = pl.read_csv(UNIREF_CSV, ignore_errors=True)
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


def scatter_panel(ax, emb, source_labels, title, hit_mask=None):
    # Draw largest group first so smaller groups appear on top
    counts = {src: (source_labels == src).sum() for src in SOURCE_ORDER}
    draw_order = sorted(SOURCE_ORDER, key=lambda s: counts[s], reverse=True)
    for src in draw_order:
        mask = source_labels == src
        if not mask.any():
            continue
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            s=POINT_SIZE, alpha=POINT_ALPHA,
            color=SOURCE_COLORS[src],
            rasterized=True,
        )
    if hit_mask is not None and hit_mask.any():
        ax.scatter(
            emb[hit_mask, 0], emb[hit_mask, 1],
            s=HIT_SIZE, alpha=1.0, color=HIT_COLOR,
            edgecolors="black", linewidths=0.5,
            zorder=10, rasterized=False,
        )
    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel("UMAP 1", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    combined = load_and_combine()
    embeddings_all = combined.select(EMBED_COLS).to_numpy().astype(np.float32)
    source_all     = np.array(combined["source_class"].to_list())
    ids_all        = np.array(combined["ID"].to_list())

    # ── BEFORE UMAP ───────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nBEFORE clustering UMAP ({len(combined):,} sequences)\n{'='*55}")
    emb_before = run_umap(embeddings_all, "before")

    # ── Cluster with MMseqs2 ──────────────────────────────────────────────────
    print(f"\n{'='*55}\nCLUSTERING\n{'='*55}")
    with tempfile.TemporaryDirectory(prefix="mmseqs_before_after_") as tmp_dir:
        fasta = os.path.join(tmp_dir, "seqs.fa")
        pfx   = os.path.join(tmp_dir, "out")
        write_fasta(combined, fasta)
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"))
        rep_ids = get_cluster_reps(tsv)

    # ── Subset to cluster representatives ─────────────────────────────────────
    rep_mask           = np.array([sid in rep_ids for sid in ids_all])
    embeddings_reps    = embeddings_all[rep_mask]
    source_reps        = source_all[rep_mask]
    ids_reps           = ids_all[rep_mask]
    n_after            = rep_mask.sum()
    print(f"\n  Cluster reps: {n_after:,} / {len(combined):,} "
          f"({100*rep_mask.mean():.1f}% retained)")
    for src in SOURCE_ORDER:
        n_b = (source_all  == src).sum()
        n_a = (source_reps == src).sum()
        print(f"    {SOURCE_LABELS[src]:15s}: {n_b:,} → {n_a:,}  ({100*n_a/n_b:.1f}%)")

    # ── AFTER UMAP ────────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nAFTER clustering UMAP ({n_after:,} sequences)\n{'='*55}")
    emb_after = run_umap(embeddings_reps, "after")

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nPlotting ...")
    hit_mask_before = np.isin(ids_all,  list(HIT_IDS)) if SHOW_HITS else None
    hit_mask_after  = np.isin(ids_reps, list(HIT_IDS)) if SHOW_HITS else None
    if SHOW_HITS:
        print(f"  Hits in before-UMAP: {hit_mask_before.sum()} / {len(HIT_IDS)}")
        print(f"  Hits in after-UMAP:  {hit_mask_after.sum()} / {len(HIT_IDS)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    scatter_panel(axes[0], emb_before, source_all,
                  f"Before clustering\n({len(combined):,} sequences)",
                  hit_mask=hit_mask_before)
    scatter_panel(axes[1], emb_after, source_reps,
                  f"After clustering ({int(MIN_SEQ_ID*100)}% identity)\n"
                  f"({n_after:,} cluster representatives)",
                  hit_mask=hit_mask_after)

    handles = [
        mpatches.Patch(color=SOURCE_COLORS[src], label=SOURCE_LABELS[src])
        for src in SOURCE_ORDER
    ]
    if SHOW_HITS:
        handles.append(mpatches.Patch(color=HIT_COLOR, label="Functional hits",
                                      edgecolor="black", linewidth=0.5))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(SOURCE_ORDER),
        fontsize=11,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.05),
    )
    fig.suptitle("ESMC embedding UMAP — before vs. after sequence clustering",
                 fontsize=13, y=1.01)
    plt.tight_layout()

    out_path = OUT_DIR / "umap_before_after_clustering.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
