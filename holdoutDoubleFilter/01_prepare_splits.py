"""
holdoutDoubleFilter/01_prepare_splits.py

Constructs homology-aware train/test splits across three sequence datasets:
  - Metagenomic peptides    (toxicity-labeled)
  - BindCraft designs       (toxicity-labeled)
  - UniRef50 sample         (unlabeled; used only for naturalness classification)

Pipeline
--------
  1. Assign source class from ID prefix (BINDCRAFT_PREFIX → bindcraft, else → metagenomic).
     UniRef50 sequences are tagged as "uniref" with no toxicity label.

  2. Cluster all sequences together (MMseqs2 easy-cluster, MIN_SEQ_ID identity,
     COVERAGE bidirectional coverage). Clustering spans all three datasets so that
     sequences similar across datasets are placed in the same cluster, preventing
     homology leakage between train and test regardless of source.

  3. Assign train/test splits at the cluster level (not the sequence level):
       - Labeled clusters (metagenomic + bindcraft): stratified by compound label
         {source}_{toxic|nontoxic} to preserve class proportions.
       - UniRef clusters that overlap with labeled clusters inherit the labeled
         cluster's split assignment directly, ensuring no uniref sequence is
         similar to a sequence in the opposing split.
       - Pure-uniref clusters (no labeled members) are split randomly at the
         same test_size ratio.

  4. Save per-source CSVs to OUTPUT_DIR:
       Train_metagenomic.csv   Test_metagenomic.csv
       Train_bindcraft.csv     Test_bindcraft.csv
       Train_uniref.csv        Test_uniref.csv
       train.csv               test.csv  (all sources combined)

Usage:
    python 01_prepare_splits.py
    python 01_prepare_splits.py --input /path/to/embeddings.csv --min-seq-id 0.30
"""

# ==================== CONFIGURATION ====================
INPUT_CSV        = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
UNIREF_CSV       = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"
OUTPUT_DIR       = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501_80pct"
BINDCRAFT_PREFIX = "T0"      # IDs starting with this → bindcraft, else → metagenomic
MIN_SEQ_ID       = 0.80
COVERAGE         = 0.80
TEST_SIZE        = 0.20
SEED             = 1282026
ID_COL           = "ID"
LABEL_COL        = "label"   # 0 = nontoxic, 1 = toxic
# =======================================================

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import polars as pl
from sklearn.model_selection import train_test_split

SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"]
EMBED_PREFIX       = "column_"
MMSEQS_THREADS     = os.cpu_count()
SOURCE_CLASS_COL   = "source_class"
COMPOUND_LABEL_COL = "compound_label"
UNIREF_LABEL       = "uniref"


def get_embedding_cols(df):
    return [c for c in df.columns if c.startswith(EMBED_PREFIX)]


def write_fasta(df, id_col, seq_col, path):
    with open(path, "w") as f:
        for seq_id, seq in df.select([id_col, seq_col]).iter_rows():
            f.write(f">{seq_id}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp, min_seq_id, coverage, threads):
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id", str(min_seq_id),
        "--cov-mode",   "0",
        "-c",           str(coverage),
        "--cluster-mode", "0",
        "--threads",    str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def parse_cluster_tsv(tsv):
    return pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )


def cluster_and_report(df, id_col, seq_col, min_seq_id, coverage, keep_tmp):
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_holdout_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")

    write_fasta(df, id_col, seq_col, fasta)
    print(f"  Running MMseqs2 on {len(df):,} sequences at {min_seq_id*100:.0f}% identity ...",
          flush=True)

    try:
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"),
                         min_seq_id, coverage, MMSEQS_THREADS)
        cluster_df = parse_cluster_tsv(tsv).with_columns([
            pl.col("rep_id").str.to_lowercase(),
            pl.col("member_id").str.to_lowercase(),
        ])
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    sizes      = cluster_df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_clusters = cluster_df["rep_id"].n_unique()
    n_single   = (sizes == 1).sum()
    print(f"  {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, singletons {n_single:,})")

    return cluster_df


def attach_clusters(df, cluster_df, id_col):
    df = df.with_columns(pl.col(id_col).str.to_lowercase().alias("_id_lower"))
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}),
                 on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def cluster_based_split(df, test_size, seed):
    # ── Labeled sequences: stratified by compound_label ──────────────────────
    labeled = df.filter(pl.col(SOURCE_CLASS_COL) != UNIREF_LABEL)
    uniref  = df.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL)

    rep_labels = (
        labeled.group_by("cluster_rep")
        .agg(pl.col(COMPOUND_LABEL_COL).mode().first().alias("rep_class"))
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    min_needed = math.ceil(1.0 / test_size)
    too_few    = {cls: cnt for cls, cnt in Counter(label_arr).items()
                  if cnt < min_needed}
    strat = label_arr
    if too_few:
        print(f"  WARNING: stratified split not possible for classes "
              f"(need ≥{min_needed}): "
              + ", ".join(f"'{k}': {v}" for k, v in too_few.items()))
        print("  Falling back to random (unstratified) split for labeled sequences.")
        strat = None
    
    train_reps, test_reps = train_test_split(
        rep_ids, test_size=test_size, stratify=strat, random_state=seed,
    )

    # ── UniRef sequences: inherit labeled split for mixed clusters, random otherwise ──
    # Uniref sequences whose cluster_rep is already assigned by the labeled split
    # inherit that assignment. Only pure-uniref cluster reps are split independently,
    # guaranteeing no uniref sequence is similar to a sequence in the opposing split.
    labeled_reps = set(train_reps) | set(test_reps)
    pure_uniref_reps = [r for r in uniref["cluster_rep"].unique().to_list()
                        if r not in labeled_reps]
    uniref_train_reps, uniref_test_reps = train_test_split(
        pure_uniref_reps, test_size=test_size, random_state=seed,
    )

    split_map = pl.DataFrame({
        "cluster_rep": (list(train_reps) + list(test_reps) +
                        list(uniref_train_reps) + list(uniref_test_reps)),
        "split":       (["train"] * len(train_reps)       + ["test"] * len(test_reps) +
                        ["train"] * len(uniref_train_reps) + ["test"] * len(uniref_test_reps)),
    })
    return df.join(split_map, on="cluster_rep", how="left")


def print_split_summary(df):
    print(f"\n  Split summary")
    print(f"  {'─' * 55}")
    for split in ["train", "test"]:
        sub        = df.filter(pl.col("split") == split)
        n_seqs     = len(sub)
        n_clusters = sub["cluster_rep"].n_unique()
        print(f"  {split.upper():6s}  seqs={n_seqs:>7,}  clusters={n_clusters:>6,}  "
              f"avg_size={n_seqs/n_clusters:.2f}")
        print(f"         compound_label distribution:")
        print(sub[COMPOUND_LABEL_COL].value_counts().sort(COMPOUND_LABEL_COL))


def main():
    parser = argparse.ArgumentParser(description="Prepare holdout double-filter splits")
    parser.add_argument("--input",            default=INPUT_CSV)
    parser.add_argument("--uniref",           default=UNIREF_CSV)
    parser.add_argument("--output-dir",       default=OUTPUT_DIR)
    parser.add_argument("--bindcraft-prefix", default=BINDCRAFT_PREFIX)
    parser.add_argument("--min-seq-id",       type=float, default=MIN_SEQ_ID)
    parser.add_argument("--coverage",         type=float, default=COVERAGE)
    parser.add_argument("--test-size",        type=float, default=TEST_SIZE)
    parser.add_argument("--seed",             type=int,   default=SEED)
    parser.add_argument("--id-col",           default=ID_COL)
    parser.add_argument("--label-col",        default=LABEL_COL)
    parser.add_argument("--keep-tmp",         action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")

    # ── Load main CSV (metagenomic + bindcraft) ───────────────────────────────
    print(f"\nLoading {args.input} ...")
    df = pl.read_csv(args.input, ignore_errors=True)
    embed_cols = get_embedding_cols(df)
    df = df.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))
    before = len(df)
    df = df.filter(~pl.col(args.id_col).str.contains(r"^F\d"))
    removed = before - len(df)
    if removed:
        print(f"  Removed {removed:,} rows with IDs matching F+digit pattern")
    # Drop stale columns from any previous run to avoid join conflicts.
    # SOURCE_CLASS_COL is intentionally kept when present — it may have been set
    # explicitly by 00_consolidate_data.py and should not be overwritten.
    for col in ['cluster_rep', 'split', COMPOUND_LABEL_COL]:
        if col in df.columns:
            df = df.drop(col)
    before_dedup = len(df)
    df = df.unique(subset=[args.id_col], keep="first")
    if len(df) < before_dedup:
        print(f"  Removed {before_dedup - len(df):,} duplicate IDs")
    print(f"  {len(df):,} rows  |  {len(embed_cols)} embedding dims")

    seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
    if seq_col is None:
        sys.exit(f"No sequence column found. Tried: {SEQ_COL_CANDIDATES}")
    if args.id_col not in df.columns:
        sys.exit(f"ID column '{args.id_col}' not found.")
    if args.label_col not in df.columns:
        sys.exit(f"Label column '{args.label_col}' not found.")
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})

    if SOURCE_CLASS_COL not in df.columns:
        df = df.with_columns(
            pl.when(pl.col(args.id_col).str.starts_with(args.bindcraft_prefix))
            .then(pl.lit("bindcraft"))
            .otherwise(pl.lit("metagenomic"))
            .alias(SOURCE_CLASS_COL)
        )
    else:
        print(f"  Using existing '{SOURCE_CLASS_COL}' column from input CSV.")

    df = df.with_columns([
        pl.when(pl.col(args.label_col) == 1)
        .then(pl.lit("toxic"))
        .otherwise(pl.lit("nontoxic"))
        .alias("_tox_str"),
    ]).with_columns(
        pl.concat_str([pl.col(SOURCE_CLASS_COL), pl.lit("_"), pl.col("_tox_str")])
        .alias(COMPOUND_LABEL_COL)
    ).drop("_tox_str")

    # ── Load uniref50 CSV ─────────────────────────────────────────────────────
    print(f"\nLoading uniref50: {args.uniref} ...")
    df_uniref = pl.read_csv(args.uniref, ignore_errors=True)
    uniref_embed_cols = get_embedding_cols(df_uniref)
    df_uniref = df_uniref.filter(~pl.any_horizontal(pl.col(uniref_embed_cols).is_null()))
    uniref_seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df_uniref.columns), None)
    if uniref_seq_col is None:
        sys.exit(f"No sequence column found in uniref CSV. Tried: {SEQ_COL_CANDIDATES}")
    if args.id_col not in df_uniref.columns:
        sys.exit(f"ID column '{args.id_col}' not found in uniref CSV.")
    if uniref_seq_col != "sequence":
        df_uniref = df_uniref.rename({uniref_seq_col: "sequence"})
    for col in ['cluster_rep', 'split', SOURCE_CLASS_COL, COMPOUND_LABEL_COL]:
        if col in df_uniref.columns:
            df_uniref = df_uniref.drop(col)
    before_dedup = len(df_uniref)
    df_uniref = df_uniref.unique(subset=[args.id_col], keep="first")
    if len(df_uniref) < before_dedup:
        print(f"  Removed {before_dedup - len(df_uniref):,} duplicate IDs in uniref")
    df_uniref = df_uniref.with_columns([
        pl.lit(UNIREF_LABEL).alias(SOURCE_CLASS_COL),
        pl.lit(UNIREF_LABEL).alias(COMPOUND_LABEL_COL),
    ])
    print(f"  {len(df_uniref):,} rows  |  {len(uniref_embed_cols)} embedding dims")

    # ── Combine ───────────────────────────────────────────────────────────────
    df = pl.concat([df, df_uniref], how="diagonal")
    print(f"\n  Class distribution:")
    print(df[COMPOUND_LABEL_COL].value_counts().sort(COMPOUND_LABEL_COL))

    # ── Cluster ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nCLUSTERING\n{'='*55}")
    cluster_df = cluster_and_report(
        df, args.id_col, "sequence",
        args.min_seq_id, args.coverage, args.keep_tmp,
    )
    df = attach_clusters(df, cluster_df, args.id_col)

    # ── Split ─────────────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nTRAIN/TEST SPLIT\n{'='*55}")
    df = cluster_based_split(df, args.test_size, args.seed)
    print_split_summary(df)

    # ── Save ──────────────────────────────────────────────────────────────────
    train = df.filter(pl.col("split") == "train")
    test  = df.filter(pl.col("split") == "test")

    saves = {
        "Train_metagenomic.csv": train.filter(pl.col(SOURCE_CLASS_COL) == "metagenomic"),
        "Test_metagenomic.csv":  test.filter(pl.col(SOURCE_CLASS_COL)  == "metagenomic"),
        "Train_bindcraft.csv":   train.filter(pl.col(SOURCE_CLASS_COL) == "bindcraft"),
        "Test_bindcraft.csv":    test.filter(pl.col(SOURCE_CLASS_COL)  == "bindcraft"),
        "Train_uniref.csv":      train.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL),
        "Test_uniref.csv":       test.filter(pl.col(SOURCE_CLASS_COL)  == UNIREF_LABEL),
        "Test_combined.csv":     test,
    }
    for fname, subset in saves.items():
        subset.write_csv(out / fname)
        print(f"  Saved {fname:30s}  ({len(subset):,} rows)")

    (
        cluster_df.group_by("rep_id")
        .agg(pl.len().alias("size"))
        .sort("size", descending=True)
        .write_csv(out / "cluster_sizes.csv")
    )
    print(f"\nDone. Splits saved to {out}")


if __name__ == "__main__":
    main()
