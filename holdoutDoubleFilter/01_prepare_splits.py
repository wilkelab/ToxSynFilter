"""
holdoutDoubleFilter/01_prepare_splits.py

Takes a single embeddings CSV (ID, sequence, column_0..959, label) and:
  1. Derives naturalness from ID prefix  (BINDCRAFT_PREFIX → bindcraft, else → natural)
  2. Creates a 4-class compound label:  {natural|bindcraft}_{toxic|nontoxic}
  3. Runs MMseqs2 easy-cluster at MIN_SEQ_ID identity on ALL sequences
  4. Cluster-stratified train/test split (no sequence-identity leakage)
  5. Saves 5 CSVs:
       Train_natural.csv   Test_natural.csv
       Train_bindcraft.csv Test_bindcraft.csv
       Test_combined.csv

Usage:
    python 01_prepare_splits.py
    python 01_prepare_splits.py --input /path/to/embeddings.csv --min-seq-id 0.50
"""

# ==================== CONFIGURATION ====================
INPUT_CSV        = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original.csv"
OUTPUT_DIR       = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits"
BINDCRAFT_PREFIX = "T0"      # IDs starting with this → bindcraft, else → natural
MIN_SEQ_ID       = 0.50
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
    rep_labels = (
        df.group_by("cluster_rep")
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
        print("  Falling back to random (unstratified) split.")
        strat = None

    train_reps, test_reps = train_test_split(
        rep_ids, test_size=test_size, stratify=strat, random_state=seed,
    )
    split_map = pl.DataFrame({
        "cluster_rep": list(train_reps) + list(test_reps),
        "split":       ["train"] * len(train_reps) + ["test"] * len(test_reps),
    })
    return df.join(split_map, on="cluster_rep", how="left")


def print_split_summary(df):
    print(f"\n  Split summary")
    print(f"  {'─' * 55}")
    for split in ["train", "test"]:
        sub = df.filter(pl.col("split") == split)
        n_seqs     = len(sub)
        n_clusters = sub["cluster_rep"].n_unique()
        print(f"  {split.upper():6s}  seqs={n_seqs:>7,}  clusters={n_clusters:>6,}  "
              f"avg_size={n_seqs/n_clusters:.2f}")
        print(f"         compound_label distribution:")
        print(sub[COMPOUND_LABEL_COL].value_counts().sort(COMPOUND_LABEL_COL))


def main():
    parser = argparse.ArgumentParser(description="Prepare holdout double-filter splits")
    parser.add_argument("--input",        default=INPUT_CSV)
    parser.add_argument("--output-dir",   default=OUTPUT_DIR)
    parser.add_argument("--bindcraft-prefix", default=BINDCRAFT_PREFIX)
    parser.add_argument("--min-seq-id",   type=float, default=MIN_SEQ_ID)
    parser.add_argument("--coverage",     type=float, default=COVERAGE)
    parser.add_argument("--test-size",    type=float, default=TEST_SIZE)
    parser.add_argument("--seed",         type=int,   default=SEED)
    parser.add_argument("--id-col",       default=ID_COL)
    parser.add_argument("--label-col",    default=LABEL_COL)
    parser.add_argument("--keep-tmp",     action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\nLoading {args.input} ...")
    df = pl.read_csv(args.input, ignore_errors=True)
    embed_cols = get_embedding_cols(df)
    df = df.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))
    before = len(df)
    df = df.filter(~pl.col(args.id_col).str.contains(r"^F\d"))
    removed = before - len(df)
    if removed:
        print(f"  Removed {removed:,} rows with IDs matching F+digit pattern")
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

    # ── Derive compound label ─────────────────────────────────────────────────
    df = df.with_columns([
        pl.when(pl.col(args.id_col).str.starts_with(args.bindcraft_prefix))
        .then(pl.lit("bindcraft"))
        .otherwise(pl.lit("natural"))
        .alias(SOURCE_CLASS_COL),

        pl.when(pl.col(args.label_col) == 1)
        .then(pl.lit("toxic"))
        .otherwise(pl.lit("nontoxic"))
        .alias("_tox_str"),
    ]).with_columns(
        pl.concat_str([pl.col(SOURCE_CLASS_COL), pl.lit("_"), pl.col("_tox_str")])
        .alias(COMPOUND_LABEL_COL)
    ).drop("_tox_str")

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

    train_nat = train.filter(pl.col(SOURCE_CLASS_COL) == "natural")
    test_nat  = test.filter(pl.col(SOURCE_CLASS_COL)  == "natural")
    train_bc  = train.filter(pl.col(SOURCE_CLASS_COL) == "bindcraft")
    test_bc   = test.filter(pl.col(SOURCE_CLASS_COL)  == "bindcraft")

    saves = {
        "Train_natural.csv":   train_nat,
        "Test_natural.csv":    test_nat,
        "Train_bindcraft.csv": train_bc,
        "Test_bindcraft.csv":  test_bc,
        "Test_combined.csv":   test,
    }
    for fname, subset in saves.items():
        subset.write_csv(out / fname)
        print(f"  Saved {fname:25s}  ({len(subset):,} rows)")

    (
        cluster_df.group_by("rep_id")
        .agg(pl.len().alias("size"))
        .sort("size", descending=True)
        .write_csv(out / "cluster_sizes.csv")
    )
    print(f"\nDone. Splits saved to {out}")


if __name__ == "__main__":
    main()
