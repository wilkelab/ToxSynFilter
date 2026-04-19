"""
python MMseqs_cluster_split_Naturalness_3class.py

Takes three embeddings CSVs (one per class), combines them, runs MMseqs2
easy-cluster at 30% sequence identity, then performs a cluster-based
(no-leakage) train/test split stratified by source class.

Usage:
    python MMseqs_cluster_split_Naturalness_3class.py \\
        --input-a /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/30kembeddings.csv  --class-a metagenomic \\
        --input-b /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/BC_R1_embeddings.csv --class-b bindcraft \\
        --input-c /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv --class-c uniref \\
        --min-seq-id 0.30 --test-size 0.20 --seed 1282026
    in one line-copy and paste:
    python MMseqs_cluster_split_Naturalness_3class.py --input-a /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/30kembeddings.csv --class-a metagenomic --input-b /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/BC_R1_embeddings.csv --class-b bindcraft --input-c /stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv --class-c uniref --min-seq-id 0.30 --test-size 0.20 --seed 1282026
"""
# %%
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
# %%
SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"]
DEFAULT_ID_COL   = "ID"
EMBED_PREFIX     = "column_"
MMSEQS_THREADS   = os.cpu_count()
DEFAULT_OUT_DIR  = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class"
SOURCE_CLASS_COL = "source_class"
UNIREF_DEFAULT   = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"
# %%

def get_embedding_cols(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(EMBED_PREFIX)]


def write_fasta(df: pl.DataFrame, id_col: str, seq_col: str, path: str) -> None:
    with open(path, "w") as f:
        for seq_id, seq in df.select([id_col, seq_col]).iter_rows():
            f.write(f">{seq_id}\n{seq}\n")


def run_mmseqs(fasta: str, prefix: str, tmp: str,
               min_seq_id: float, coverage: float, threads: int) -> str:
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id", str(min_seq_id),
        "--cov-mode", "0",
        "-c", str(coverage),
        "--cluster-mode", "0",
        "--threads", str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def parse_cluster_tsv(tsv: str) -> pl.DataFrame:
    return pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )


def cluster_and_report(
    df: pl.DataFrame,
    id_col: str,
    seq_col: str,
    min_seq_id: float,
    coverage: float,
    keep_tmp: bool,
) -> pl.DataFrame:
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_threefile_")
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
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, "
          f"singletons {n_single:,})")

    return cluster_df


def attach_clusters(df: pl.DataFrame, cluster_df: pl.DataFrame,
                    id_col: str) -> pl.DataFrame:
    df = df.with_columns(pl.col(id_col).str.to_lowercase().alias("_id_lower"))
    df = df.join(
        cluster_df.rename({"member_id": "_id_lower"}),
        on="_id_lower", how="left",
    )
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def cluster_based_split(
    df: pl.DataFrame,
    test_size: float,
    seed: int,
) -> pl.DataFrame:
    """Split cluster representatives stratified by majority source_class per cluster."""
    rep_labels = (
        df.group_by("cluster_rep")
        .agg(pl.col(SOURCE_CLASS_COL).mode().first().alias("rep_class"))
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    min_needed = math.ceil(1.0 / test_size)
    too_few    = {cls: cnt for cls, cnt in Counter(label_arr).items()
                  if cnt < min_needed}

    strat = label_arr
    if too_few:
        print(f"  WARNING: stratified split not possible — "
              f"classes with too few clusters (need ≥{min_needed}): "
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


def print_split_summary(df: pl.DataFrame) -> None:
    print(f"\n  Split summary")
    print(f"  {'─' * 50}")
    for split in ["train", "test"]:
        sub        = df.filter(pl.col("split") == split)
        n_seqs     = len(sub)
        n_clusters = sub["cluster_rep"].n_unique()
        print(f"  {split.upper():6s}  seqs={n_seqs:>7,}  clusters={n_clusters:>6,}  "
              f"avg_size={n_seqs/n_clusters:.2f}")
        print(f"         class distribution:")
        print(sub[SOURCE_CLASS_COL].value_counts().sort(SOURCE_CLASS_COL))


def main():
    parser = argparse.ArgumentParser(
        description="Three-file combine → MMseqs2 cluster → class-stratified train/test split"
    )
    parser.add_argument("--input-a",    required=True,  help="Embeddings CSV for class A")
    parser.add_argument("--input-b",    required=True,  help="Embeddings CSV for class B")
    parser.add_argument("--input-c",    default=UNIREF_DEFAULT,
                                        help=f"Embeddings CSV for class C (default: uniref50 sample)")
    parser.add_argument("--class-a",    default=None,   help="Class label for file A (default: filename stem)")
    parser.add_argument("--class-b",    default=None,   help="Class label for file B (default: filename stem)")
    parser.add_argument("--class-c",    default="uniref", help="Class label for file C (default: uniref)")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--id-col",     default=DEFAULT_ID_COL)
    parser.add_argument("--min-seq-id", type=float, default=0.30)
    parser.add_argument("--coverage",   type=float, default=0.80)
    parser.add_argument("--test-size",  type=float, default=0.20)
    parser.add_argument("--seed",       type=int,   default=1282026)
    parser.add_argument("--keep-tmp",   action="store_true")
    args = parser.parse_args()

    class_a = args.class_a or Path(args.input_a).stem
    class_b = args.class_b or Path(args.input_b).stem
    class_c = args.class_c or Path(args.input_c).stem

    out = Path(f"{args.output_dir}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")
    print(f"Class A: '{class_a}'  ({args.input_a})")
    print(f"Class B: '{class_b}'  ({args.input_b})")
    print(f"Class C: '{class_c}'  ({args.input_c})")

    # ── Load ──────────────────────────────────────────────────────────────────
    def load(path, class_label):
        df = pl.read_csv(path, ignore_errors=True)
        embed_cols = get_embedding_cols(df)
        df = df.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))
        seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
        if seq_col is None:
            sys.exit(f"No sequence column found in '{class_label}' file. "
                     f"Tried: {SEQ_COL_CANDIDATES}. Columns: {df.columns}")
        if args.id_col not in df.columns:
            sys.exit(f"ID column '{args.id_col}' not found in '{class_label}' file.")
        df = df.with_columns(pl.lit(class_label).alias(SOURCE_CLASS_COL))
        if seq_col != "sequence":
            df = df.rename({seq_col: "sequence"})
        print(f"  {class_label}: {len(df):,} rows  |  {len(embed_cols)} embedding dims  "
              f"(seq col: '{seq_col}')")
        return df

    print(f"\nLoading files ...")
    df_a = load(args.input_a, class_a)
    df_b = load(args.input_b, class_b)
    df_c = load(args.input_c, class_c)

    df_combined = pl.concat([df_a, df_b, df_c], how="diagonal")
    print(f"\nCombined: {len(df_combined):,} sequences  "
          f"({len(df_a):,} {class_a} + {len(df_b):,} {class_b} + {len(df_c):,} {class_c})")

    # ── Cluster ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("CLUSTERING")
    print(f"{'=' * 55}")

    cluster_df = cluster_and_report(
        df_combined, args.id_col, "sequence",
        args.min_seq_id, args.coverage, args.keep_tmp,
    )
    df_combined = attach_clusters(df_combined, cluster_df, args.id_col)

    # ── Split ─────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("TRAIN/TEST SPLIT")
    print(f"{'=' * 55}")

    df_combined = cluster_based_split(df_combined, args.test_size, args.seed)
    print_split_summary(df_combined)

    # ── Save ──────────────────────────────────────────────────────────────────
    df_combined.write_csv(out / "combined.csv")
    df_combined.filter(pl.col("split") == "train").write_csv(out / "train.csv")
    df_combined.filter(pl.col("split") == "test").write_csv(out  / "test.csv")
    (
        cluster_df.group_by("rep_id")
        .agg(pl.len().alias("size"))
        .sort("size", descending=True)
        .write_csv(out / "cluster_sizes.csv")
    )
    print(f"\nSaved: combined.csv  /  train.csv  /  test.csv  /  cluster_sizes.csv")
    print("Done.")


if __name__ == "__main__":
    main()
