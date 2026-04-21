"""
python MMseqs_cluster_split_5class_BC_Boltz_RFD.py

Takes five embeddings CSVs (one per class), combines them, runs MMseqs2
easy-cluster at 30% sequence identity, then performs a cluster-based
(no-leakage) train/test split stratified by source class.

Classes: bindcraft, boltzgen, metagenomic, rfdiffusion, uniref

Usage (one line):
    python MMseqs_cluster_split_5class_BC_Boltz_RFD.py --input-a /stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/merged_BindCraft.csv --class-a bindcraft --input-b /stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/combined_boltzgen.csv --class-b boltzgen --input-c /stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/30kembeddings.csv --class-c metagenomic --input-d /stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/combined_RFDiffusion3.csv --class-d rfdiffusion --input-e /stor/home/dhc837/EEB384K-workshops-main/weeks8-10/NaturalnessClassification/embeddings/uniref50_sample_embeddings.csv --class-e uniref --min-seq-id 0.30 --test-size 0.20 --seed 1282026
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
SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence",
                       "seq", "designed_sequence", "designed_chain_sequence"]
ID_COL_CANDIDATES  = ["ID", "id", "description", "Name"]
EMBED_PREFIX       = "column_"
MMSEQS_THREADS     = os.cpu_count()
DEFAULT_OUT_DIR    = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_5class_multiclass_BC_Boltz_RFD"
SOURCE_CLASS_COL   = "source_class"

EMBED_DIR = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings"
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
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_fiveclass_")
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
        description="Five-file combine → MMseqs2 cluster → class-stratified train/test split"
    )
    parser.add_argument("--input-a",    default=os.path.join(EMBED_DIR, "merged_BindCraft.csv"),
                                        help="Embeddings CSV for class A (default: merged_BindCraft)")
    parser.add_argument("--input-b",    default=os.path.join(EMBED_DIR, "combined_boltzgen.csv"),
                                        help="Embeddings CSV for class B (default: combined_boltzgen)")
    parser.add_argument("--input-c",    default=os.path.join(EMBED_DIR, "30kembeddings.csv"),
                                        help="Embeddings CSV for class C (default: 30kembeddings)")
    parser.add_argument("--input-d",    default=os.path.join(EMBED_DIR, "combined_RFDiffusion3.csv"),
                                        help="Embeddings CSV for class D (default: combined_RFDiffusion3)")
    parser.add_argument("--input-e",    default=os.path.join(EMBED_DIR, "uniref50_sample_embeddings.csv"),
                                        help="Embeddings CSV for class E (default: uniref50_sample)")
    parser.add_argument("--class-a",    default="bindcraft",   help="Class label for file A")
    parser.add_argument("--class-b",    default="boltzgen",    help="Class label for file B")
    parser.add_argument("--class-c",    default="metagenomic", help="Class label for file C")
    parser.add_argument("--class-d",    default="rfdiffusion", help="Class label for file D")
    parser.add_argument("--class-e",    default="uniref",      help="Class label for file E")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-seq-id", type=float, default=0.30)
    parser.add_argument("--coverage",   type=float, default=0.80)
    parser.add_argument("--test-size",  type=float, default=0.20)
    parser.add_argument("--seed",       type=int,   default=1282026)
    parser.add_argument("--keep-tmp",   action="store_true")
    args = parser.parse_args()

    inputs = [
        (args.input_a, args.class_a),
        (args.input_b, args.class_b),
        (args.input_c, args.class_c),
        (args.input_d, args.class_d),
        (args.input_e, args.class_e),
    ]

    out = Path(f"{args.output_dir}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")
    for path, cls in inputs:
        print(f"  {cls}: {path}")

    # ── Load ──────────────────────────────────────────────────────────────────
    def load(path, class_label):
        df = pl.read_csv(path, ignore_errors=True)
        embed_cols = get_embedding_cols(df)
        df = df.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))

        seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
        if seq_col is None:
            sys.exit(f"No sequence column found in '{class_label}' file. "
                     f"Tried: {SEQ_COL_CANDIDATES}. Columns: {df.columns}")

        id_col = next((c for c in ID_COL_CANDIDATES if c in df.columns), None)
        if id_col is None:
            sys.exit(f"No ID column found in '{class_label}' file. "
                     f"Tried: {ID_COL_CANDIDATES}. Columns: {df.columns}")

        df = df.with_columns(pl.lit(class_label).alias(SOURCE_CLASS_COL))

        # Normalize column names for downstream consistency
        if id_col != "ID":
            df = df.rename({id_col: "ID"})
        if seq_col != "sequence":
            df = df.rename({seq_col: "sequence"})

        # Fill null IDs with generated names so they don't collapse into one FASTA entry
        n_null = df["ID"].is_null().sum()
        if n_null > 0:
            row_nums = pl.arange(0, len(df), eager=True)
            df = df.with_columns(
                pl.when(pl.col("ID").is_null())
                .then(pl.lit(f"{class_label}_unnamed_") + row_nums.cast(pl.Utf8))
                .otherwise(pl.col("ID"))
                .alias("ID")
            )
            print(f"  {class_label}: filled {n_null:,} null IDs with generated names")

        print(f"  {class_label}: {len(df):,} rows  |  {len(embed_cols)} embedding dims  "
              f"(id: '{id_col}', seq: '{seq_col}')")
        return df

    print(f"\nLoading files ...")
    dfs = [load(path, cls) for path, cls in inputs]

    df_combined = pl.concat(dfs, how="diagonal")
    counts_str = " + ".join(f"{len(d):,} {cls}" for d, (_, cls) in zip(dfs, inputs))
    print(f"\nCombined: {len(df_combined):,} sequences  ({counts_str})")

    # ── Cluster ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("CLUSTERING")
    print(f"{'=' * 55}")

    cluster_df = cluster_and_report(
        df_combined, "ID", "sequence",
        args.min_seq_id, args.coverage, args.keep_tmp,
    )
    df_combined = attach_clusters(df_combined, cluster_df, "ID")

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
