"""
ToxNatFilterPipeline/cluster_csv.py

Run MMseqs2 easy-cluster on a CSV and append cluster_rep column to output.

Usage:
    python cluster_csv.py input.csv output.csv
    python cluster_csv.py input.csv output.csv --id-col ID --seq-col Protein_Sequence
    python cluster_csv.py input.csv output.csv --min-seq-id 0.5 --coverage 0.8
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

MMSEQS_THREADS = os.cpu_count()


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


def cluster_csv(df, id_col, seq_col, min_seq_id, coverage):
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")
    write_fasta(df, id_col, seq_col, fasta)
    print(f"Running MMseqs2 on {len(df):,} sequences at {min_seq_id*100:.0f}% identity ...", flush=True)
    try:
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"), min_seq_id, coverage, MMSEQS_THREADS)
        cluster_df = pl.read_csv(tsv, separator="\t", has_header=False,
                                 new_columns=["rep_id", "member_id"]).with_columns([
            pl.col("rep_id").str.to_lowercase(),
            pl.col("member_id").str.to_lowercase(),
        ])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sizes      = cluster_df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_clusters = cluster_df["rep_id"].n_unique()
    n_single   = (sizes == 1).sum()
    print(f"  {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, singletons {n_single:,})")

    df = df.with_columns(pl.col(id_col).str.to_lowercase().alias("_id_lower"))
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}), on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def main():
    parser = argparse.ArgumentParser(description="Cluster sequences in a CSV with MMseqs2.")
    parser.add_argument("input",  help="Input CSV path")
    parser.add_argument("output", help="Output CSV path (input + cluster_rep column)")
    parser.add_argument("--id-col",     default="ID",               help="ID column name (default: ID)")
    parser.add_argument("--seq-col",    default="Protein_Sequence", help="Sequence column name (default: Protein_Sequence)")
    parser.add_argument("--min-seq-id", type=float, default=0.30,   help="MMseqs2 min sequence identity (default: 0.30)")
    parser.add_argument("--coverage",   type=float, default=0.80,   help="MMseqs2 coverage threshold (default: 0.80)")
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    df = pl.read_csv(args.input, ignore_errors=True)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    if args.id_col not in df.columns:
        sys.exit(f"ID column '{args.id_col}' not found. Available: {df.columns}")
    if args.seq_col not in df.columns:
        sys.exit(f"Sequence column '{args.seq_col}' not found. Available: {df.columns}")

    df = cluster_csv(df, args.id_col, args.seq_col, args.min_seq_id, args.coverage)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.output)
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
