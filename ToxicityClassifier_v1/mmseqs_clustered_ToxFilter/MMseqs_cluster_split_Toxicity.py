"""
cluster_split_screen.py

Given an embeddings CSV (columns: ID, <seq_col>, column_0..column_N, plus any
metadata), this script:

  1. Splits into three isolated dataframes by ID-based rules:
       df_original  — all sequences (no filtering)
       df_natural   — IDs NOT starting with "T0", NOT containing "mpnn",
                      NOT matching ^F\\d
       df_bindcraft — IDs starting with "T0"

  2. For each dataframe, runs MMseqs2 easy-cluster at 80% sequence identity
     and reports cluster statistics.

  3. Performs a cluster-based (no-leakage) seed-pool train/test split on each:
       - Split cluster representatives 80/20
       - Stratified by label if a label column is given AND clusters are
         sufficient; falls back to random split with a warning if not.
       - All members of a cluster follow their representative into train or test.

  4. Saves annotated CSVs to /stor/home/dhc837/ToxFilter_data/MMseqs2_output/
     and prints a full summary.

Usage:
    python cluster_split_screen.py --input embeddings.csv
    python cluster_split_screen.py --input embeddings.csv \\
        --seq-col Protein --label-col label \\
        --min-seq-id 0.80 --test-size 0.20 --seed 1282026
"""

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

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_SEQ_COL = "Protein_Sequence"
DEFAULT_ID_COL  = "ID"
EMBED_PREFIX    = "column_"
MMSEQS_THREADS  = os.cpu_count()
DEFAULT_OUT_DIR = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output"
# ─────────────────────────────────────────────────────────────────────────────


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
    name: str,
    id_col: str,
    seq_col: str,
    min_seq_id: float,
    coverage: float,
    keep_tmp: bool,
) -> pl.DataFrame:
    """Run MMseqs2, print cluster stats, return cluster assignments DataFrame."""
    tmp_dir = tempfile.mkdtemp(prefix=f"mmseqs_{name}_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")

    write_fasta(df, id_col, seq_col, fasta)
    print(f"  Running MMseqs2 ({len(df):,} seqs) ...", flush=True)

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

    print(f"  [{name}] {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, "
          f"singletons {n_single:,})")

    return cluster_df


def attach_clusters(df: pl.DataFrame, cluster_df: pl.DataFrame,
                    id_col: str) -> pl.DataFrame:
    """Join cluster rep onto df; singletons get themselves as rep."""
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
    id_col: str,
    label_col: str | None,
    test_size: float,
    seed: int,
    name: str,
) -> pl.DataFrame:
    """
    Seed-pool train/test split.

    Splits cluster representatives 80/20 (stratified by label if possible).
    Falls back to random with a warning if any class has too few clusters.
    All members follow their representative.
    """
    reps  = df.select("cluster_rep").unique()
    strat = None

    if label_col and label_col in df.columns:
        rep_labels = (
            df.group_by("cluster_rep")
            .agg(pl.col(label_col).mode().first().alias("rep_label"))
        )
        reps      = reps.join(rep_labels, on="cluster_rep", how="left")
        rep_ids   = reps["cluster_rep"].to_numpy()   # extract AFTER join
        label_arr = reps["rep_label"].to_numpy()

        min_needed = math.ceil(1.0 / test_size)
        too_few    = {cls: cnt for cls, cnt in Counter(label_arr).items()
                      if cnt < min_needed}

        if too_few:
            print(f"  WARNING [{name}]: stratified split not possible — "
                  f"classes with too few clusters (need ≥{min_needed}): "
                  + ", ".join(f"'{k}': {v}" for k, v in too_few.items()))
            print(f"  [{name}]: falling back to random (unstratified) split.")
        else:
            strat = label_arr
    else:
        rep_ids = reps["cluster_rep"].to_numpy()

    train_reps, test_reps = train_test_split(
        rep_ids,
        test_size=test_size,
        stratify=strat,
        random_state=seed,
    )

    split_map = pl.DataFrame({
        "cluster_rep": list(train_reps) + list(test_reps),
        "split":       ["train"] * len(train_reps) + ["test"] * len(test_reps),
    })
    return df.join(split_map, on="cluster_rep", how="left")


def print_split_summary(df: pl.DataFrame, name: str, label_col: str | None) -> None:
    print(f"\n  Split summary — {name}")
    print(f"  {'─' * 50}")
    for split in ["train", "test"]:
        sub        = df.filter(pl.col("split") == split)
        n_seqs     = len(sub)
        n_clusters = sub["cluster_rep"].n_unique()
        print(f"  {split.upper():6s}  seqs={n_seqs:>7,}  clusters={n_clusters:>6,}  "
              f"avg_size={n_seqs/n_clusters:.2f}")
        if label_col and label_col in df.columns:
            print(f"  {split.capitalize()} class distribution:")
            print(sub[label_col].value_counts().sort(label_col))


def process_dataframe(
    df: pl.DataFrame,
    name: str,
    id_col: str,
    seq_col: str,
    label_col: str | None,
    min_seq_id: float,
    coverage: float,
    test_size: float,
    seed: int,
    out_dir: Path,
    keep_tmp: bool,
) -> None:
    print(f"\n── {name}  ({len(df):,} seqs) ──")

    cluster_df = cluster_and_report(df, name, id_col, seq_col,
                                    min_seq_id, coverage, keep_tmp)
    df = attach_clusters(df, cluster_df, id_col)
    df = cluster_based_split(df, id_col, label_col, test_size, seed, name)
    print_split_summary(df, name, label_col)

    df.write_csv(out_dir / f"{name}.csv")
    df.filter(pl.col("split") == "train").write_csv(out_dir / f"{name}_train.csv")
    df.filter(pl.col("split") == "test").write_csv(out_dir  / f"{name}_test.csv")
    print(f"  Saved: {name}.csv  /  {name}_train.csv  /  {name}_test.csv")

    (
        cluster_df.group_by("rep_id")
        .agg(pl.len().alias("size"))
        .sort("size", descending=True)
        .write_csv(out_dir / f"{name}_cluster_sizes.csv")
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ID-based split → MMseqs2 clustering → seed-pool train/test split"
    )
    parser.add_argument("--input",      required=True,
                        help="Embeddings CSV (ID, seq_col, column_0..N, ...)")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seq-col",    default=DEFAULT_SEQ_COL)
    parser.add_argument("--id-col",     default=DEFAULT_ID_COL)
    parser.add_argument("--label-col",  default="label",
                        help="Label column for stratified split (default: 'label')")
    parser.add_argument("--min-seq-id", type=float, default=0.80)
    parser.add_argument("--coverage",   type=float, default=0.80)
    parser.add_argument("--test-size",  type=float, default=0.20)
    parser.add_argument("--seed",       type=int,   default=1282026)
    parser.add_argument("--keep-tmp",   action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")

    # ── 1. Load ───────────────────────────────────────────────────────────────
    print(f"\nLoading {args.input} ...")
    df_all     = pl.read_csv(args.input, ignore_errors=True)
    embed_cols = get_embedding_cols(df_all)
    df_all     = df_all.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))
    print(f"  {len(df_all):,} rows  |  {len(embed_cols)} embedding dims")

    if args.seq_col not in df_all.columns:
        sys.exit(f"Sequence column '{args.seq_col}' not found. "
                 f"Columns: {df_all.columns}")

    id_col = args.id_col

    # ── 2. ID-based split into three isolated dataframes ─────────────────────
    df_bindcraft = df_all.filter(
        pl.col(id_col).str.starts_with("T0")
    )
    df_natural = df_all.filter(
        ~pl.col(id_col).str.starts_with("T0") &
        ~pl.col(id_col).str.contains("mpnn") &
        ~pl.col(id_col).str.contains(r"^F\d")
    )
    df_original = df_all

    print(f"\nID-based split:")
    print(f"  df_original  (all)                          : {len(df_original):>7,} seqs")
    print(f"  df_natural   (non-T0, non-mpnn, non-F<n>)  : {len(df_natural):>7,} seqs")
    print(f"  df_bindcraft (T0 prefix)                    : {len(df_bindcraft):>7,} seqs")

    # ── 3. Cluster + split each dataframe ─────────────────────────────────────
    print("\n" + "=" * 55)
    print("CLUSTERING + TRAIN/TEST SPLIT")
    print("=" * 55)

    common = dict(
        id_col=id_col, seq_col=args.seq_col, label_col=args.label_col,
        min_seq_id=args.min_seq_id, coverage=args.coverage,
        test_size=args.test_size, seed=args.seed,
        out_dir=out, keep_tmp=args.keep_tmp,
    )

    for name, df in [
        ("df_original",  df_original),
        ("df_natural",   df_natural),
        ("df_bindcraft", df_bindcraft),
    ]:
        if len(df) == 0:
            print(f"\n── {name}: empty, skipping.")
            continue
        process_dataframe(df, name, **common)

    print("\nDone.")


if __name__ == "__main__":
    main()
