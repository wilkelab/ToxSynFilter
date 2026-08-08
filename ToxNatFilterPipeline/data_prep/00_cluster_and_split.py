"""
ToxNatFilterPipeline/data_prep/00_cluster_and_split.py

Homology-aware 80/20 train/test split with sentinel cluster holdout.
Sentinel clusters are held out before any splitting and used only as a qualitative
biological sanity check — not in model fitting, threshold selection, or formal metrics.

Key differences from holdoutDoubleFilter/01_prepare_splits.py:
  - Sentinel cluster holdout before splitting
  - 80/20 two-way split (train/test) — no validation set
  - Saves sentinel.csv, sentinel_cluster_summary.csv, cluster_assignments.csv

Usage:
    python 00_cluster_and_split.py
    python 00_cluster_and_split.py --output-dir /path/to/splits --seed 4152026
"""

import sys as _sys
from pathlib import Path as _Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = _Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_sys.path.insert(0, str(_find_repo_root()))
from data_paths import DF_ORIGINAL, UNIREF_EMBEDDINGS, STANDALONE_SPLITS_SINK

# ==================== CONFIGURATION ====================
INPUT_CSV        = str(DF_ORIGINAL)         # mfix-corrected (BC MM fix); NOT the pre-mfix df_original_20260501.csv
UNIREF_CSV       = str(UNIREF_EMBEDDINGS)
# This script WRITES here. The default is deliberately NOT a canonical
# splits_mfix0611_seed<S>/ dir: a bare run would otherwise overwrite the exact splits
# models/mfix0611/ was trained on, and MMseqs2 is unseeded so it could not reproduce
# them. orchestrate_seed_sensitivity.py always passes --output-dir explicitly.
OUTPUT_DIR       = str(STANDALONE_SPLITS_SINK)
BINDCRAFT_PREFIX = "T0"
MIN_SEQ_ID       = 0.30
COVERAGE         = 0.80
TRAIN_FRAC       = 0.80   # test = 0.20
SEED             = 5132026
ID_COL           = "ID"
LABEL_COL        = "label"
# =======================================================

SENTINEL_IDS = {"t08a0445", "t08a0263", "t08a0152", "t03a0593"}  # case-insensitive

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

SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"] #generalized from "sequence" to allow for different column names in input CSVs
EMBED_PREFIX       = "column_" #embeddings start with "column_" in the input CSVs
MMSEQS_THREADS     = os.cpu_count() #use all available CPU threads for MMseqs2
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


def cluster_all(df, id_col, seq_col, min_seq_id, coverage, keep_tmp):
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_revamped_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")
    write_fasta(df, id_col, seq_col, fasta)
    print(f"  Running MMseqs2 on {len(df):,} sequences at {min_seq_id*100:.0f}% identity ...", flush=True)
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
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}), on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def assign_sentinel_clusters(df, sentinel_ids):
    """Identify cluster_reps for sentinel IDs; tag entire cluster as 'sentinel'."""
    id_lower = df["_id_lower"] if "_id_lower" in df.columns else pl.col(ID_COL).str.to_lowercase()
    df = df.with_columns(pl.col(ID_COL).str.to_lowercase().alias("_id_lower"))
    matched = df.filter(pl.col("_id_lower").is_in(sentinel_ids))
    n_matched = len(matched)
    if n_matched < len(sentinel_ids):
        unmatched = sentinel_ids - set(matched["_id_lower"].to_list())
        print(f"  WARNING: {len(unmatched)} sentinel ID(s) not found in data: {unmatched}")
    sentinel_reps = set(matched["cluster_rep"].to_list())
    print(f"  Sentinel IDs matched: {n_matched}/{len(sentinel_ids)}")
    print(f"  Sentinel cluster reps (entire cluster held out): {len(sentinel_reps)}")
    df = df.drop("_id_lower")
    return df, sentinel_reps


def two_way_split(df, train_frac, seed):
    """Split at cluster level: train_frac / (1 - train_frac) train/test."""
    test_frac = 1.0 - train_frac

    labeled = df.filter(pl.col(SOURCE_CLASS_COL) != UNIREF_LABEL)
    uniref  = df.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL)

    rep_labels = (
        labeled.group_by("cluster_rep")
        .agg(pl.col(COMPOUND_LABEL_COL).mode().first().alias("rep_class"))
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    min_needed = math.ceil(1.0 / test_frac)
    too_few = {cls: cnt for cls, cnt in Counter(label_arr).items() if cnt < min_needed}
    strat = label_arr
    if too_few:
        print(f"  WARNING: stratified split not possible for classes (need ≥{min_needed}): "
              + ", ".join(f"'{k}': {v}" for k, v in too_few.items()))
        strat = None

    train_reps, test_reps = train_test_split(
        rep_ids, test_size=test_frac, stratify=strat, random_state=seed,
    )

    # UniRef: split remainder not already assigned via labeled cluster overlap
    labeled_reps = set(train_reps) | set(test_reps)
    pure_uniref_reps = [r for r in uniref["cluster_rep"].unique().to_list()
                        if r not in labeled_reps]
    ui_train, ui_test = train_test_split(pure_uniref_reps, test_size=test_frac, random_state=seed)

    split_map = pl.DataFrame({
        "cluster_rep": (list(train_reps) + list(test_reps) +
                        list(ui_train) + list(ui_test)),
        "split": (["train"] * len(train_reps) + ["test"] * len(test_reps) +
                  ["train"] * len(ui_train) + ["test"] * len(ui_test)),
    })
    return df.join(split_map, on="cluster_rep", how="left")


def print_split_summary(df):
    print(f"\n  Split summary")
    print(f"  {'─' * 60}")
    for split in ["train", "test", "sentinel"]:
        sub = df.filter(pl.col("split") == split)
        if len(sub) == 0:
            continue
        n_clusters = sub["cluster_rep"].n_unique()
        print(f"  {split.upper():12s}  seqs={len(sub):>7,}  clusters={n_clusters:>6,}")
        vc = sub[COMPOUND_LABEL_COL].value_counts().sort(COMPOUND_LABEL_COL)
        for row in vc.iter_rows(named=True):
            print(f"               {row[COMPOUND_LABEL_COL]:30s} {row['count']:>6,}")


def main():
    parser = argparse.ArgumentParser(description="Cluster + 3-way split for revamped ToxFilter")
    parser.add_argument("--input",       default=INPUT_CSV)
    parser.add_argument("--uniref",      default=UNIREF_CSV)
    parser.add_argument("--output-dir",  default=OUTPUT_DIR)
    parser.add_argument("--min-seq-id",  type=float, default=MIN_SEQ_ID)
    parser.add_argument("--coverage",    type=float, default=COVERAGE)
    parser.add_argument("--train-frac",  type=float, default=TRAIN_FRAC)
    parser.add_argument("--seed",        type=int,   default=SEED)
    parser.add_argument("--keep-tmp",    action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Allow overwriting an existing non-empty output directory.")
    parser.add_argument("--min-bc-mm", type=int, default=100,
                        help="Guard: minimum number of BindCraft sequences expected to start with 'MM' "
                             "(the start-codon mfix signature; ~127 in df_original_mfix0603). If fewer are "
                             "found in the final splits, the run aborts — this catches accidentally using "
                             "the pre-mfix df_original. Set 0 to disable (e.g. intentional pre-mfix baseline).")
    args = parser.parse_args()

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(
            f"Refusing to regenerate splits: {out} already exists and is non-empty.\n"
            f"Splits are non-deterministic across MMseqs2 runs (multi-threaded clustering),\n"
            f"so regenerating will silently invalidate every downstream model.\n"
            f"Pass --force to overwrite, or delete the directory explicitly first."
        )
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out}")

    # ── Load labeled sequences (metagenomic + bindcraft) ──────────────────────
    print(f"\nLoading {args.input} ...")
    df = pl.read_csv(args.input, ignore_errors=True)
    embed_cols = get_embedding_cols(df)
    df = df.filter(~pl.any_horizontal(pl.col(embed_cols).is_null()))
    before = len(df)
    df = df.filter(~pl.col(ID_COL).str.contains(r"^F\d"))
    if len(df) < before:
        print(f"  Removed {before - len(df):,} rows with IDs matching F+digit pattern")
    for col in ["cluster_rep", "split", COMPOUND_LABEL_COL]:
        if col in df.columns:
            df = df.drop(col)
    before_dedup = len(df)
    df = df.unique(subset=[ID_COL], keep="first")
    if len(df) < before_dedup:
        print(f"  Removed {before_dedup - len(df):,} duplicate IDs")
    print(f"  {len(df):,} rows  |  {len(embed_cols)} embedding dims")

    seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
    if seq_col is None:
        sys.exit(f"No sequence column found. Tried: {SEQ_COL_CANDIDATES}")
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})

    if SOURCE_CLASS_COL not in df.columns:
        df = df.with_columns(
            pl.when(pl.col(ID_COL).str.starts_with(BINDCRAFT_PREFIX))
            .then(pl.lit("bindcraft"))
            .otherwise(pl.lit("metagenomic"))
            .alias(SOURCE_CLASS_COL)
        )
    df = df.with_columns(
        pl.when(pl.col(LABEL_COL) == 1).then(pl.lit("toxic")).otherwise(pl.lit("nontoxic")).alias("_tox"),
    ).with_columns(
        pl.concat_str([pl.col(SOURCE_CLASS_COL), pl.lit("_"), pl.col("_tox")]).alias(COMPOUND_LABEL_COL)
    ).drop("_tox")

    # ── Load UniRef ────────────────────────────────────────────────────────────
    print(f"\nLoading uniref50: {args.uniref} ...")
    df_uniref = pl.read_csv(args.uniref, ignore_errors=True)
    uniref_embed_cols = get_embedding_cols(df_uniref)
    df_uniref = df_uniref.filter(~pl.any_horizontal(pl.col(uniref_embed_cols).is_null()))
    uniref_seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df_uniref.columns), None)
    if uniref_seq_col is None:
        sys.exit(f"No sequence column in uniref CSV. Tried: {SEQ_COL_CANDIDATES}")
    if uniref_seq_col != "sequence":
        df_uniref = df_uniref.rename({uniref_seq_col: "sequence"})
    for col in ["cluster_rep", "split", SOURCE_CLASS_COL, COMPOUND_LABEL_COL]:
        if col in df_uniref.columns:
            df_uniref = df_uniref.drop(col)
    before_dedup = len(df_uniref)
    df_uniref = df_uniref.unique(subset=[ID_COL], keep="first")
    if len(df_uniref) < before_dedup:
        print(f"  Removed {before_dedup - len(df_uniref):,} duplicate UniRef IDs")
    df_uniref = df_uniref.with_columns([
        pl.lit(UNIREF_LABEL).alias(SOURCE_CLASS_COL),
        pl.lit(UNIREF_LABEL).alias(COMPOUND_LABEL_COL),
    ])
    print(f"  {len(df_uniref):,} rows")

    df = pl.concat([df, df_uniref], how="diagonal")
    print(f"\n  Class distribution:")
    print(df[COMPOUND_LABEL_COL].value_counts().sort(COMPOUND_LABEL_COL))

    # ── Cluster ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nCLUSTERING\n{'='*60}")
    cluster_df = cluster_all(df, ID_COL, "sequence", args.min_seq_id, args.coverage, args.keep_tmp)
    df = attach_clusters(df, cluster_df, ID_COL)

    # ── Sentinel holdout ───────────────────────────────────────────────────────
    print(f"\n{'='*60}\nSENTINEL HOLDOUT\n{'='*60}")
    df, sentinel_reps = assign_sentinel_clusters(df, SENTINEL_IDS)
    df = df.with_columns(
        pl.when(pl.col("cluster_rep").is_in(list(sentinel_reps)))
        .then(pl.lit("sentinel"))
        .otherwise(pl.lit(None))
        .alias("split")
    )
    df_sentinel    = df.filter(pl.col("split") == "sentinel")
    df_non_sentinel = df.filter(pl.col("split").is_null()).drop("split")
    print(f"  Sequences in sentinel clusters: {len(df_sentinel):,}")
    n_labeled_sent = len(df_sentinel.filter(pl.col(SOURCE_CLASS_COL) != UNIREF_LABEL))
    n_uniref_sent  = len(df_sentinel.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL))
    print(f"    Labeled (meta/bc): {n_labeled_sent:,}  |  UniRef: {n_uniref_sent:,}")

    # ── 80/20 split ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nTRAIN / TEST SPLIT (80/20)\n{'='*60}")
    df_non_sentinel = two_way_split(df_non_sentinel, args.train_frac, args.seed)

    # Combine back
    df = pl.concat([df_non_sentinel, df_sentinel], how="diagonal")

    # Integrity check: no sentinel cluster_rep appears in other splits
    sent_reps_in_data  = set(df.filter(pl.col("split") == "sentinel")["cluster_rep"].to_list())
    other_reps_in_data = set(df.filter(pl.col("split") != "sentinel")["cluster_rep"].to_list())
    leakage = sent_reps_in_data & other_reps_in_data
    assert len(leakage) == 0, f"INTEGRITY ERROR: {len(leakage)} sentinel cluster_rep(s) appear in other splits!"

    # Check no cluster_rep crosses train/val/test boundaries
    for rep, group in df.filter(pl.col("split") != "sentinel").group_by("cluster_rep"):
        splits_for_rep = set(group["split"].to_list())
        assert len(splits_for_rep) == 1, f"INTEGRITY ERROR: cluster_rep {rep} appears in splits {splits_for_rep}"

    print_split_summary(df)

    # ── Save ───────────────────────────────────────────────────────────────────
    train = df.filter(pl.col("split") == "train")
    test  = df.filter(pl.col("split") == "test")
    sent  = df.filter(pl.col("split") == "sentinel")

    saves = {
        "train.csv":             train,
        "test.csv":              test,
        "sentinel.csv":          sent,
        "Train_metagenomic.csv": train.filter(pl.col(SOURCE_CLASS_COL) == "metagenomic"),
        "Test_metagenomic.csv":  test.filter(pl.col(SOURCE_CLASS_COL) == "metagenomic"),
        "Train_bindcraft.csv":   train.filter(pl.col(SOURCE_CLASS_COL) == "bindcraft"),
        "Test_bindcraft.csv":    test.filter(pl.col(SOURCE_CLASS_COL) == "bindcraft"),
        "Train_uniref.csv":      train.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL),
        "Test_uniref.csv":       test.filter(pl.col(SOURCE_CLASS_COL) == UNIREF_LABEL),
        "Test_combined.csv":     test,
    }
    for fname, subset in saves.items():
        subset.write_csv(out / fname)
        print(f"  Saved {fname:35s}  ({len(subset):,} rows)")

    # ── mfix guard: confirm the BC start-codon fix is present ──────────────────
    # The mfix corrected ~127 BindCraft designs from single-M to MM. If the input
    # was the pre-mfix df_original, BC MM count is 0 → abort so it can't silently
    # train on uncorrected embeddings (the exact failure that wasted a 3-day run).
    bc_all = pl.concat([saves["Train_bindcraft.csv"], saves["Test_bindcraft.csv"]])
    n_bc_mm = bc_all.filter(pl.col("sequence").str.starts_with("MM")).height
    print(f"\n  [mfix guard] BindCraft sequences starting with 'MM': {n_bc_mm} "
          f"(expected ~127; threshold --min-bc-mm={args.min_bc_mm})")
    if n_bc_mm < args.min_bc_mm:
        raise SystemExit(
            f"\nABORT: only {n_bc_mm} BindCraft 'MM' sequences found (< {args.min_bc_mm}).\n"
            f"This means the input '{args.input}' is likely the PRE-MFIX df_original.\n"
            f"Use --input .../df_original_mfix0603.csv, or pass --min-bc-mm 0 to intentionally\n"
            f"build a pre-mfix baseline. Splits were written but downstream training must NOT\n"
            f"use them as the mfix run.")

    # Cluster assignments audit trail
    df.select([ID_COL, "cluster_rep", SOURCE_CLASS_COL, "split"]).write_csv(out / "cluster_assignments.csv")
    print(f"  Saved cluster_assignments.csv  ({len(df):,} rows)")

    # Sentinel summary
    pl.DataFrame({
        "n_sentinel_ids":             [len(SENTINEL_IDS)],
        "n_sentinel_ids_matched":     [len(df.filter(pl.col(ID_COL).str.to_lowercase().is_in(SENTINEL_IDS)))],
        "n_sentinel_cluster_reps":    [len(sentinel_reps)],
        "n_sentinel_sequences_total": [len(sent)],
        "n_sentinel_labeled":         [n_labeled_sent],
        "n_sentinel_uniref":          [n_uniref_sent],
    }).write_csv(out / "sentinel_cluster_summary.csv")
    print(f"  Saved sentinel_cluster_summary.csv")

    # Cluster sizes
    cluster_df.group_by("rep_id").agg(pl.len().alias("size")).sort("size", descending=True).write_csv(out / "cluster_sizes.csv")
    print(f"\nDone. Splits saved to {out}")


if __name__ == "__main__":
    main()
