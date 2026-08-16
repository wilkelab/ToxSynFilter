"""
depleted_vs_enriched/build_splits.py

Build a depleted-vs-enriched ToxFilter split set for the BindCraft head.

The shipped BC head is binary: label=1 iff (padj < 0.05 AND log2FC < -1.0), and the
label=0 class merges "significantly enriched" with "not significant". This script
throws away the not-significant middle entirely and keeps only the two significant
tails, so the classifier is asked a different question:

    label = 1   depleted   padj < 0.05  AND  log2FC < -1.0
    label = 0   enriched   padj < 0.05  AND  log2FC > +1.0
    (dropped)   ns         everything else

Depleted stays the positive class so every precision/recall/threshold semantic in
01_train_toxfilter.py carries over unchanged.

No re-embedding and no MMseqs2 run. ESMC embeddings and `cluster_rep` are lifted from
the canonical seed-5132030 split CSVs; only the label and the train/test assignment are
recomputed. The train/test split is redone from scratch at the cluster level on the
filtered set, so the resulting test set does NOT match the canonical BC test set and
these numbers are not directly comparable to the shipped head's.

The 4 sentinel clusters stay held out, exactly as in 00_cluster_and_split.py.

Usage:
    python build_splits.py
    python build_splits.py --seed 5132030 --output-dir ./splits
"""
from pathlib import Path


def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

import sys                                                    # noqa: E402
sys.path.insert(0, str(_REPO))
from data_paths import splits_dir as canonical_splits_dir     # noqa: E402

# ==================== CONFIGURATION ====================
SOURCE_SEED   = 5132030          # which canonical split set to lift embeddings/clusters from
SEED          = 5132030          # random_state for the NEW train/test split
DESEQ_CSV     = _REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv"
OUTPUT_DIR    = Path(__file__).resolve().parent / "splits"
TRAIN_FRAC    = 0.80
PADJ_THRESHOLD = 0.05
L2FC_THRESHOLD = 1.0             # |log2FC| must exceed this on the correct side
N_EMBED_DIMS  = 960
# =======================================================

import argparse                                              # noqa: E402
from collections import Counter                              # noqa: E402

import polars as pl                                          # noqa: E402
from sklearn.model_selection import train_test_split         # noqa: E402


def load_bindcraft_rows(src_dir):
    """All BindCraft rows from the canonical split set, with their cluster_rep intact.

    Train + Test + sentinel is the complete BC set (5407 + 1344 + 8 = 6759 at seed
    5132030), i.e. every design that survived the baseMean >= 5 filter in
    00_consolidate_data.py.
    """
    frames = []
    for fname in ["Train_bindcraft.csv", "Test_bindcraft.csv", "sentinel.csv"]:
        path = src_dir / fname
        if not path.exists():
            raise SystemExit(f"Missing canonical split file: {path}")
        df = pl.read_csv(path)
        if fname == "sentinel.csv":
            df = df.filter(pl.col("source_class") == "bindcraft")
        frames.append(df)
        print(f"  {fname:24s} {len(df):>6,} rows")
    df = pl.concat(frames, how="vertical")
    before = len(df)
    # maintain_order=True: polars' unique() is order-non-deterministic by default, and row
    # order is not cosmetic here — StratifiedGroupKFold assigns folds by position, so a
    # reshuffled frame silently changes the OOF scores. Sorting by ID below pins it fully.
    df = df.unique(subset=["ID"], keep="first", maintain_order=True).sort("ID")
    if len(df) < before:
        print(f"  Removed {before - len(df):,} duplicate IDs")
    return df


def assign_significance_class(df, deseq_csv):
    """Join DESeq2 stats on ID and derive the 3-way significance class."""
    stats = pl.read_csv(deseq_csv, ignore_errors=True).select(
        ["ID", "baseMean", "log2FoldChange", "padj"]
    )
    df = df.join(stats, on="ID", how="left")
    n_null = int(df["padj"].is_null().sum())
    if n_null:
        raise SystemExit(
            f"{n_null} BindCraft rows failed to join DESeq2 stats on ID. The split CSVs "
            f"and {deseq_csv} must cover the same design set."
        )
    return df.with_columns(
        pl.when((pl.col("padj") < PADJ_THRESHOLD) &
                (pl.col("log2FoldChange") < -L2FC_THRESHOLD)).then(pl.lit("depleted"))
        .when((pl.col("padj") < PADJ_THRESHOLD) &
              (pl.col("log2FoldChange") > L2FC_THRESHOLD)).then(pl.lit("enriched"))
        .otherwise(pl.lit("ns"))
        .alias("sig_class")
    )


def check_against_shipped_label(df):
    """Gate: `depleted` must reproduce the shipped binary label exactly.

    The shipped label is defined by the same rule (padj < 0.05 AND log2FC < -1.0), so if
    these ever disagree the DESeq2 CSV has drifted from the one the splits were built
    from and nothing downstream is interpretable.
    """
    mismatch = df.filter(
        (pl.col("sig_class") == "depleted") != (pl.col("label") == 1)
    )
    if len(mismatch):
        raise SystemExit(
            f"INTEGRITY ERROR: {len(mismatch)} row(s) where sig_class=='depleted' "
            f"disagrees with the shipped label==1. Example IDs: "
            f"{mismatch['ID'].head(5).to_list()}"
        )
    print(f"  [gate] 'depleted' reproduces the shipped label==1 on all {len(df):,} rows")


def relabel(df):
    """depleted -> label 1 (positive), enriched -> label 0. Drops ns."""
    df = df.filter(pl.col("sig_class") != "ns")
    return df.with_columns([
        pl.when(pl.col("sig_class") == "depleted").then(1).otherwise(0)
          .cast(pl.Int64).alias("label"),
        pl.concat_str([pl.col("source_class"), pl.lit("_"), pl.col("sig_class")])
          .alias("compound_label"),
    ])


def cluster_level_split(df, train_frac, seed):
    """Fresh 80/20 split at the cluster level, stratified on per-cluster majority class.

    Splitting on cluster_rep rather than on rows is what keeps homologues from
    straddling the train/test boundary; it is the same guarantee 00_cluster_and_split.py
    provides, re-derived on the filtered set.
    """
    test_frac = 1.0 - train_frac
    # `.mode()` returns ties in arbitrary order, so `.mode().first()` alone picks a
    # different majority class for tied clusters (1 depleted + 1 enriched) on every run
    # — which silently changes the stratification and therefore the split. Sorting before
    # .first() makes the tie-break deterministic (alphabetical: depleted wins a tie).
    rep_labels = (
        df.group_by("cluster_rep")
        .agg(pl.col("compound_label").mode().sort().first().alias("rep_class"))
        .sort("cluster_rep")
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    counts = Counter(label_arr)
    print(f"  {len(rep_ids):,} clusters  ({dict(counts)})")
    strat = label_arr
    if min(counts.values()) < 2:
        print("  WARNING: a class has <2 clusters; falling back to unstratified split")
        strat = None

    train_reps, test_reps = train_test_split(
        rep_ids, test_size=test_frac, stratify=strat, random_state=seed,
    )
    split_map = pl.DataFrame({
        "cluster_rep": list(train_reps) + list(test_reps),
        "_new_split": ["train"] * len(train_reps) + ["test"] * len(test_reps),
    })
    return (df.drop("split")
              .join(split_map, on="cluster_rep", how="left")
              .rename({"_new_split": "split"}))


def summarise(train, test, sent):
    rows = []
    for name, sub in [("train", train), ("test", test), ("sentinel", sent)]:
        rows.append({
            "split":       name,
            "n_rows":      len(sub),
            "n_clusters":  sub["cluster_rep"].n_unique(),
            "n_depleted":  int((sub["label"] == 1).sum()),
            "n_enriched":  int((sub["label"] == 0).sum()),
            "frac_depleted": (round(float((sub["label"] == 1).mean()), 4)
                              if len(sub) else None),
        })
    return pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-seed", type=int, default=SOURCE_SEED,
                    help="Canonical split set to lift embeddings and cluster_rep from.")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="random_state for the NEW cluster-level train/test split.")
    ap.add_argument("--deseq-csv", default=str(DESEQ_CSV))
    ap.add_argument("--output-dir", default=str(OUTPUT_DIR))
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite a non-empty output directory.")
    args = ap.parse_args()

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(
            f"Refusing to overwrite: {out} exists and is non-empty. Pass --force."
        )
    out.mkdir(parents=True, exist_ok=True)

    src_dir = canonical_splits_dir(args.source_seed)
    print(f"Source splits: {src_dir}")
    print(f"Output:        {out}\n")

    print("Loading BindCraft rows ...")
    df = load_bindcraft_rows(src_dir)
    print(f"  Total BindCraft rows: {len(df):,}\n")

    print(f"Joining DESeq2 stats from {args.deseq_csv} ...")
    df = assign_significance_class(df, args.deseq_csv)
    vc = df.group_by("sig_class").len().sort("sig_class")
    for row in vc.iter_rows(named=True):
        print(f"  {row['sig_class']:10s} {row['len']:>6,}")
    check_against_shipped_label(df)

    print("\nFiltering to the two significant tails and relabelling ...")
    df = relabel(df)
    print(f"  Kept {len(df):,} rows "
          f"({int((df['label'] == 1).sum()):,} depleted / "
          f"{int((df['label'] == 0).sum()):,} enriched)")

    # Sentinel clusters stay held out, exactly as in 00_cluster_and_split.py.
    sent  = df.filter(pl.col("split") == "sentinel")
    rest  = df.filter(pl.col("split") != "sentinel")
    print(f"  Sentinel rows held out: {len(sent):,} "
          f"({sent['cluster_rep'].n_unique()} cluster(s))")

    print(f"\nFresh {round(args.train_frac*100)}/{round((1-args.train_frac)*100)} "
          f"cluster-level split (random_state={args.seed}) ...")
    rest = cluster_level_split(rest, args.train_frac, args.seed)

    train = rest.filter(pl.col("split") == "train")
    test  = rest.filter(pl.col("split") == "test")

    # ── Integrity checks ──────────────────────────────────────────────────────
    overlap = set(train["cluster_rep"].to_list()) & set(test["cluster_rep"].to_list())
    assert not overlap, f"INTEGRITY ERROR: {len(overlap)} cluster_rep(s) in both splits"
    sent_reps = set(sent["cluster_rep"].to_list())
    leak = sent_reps & (set(train["cluster_rep"].to_list()) |
                        set(test["cluster_rep"].to_list()))
    assert not leak, f"INTEGRITY ERROR: {len(leak)} sentinel cluster_rep(s) leaked"
    assert len(train) + len(test) + len(sent) == len(df), "row count mismatch"
    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
    missing = [c for c in feature_cols if c not in train.columns]
    assert not missing, f"missing {len(missing)} embedding columns, e.g. {missing[:3]}"
    assert set(train["label"].unique().to_list()) == {0, 1}, "train is single-class"
    assert set(test["label"].unique().to_list()) == {0, 1}, "test is single-class"
    print("  Integrity checks passed (no cluster crosses train/test, no sentinel leak)")

    # ── Save ──────────────────────────────────────────────────────────────────
    # Filenames match what 01_train_toxfilter.py expects for --head bc.
    # Sort by ID on the way out so the written files are byte-reproducible run to run
    # (the join in cluster_level_split() is another place order can drift).
    train, test, sent = train.sort("ID"), test.sort("ID"), sent.sort("ID")
    saves = {
        "Train_bindcraft.csv": train,
        "Test_bindcraft.csv":  test,
        "sentinel.csv":        sent,
    }
    print()
    for fname, subset in saves.items():
        subset.write_csv(out / fname)
        print(f"  Saved {fname:24s} ({len(subset):>5,} rows)")

    # Select before concat: cluster_level_split() moves `split` to the end of the frame
    # it rebuilds, so train/test and sent no longer share a column ORDER even though they
    # share the same column names, and a plain vstack rejects that.
    audit_cols = ["ID", "cluster_rep", "source_class", "sig_class", "label",
                  "baseMean", "log2FoldChange", "padj", "split"]
    pl.concat([f.select(audit_cols) for f in (train, test, sent)],
              how="vertical").write_csv(out / "cluster_assignments.csv")
    print(f"  Saved {'cluster_assignments.csv':24s} ({len(df):>5,} rows)")

    summary = summarise(train, test, sent)
    summary.write_csv(out / "split_summary.csv")
    print(f"  Saved {'split_summary.csv':24s}\n")
    print(summary)


if __name__ == "__main__":
    main()
