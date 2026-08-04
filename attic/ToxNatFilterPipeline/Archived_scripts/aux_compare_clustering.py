"""
ToxNatFilterPipeline/aux_compare_clustering.py

Compare cluster counts at different sequence identity thresholds (30% vs 80%)
without running full splits/training. Uses the same input data as the pipeline.

Quick clustering comparison: loads input CSVs, runs MMseqs2 at both thresholds,
prints cluster statistics.

Usage:
    python aux_compare_clustering.py
    python aux_compare_clustering.py --min-seq-id-1 0.30 --min-seq-id-2 0.80
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import polars as pl

# ==================== CONFIGURATION ====================
INPUT_CSV = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
UNIREF_CSV = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"
COVERAGE = 0.80
MMSEQS_THREADS = os.cpu_count()
SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"]
# =======================================================


def get_seq_col(df):
    """Find the sequence column in a dataframe."""
    for col in SEQ_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


def write_fasta(df, id_col, seq_col, path):
    """Write sequences to FASTA file."""
    with open(path, "w") as f:
        for seq_id, seq in df.select([id_col, seq_col]).iter_rows():
            f.write(f">{seq_id}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp, min_seq_id, coverage, threads):
    """Run MMseqs2 clustering."""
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


def check_sentinel_clustering(tsv, sentinel_ids):
    """Check if sentinel sequences are singletons or grouped."""
    df = pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )

    sentinel_results = {}
    for sentinel_id in sentinel_ids:
        # Find this sentinel in the clusters
        sentinel_rows = df.filter(pl.col("member_id").str.to_lowercase() == sentinel_id.lower())
        if sentinel_rows.is_empty():
            sentinel_results[sentinel_id] = {"status": "not_found"}
        else:
            rep = sentinel_rows[0, "rep_id"]
            cluster_members = df.filter(pl.col("rep_id") == rep)
            n_members = len(cluster_members)
            is_singleton = n_members == 1

            sentinel_results[sentinel_id] = {
                "status": "singleton" if is_singleton else "grouped",
                "cluster_rep": str(rep),
                "cluster_size": n_members,
                "cluster_members": [str(m) for m in cluster_members["member_id"].to_list()],
            }

    return sentinel_results


def parse_clusters(tsv, source_df):
    """Parse MMseqs2 cluster TSV and return statistics, optionally filtered by source."""
    df = pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )
    # Merge with source class
    df = df.join(
        source_df.select(["ID", "source_class"]),
        left_on="member_id",
        right_on="ID",
        how="left"
    )

    results = {}

    # Overall stats
    n_clusters = df["rep_id"].n_unique()
    sizes = df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_singletons = (sizes == 1).sum()
    n_seqs = len(df)

    results["overall"] = {
        "n_seqs": n_seqs,
        "n_clusters": n_clusters,
        "avg_cluster_size": n_seqs / n_clusters,
        "max_cluster_size": int(sizes.max()),
        "n_singletons": n_singletons,
    }

    # Per-source stats
    for source in ["bindcraft", "metagenomic", "uniref"]:
        df_src = df.filter(pl.col("source_class") == source)
        if len(df_src) == 0:
            continue

        n_clust = df_src["rep_id"].n_unique()
        sizes_src = df_src.group_by("rep_id").agg(pl.len().alias("size"))["size"]
        n_single = (sizes_src == 1).sum()
        n_seq = len(df_src)

        results[source] = {
            "n_seqs": n_seq,
            "n_clusters": n_clust,
            "avg_cluster_size": n_seq / n_clust if n_clust > 0 else 0,
            "max_cluster_size": int(sizes_src.max()) if len(sizes_src) > 0 else 0,
            "n_singletons": n_single,
        }

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare MMseqs2 clustering at different identity thresholds"
    )
    parser.add_argument("--input-csv", default=INPUT_CSV,
                        help="Input embeddings CSV")
    parser.add_argument("--uniref-csv", default=UNIREF_CSV,
                        help="UniRef embeddings CSV")
    parser.add_argument("--coverage", type=float, default=COVERAGE,
                        help="MMseqs2 coverage threshold")
    parser.add_argument("--min-seq-id-1", type=float, default=0.30,
                        help="First identity threshold (e.g., 0.30)")
    parser.add_argument("--min-seq-id-2", type=float, default=0.80,
                        help="Second identity threshold (e.g., 0.80)")
    args = parser.parse_args()

    print(f"Loading input data ...")
    df = pl.read_csv(args.input_csv)
    seq_col = get_seq_col(df)
    if seq_col is None:
        sys.exit(f"No sequence column found in {args.input_csv}")
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})

    # Infer source class (bindcraft starts with T0, metagenomic doesn't)
    df = df.with_columns(
        pl.when(pl.col("ID").str.starts_with("T0"))
        .then(pl.lit("bindcraft"))
        .otherwise(pl.lit("metagenomic"))
        .alias("source_class")
    )

    bc_count = (df["source_class"] == "bindcraft").sum()
    meta_count = (df["source_class"] == "metagenomic").sum()
    print(f"  Main data: {len(df):,} sequences ({bc_count:,} bindcraft, {meta_count:,} metagenomic)")

    # Load and concatenate UniRef
    print(f"Loading UniRef ...")
    df_uniref = pl.read_csv(args.uniref_csv, ignore_errors=True)
    uniref_seq_col = get_seq_col(df_uniref)
    if uniref_seq_col is None:
        sys.exit(f"No sequence column found in {args.uniref_csv}")
    if uniref_seq_col != "sequence":
        df_uniref = df_uniref.rename({uniref_seq_col: "sequence"})

    # Remove duplicates and concatenate
    before = len(df_uniref)
    df_uniref = df_uniref.unique(subset=["ID"], keep="first")
    if len(df_uniref) < before:
        print(f"  Removed {before - len(df_uniref):,} duplicate UniRef IDs")
    df_uniref = df_uniref.with_columns(pl.lit("uniref").alias("source_class"))
    print(f"  UniRef: {len(df_uniref):,} sequences")

    df_combined = pl.concat([df, df_uniref], how="diagonal")
    print(f"  Total: {len(df_combined):,} sequences")

    # Load real sentinel IDs from CSV
    print(f"Loading sentinel IDs ...")
    sentinel_csv = str(_REPO / "ToxNatFilterPipeline/sentinel_ids.csv")
    if os.path.exists(sentinel_csv):
        sentinels_df = pl.read_csv(sentinel_csv)
        sentinel_ids = sentinels_df["ID"].to_list()
        print(f"  Found {len(sentinel_ids)} sentinels: {', '.join(sentinel_ids)}")
    else:
        print(f"  ⚠️  Sentinel CSV not found at {sentinel_csv}, using defaults")
        sentinel_ids = ["T03A0593", "T08A0263", "T08A0152", "T08A0445"]

    # Cluster at both thresholds
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_compare_")
    fasta = os.path.join(tmp_dir, "seqs.fa")

    try:
        write_fasta(df_combined, "ID", "sequence", fasta)

        results = {}
        sentinel_results = {}
        for identity in [args.min_seq_id_1, args.min_seq_id_2]:
            print(f"\nClustering at {identity*100:.0f}% identity, {args.coverage*100:.0f}% coverage ...")
            pfx = os.path.join(tmp_dir, f"out_{int(identity*100)}")
            tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, f"tmp_{int(identity*100)}"),
                             identity, args.coverage, MMSEQS_THREADS)
            stats = parse_clusters(tsv, df_combined)
            sent_stats = check_sentinel_clustering(tsv, sentinel_ids)
            results[identity] = stats
            sentinel_results[identity] = sent_stats

            # Overall
            s = stats["overall"]
            print(f"  Overall: {s['n_seqs']:,} seqs → {s['n_clusters']:,} clusters")
            print(f"    Average size: {s['avg_cluster_size']:.1f}")
            print(f"    Max size: {s['max_cluster_size']:,}")
            print(f"    Singletons: {s['n_singletons']:,} ({100*s['n_singletons']/s['n_seqs']:.1f}%)")

            # Per-source
            for source in ["bindcraft", "metagenomic", "uniref"]:
                if source in stats:
                    s = stats[source]
                    print(f"  {source.capitalize()}: {s['n_seqs']:,} seqs → {s['n_clusters']:,} clusters "
                          f"(avg size: {s['avg_cluster_size']:.1f}, singletons: {100*s['n_singletons']/s['n_seqs']:.1f}%)")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Summary comparison
    print(f"\n{'='*70}")
    print(f"SUMMARY: Clustering Comparison")
    print(f"{'='*70}")

    for identity in [args.min_seq_id_1, args.min_seq_id_2]:
        print(f"\n{int(identity*100)}% identity:")
        stats = results[identity]

        s = stats["overall"]
        print(f"  Overall: {s['n_clusters']:,} clusters (avg size: {s['avg_cluster_size']:.1f})")

        for source in ["bindcraft", "metagenomic", "uniref"]:
            if source in stats:
                s = stats[source]
                print(f"    {source.capitalize():12} → {s['n_clusters']:5,} clusters (avg: {s['avg_cluster_size']:5.1f}, singletons: {100*s['n_singletons']/s['n_seqs']:5.1f}%)")

    print(f"\n{'='*70}")
    print(f"Cluster ratio ({int(args.min_seq_id_2*100)}% / {int(args.min_seq_id_1*100)}%):")
    r_overall = results[args.min_seq_id_2]["overall"]["n_clusters"] / results[args.min_seq_id_1]["overall"]["n_clusters"]
    print(f"  Overall: {r_overall:.2f}x")
    for source in ["bindcraft", "metagenomic", "uniref"]:
        if source in results[args.min_seq_id_1] and source in results[args.min_seq_id_2]:
            r = results[args.min_seq_id_2][source]["n_clusters"] / results[args.min_seq_id_1][source]["n_clusters"]
            print(f"  {source.capitalize():12}: {r:.2f}x")

    print(f"\n(Higher identity threshold → more clusters = stricter grouping)")

    # Sentinel clustering summary
    print(f"\n{'='*70}")
    print(f"SENTINEL CLUSTERING STATUS")
    print(f"{'='*70}")

    for identity in [args.min_seq_id_1, args.min_seq_id_2]:
        print(f"\n{int(identity*100)}% identity:")
        sent_stats = sentinel_results[identity]
        singletons = sum(1 for s in sent_stats.values() if s.get("status") == "singleton")
        grouped = sum(1 for s in sent_stats.values() if s.get("status") == "grouped")
        not_found = sum(1 for s in sent_stats.values() if s.get("status") == "not_found")

        print(f"  Singletons: {singletons}/{len(sentinel_ids)}")
        print(f"  Grouped: {grouped}/{len(sentinel_ids)}")
        if not_found > 0:
            print(f"  Not found: {not_found}/{len(sentinel_ids)}")

        # Detail for grouped sentinels
        grouped_sentinels = {k: v for k, v in sent_stats.items() if v.get("status") == "grouped"}
        if grouped_sentinels:
            print(f"  Grouped sentinels:")
            for sentinel_id, info in sorted(grouped_sentinels.items()):
                print(f"    {sentinel_id}: cluster size {info['cluster_size']} "
                      f"(rep: {info['cluster_rep']}, members: {', '.join(info['cluster_members'])})")


if __name__ == "__main__":
    main()
