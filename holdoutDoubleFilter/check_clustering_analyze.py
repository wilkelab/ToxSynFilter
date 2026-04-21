"""
Analyze a MMseqs2 cluster TSV and report size distribution.
Usage:
    python check_clustering_analyze.py <clusterRes_cluster.tsv>
"""

import sys
import polars as pl

tsv = sys.argv[1] if len(sys.argv) > 1 else None
if tsv is None:
    sys.exit("Usage: python check_clustering_analyze.py <clusterRes_cluster.tsv>")

clusters = pl.read_csv(tsv, separator="\t", has_header=False,
                       new_columns=["rep", "member"])

sizes      = clusters.group_by("rep").agg(pl.len().alias("size"))["size"]
n_seq      = clusters.height
n_clusters = sizes.len()
n_single   = (sizes == 1).sum()

print(f"\n{'='*45}")
print(f"  Total members:    {n_seq:,}")
print(f"  Clusters:         {n_clusters:,}")
print(f"  Avg cluster size: {n_seq/n_clusters:.2f}")
print(f"  Max cluster size: {sizes.max()}")
print(f"  Singletons:       {n_single:,}  ({100*n_single/n_clusters:.1f}% of clusters)")
print(f"  Non-singletons:   {n_clusters - n_single:,}")
print(f"\n  Size distribution (top 20 by size):")
print(
    clusters.group_by("rep")
    .agg(pl.len().alias("size"))
    .sort("size", descending=True)
    .head(20)
)
print(f"{'='*45}")
