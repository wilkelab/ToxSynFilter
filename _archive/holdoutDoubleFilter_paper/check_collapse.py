"""
holdoutDoubleFilter/check_collapse.py

Reports per-source-class clustering collapse from an existing splits directory.
Reads cluster_rep column from the combined train+test CSVs.

Usage:
    python check_collapse.py
    python check_collapse.py --splits-dir /path/to/splits
"""

SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501_80pct"

import argparse
import polars as pl
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--splits-dir', default=SPLITS_DIR)
args, _ = parser.parse_known_args()

splits = Path(args.splits_dir)

# Load all sequences with cluster_rep and source_class
files = [
    "Train_metagenomic.csv", "Test_metagenomic.csv",
    "Train_bindcraft.csv",   "Test_bindcraft.csv",
    "Train_uniref.csv",      "Test_uniref.csv",
]
df = pl.concat([
    pl.read_csv(splits / f).select(['ID', 'source_class', 'cluster_rep'])
    for f in files
])

print(f"{'='*55}")
print(f"CLUSTERING COLLAPSE BY SOURCE CLASS")
print(f"Splits dir: {splits}")
print(f"{'='*55}")
print(f"{'Source':<14} {'Sequences':>10} {'Clusters':>10} {'Collapsed':>10} {'Collapse%':>10} {'Avg size':>9} {'Max size':>9}")
print(f"{'─'*73}")

for source in ['bindcraft', 'metagenomic', 'uniref']:
    sub = df.filter(pl.col('source_class') == source)
    n_seqs     = len(sub)
    n_clusters = sub['cluster_rep'].n_unique()
    n_collapsed = n_seqs - n_clusters   # sequences that were merged into another's cluster
    pct        = 100 * n_collapsed / n_seqs if n_seqs else 0
    sizes      = sub.group_by('cluster_rep').agg(pl.len().alias('size'))['size']
    avg_size   = sizes.mean()
    max_size   = sizes.max()
    print(f"{source:<14} {n_seqs:>10,} {n_clusters:>10,} {n_collapsed:>10,} {pct:>9.1f}% {avg_size:>9.2f} {max_size:>9}")

print(f"{'─'*73}")
total = len(df)
total_clusters = df['cluster_rep'].n_unique()
total_collapsed = total - total_clusters
print(f"{'TOTAL':<14} {total:>10,} {total_clusters:>10,} {total_collapsed:>10,} {100*total_collapsed/total:>9.1f}%")

# Also show cross-source cluster overlap (clusters that contain sequences from >1 source)
print(f"\n{'='*55}")
print("CROSS-SOURCE CLUSTER OVERLAP")
print(f"{'='*55}")
cluster_sources = (
    df.group_by('cluster_rep')
    .agg(pl.col('source_class').n_unique().alias('n_sources'),
         pl.col('source_class').unique().alias('sources'))
)
mixed = cluster_sources.filter(pl.col('n_sources') > 1)
print(f"Clusters spanning >1 source class: {len(mixed):,} / {cluster_sources.height:,}")
if len(mixed) > 0:
    # summarise which source combos appear
    combo_counts = {}
    for row in mixed.iter_rows(named=True):
        combo = ' + '.join(sorted(row['sources']))
        combo_counts[combo] = combo_counts.get(combo, 0) + 1
    for combo, count in sorted(combo_counts.items(), key=lambda x: -x[1]):
        print(f"  {combo}: {count:,} clusters")
