"""Write sequences from the input CSV to a FASTA file for MMseqs2."""

INPUT_CSV = "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv"
OUT_FASTA = "/stor/home/dhc837/ToxFilter_data/check_clustering/seqs.fa"
ID_COL    = "ID"

import os, sys
import polars as pl

SEQ_COL_CANDIDATES = ["Protein_Sequence", "Protein", "Sequence", "sequence", "seq"]

df = pl.read_csv(INPUT_CSV, ignore_errors=True)

before = len(df)
df = df.filter(~pl.col(ID_COL).str.contains(r"^F\d"))
if before - len(df):
    print(f"Dropped {before - len(df)} F+digit IDs")

seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
if seq_col is None:
    sys.exit(f"No sequence column found among {SEQ_COL_CANDIDATES}")

os.makedirs(os.path.dirname(OUT_FASTA), exist_ok=True)
with open(OUT_FASTA, "w") as f:
    for sid, seq in df.select([ID_COL, seq_col]).iter_rows():
        f.write(f">{sid}\n{seq}\n")

print(f"Wrote {len(df):,} sequences to {OUT_FASTA}")
print(f"\nNow run:")
print(f"  mmseqs easy-cluster {OUT_FASTA} /stor/home/dhc837/ToxFilter_data/check_clustering/clusterRes /stor/home/dhc837/ToxFilter_data/check_clustering/tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0")
print(f"\nThen analyze with:")
print(f"  python check_clustering_analyze.py /stor/home/dhc837/ToxFilter_data/check_clustering/clusterRes_cluster.tsv")
