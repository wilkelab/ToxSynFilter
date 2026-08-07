"""
download_filter.py

Download UniRef50 and MGnify protein sequences, filter to 70-140 AA, and write
filtered FASTA files ready for MMseqs2 clustering.

Streaming parsing: never loads the full database into memory.

Usage:
    python download_filter.py --dataset uniref50
    python download_filter.py --dataset mgnify
    python download_filter.py --dataset both

Outputs (in this directory):
    uniref50_70_140.fasta
    mgnify_70_140.fasta
"""

import argparse
import gzip
import os
import sys
import urllib.request
from pathlib import Path

# ── Configure ──────────────────────────────────────────────────────────────────
MIN_LEN = 70
MAX_LEN = 140
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_paths import DATA_ROOT  # noqa: E402

OUT_DIR = DATA_ROOT / "Property_analysis/raw"

SOURCES = {
    "uniref50": {
        "url": "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
        "out_fasta": OUT_DIR / "uniref50_70_140.fasta",
        "gz_cache":  OUT_DIR / "uniref50.fasta.gz",   # set to None to stream without saving
    },
    "mgnify": {
        # MGnify non-redundant protein catalogue (current release)
        "url": "https://ftp.ebi.ac.uk/pub/databases/metagenomics/peptide_database/current_release/mgy_proteins.fa.gz",
        "out_fasta": OUT_DIR / "mgnify_70_140.fasta",
        "gz_cache":  OUT_DIR / "mgnify.fa.gz",
    },
}
# ──────────────────────────────────────────────────────────────────────────────


def _progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        mb = downloaded / 1e6
        total_mb = total_size / 1e6
        print(f"\r  {pct:5.1f}%  {mb:.0f}/{total_mb:.0f} MB", end="", flush=True)
    else:
        print(f"\r  {downloaded/1e6:.0f} MB downloaded", end="", flush=True)


def stream_filter_fasta(gz_source, out_fasta, min_len=MIN_LEN, max_len=MAX_LEN):
    """
    Read gzipped FASTA from a local path or URL stream, write sequences whose
    length is in [min_len, max_len] to out_fasta (plain text).
    """
    kept = 0
    total = 0

    def open_source(src):
        if isinstance(src, (str, Path)) and os.path.exists(src):
            return gzip.open(src, "rt")
        # Stream directly from URL
        print(f"  Streaming from URL (no local cache)...")
        import urllib.request
        response = urllib.request.urlopen(str(src))
        return gzip.open(response, "rt")

    header = None
    seq_parts = []

    with open_source(gz_source) as fh, open(out_fasta, "w") as out:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if header is not None:
                    seq = "".join(seq_parts)
                    total += 1
                    if min_len <= len(seq) <= max_len:
                        out.write(f"{header}\n{seq}\n")
                        kept += 1
                    if total % 1_000_000 == 0:
                        print(f"  Scanned {total:,}  kept {kept:,}", flush=True)
                header = line
                seq_parts = []
            else:
                seq_parts.append(line)

        # last record
        if header is not None:
            seq = "".join(seq_parts)
            total += 1
            if min_len <= len(seq) <= max_len:
                out.write(f"{header}\n{seq}\n")
                kept += 1

    print(f"\n  Total scanned: {total:,}   kept ({min_len}-{max_len} AA): {kept:,}")
    return kept


def process_dataset(name, min_len=MIN_LEN, max_len=MAX_LEN):
    cfg = SOURCES[name]
    url = cfg["url"]
    out_fasta = cfg["out_fasta"]
    gz_cache = cfg["gz_cache"]

    if out_fasta.exists():
        print(f"[{name}] {out_fasta.name} already exists — skipping download/filter.")
        return

    print(f"\n{'='*60}")
    print(f"[{name}] Downloading from:\n  {url}")

    if gz_cache is not None and not gz_cache.exists():
        print(f"[{name}] Saving compressed file to {gz_cache.name} ...")
        urllib.request.urlretrieve(url, gz_cache, reporthook=_progress_hook)
        print()
    elif gz_cache is not None:
        print(f"[{name}] Using cached {gz_cache.name}")

    source = gz_cache if gz_cache is not None else url
    print(f"[{name}] Filtering {min_len}–{max_len} AA → {out_fasta.name}")
    stream_filter_fasta(source, out_fasta, min_len=min_len, max_len=max_len)
    print(f"[{name}] Done. Output: {out_fasta}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["uniref50", "mgnify", "both"],
                        default="both")
    parser.add_argument("--min-len", type=int, default=MIN_LEN)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    args = parser.parse_args()

    datasets = ["uniref50", "mgnify"] if args.dataset == "both" else [args.dataset]
    for name in datasets:
        process_dataset(name, min_len=args.min_len, max_len=args.max_len)

    print("\nAll done. Next step: run cluster_downsample.sh")


if __name__ == "__main__":
    main()
