"""
make_lite_csv.py

Randomly downsample an existing *_sample.csv to a smaller CSV for quick
testing of the ESMC pipeline before committing to the full run.

Usage:
    python make_lite_csv.py                          # both datasets, 500 seqs each
    python make_lite_csv.py --n 1000                 # 1000 seqs each
    python make_lite_csv.py --dataset uniref50       # one dataset only
    python make_lite_csv.py --dataset uniref50 --n 200
"""

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_paths import DATA_ROOT  # noqa: E402

DIR = DATA_ROOT / "Property_analysis/processed"

DATASETS = ["uniref50", "mgnify"]


def make_lite(name, n, seed=42):
    src = DIR / f"{name}_sample.csv"
    dst = DIR / f"{name}_sample_lite{n}.csv"

    if not src.exists():
        print(f"[{name}] {src.name} not found — skipping.")
        return

    df = pd.read_csv(src)
    n_actual = min(n, len(df))
    sampled = df.sample(n=n_actual, random_state=seed).reset_index(drop=True)
    sampled.to_csv(dst, index=False)
    print(f"[{name}] {len(df):,} → {n_actual} rows  →  {dst.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["uniref50", "mgnify", "both"],
                        default="both")
    parser.add_argument("--n", type=int, default=500,
                        help="Number of sequences in the lite CSV (default: 500)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "both" else [args.dataset]
    for name in datasets:
        make_lite(name, n=args.n, seed=args.seed)


if __name__ == "__main__":
    main()
