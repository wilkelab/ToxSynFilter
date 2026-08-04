"""
run_esmc_pipeline.py

Run the ESMC pseudo-log-likelihood pipeline on the prepared natural sequence datasets.

Usage:
    python run_esmc_pipeline.py --dataset uniref50
    python run_esmc_pipeline.py --dataset mgnify
    python run_esmc_pipeline.py --dataset both
    python run_esmc_pipeline.py --dataset uniref50 --model esmc_300m  # faster
    python run_esmc_pipeline.py --dataset uniref50 --chunk-size 32    # reduce if OOM

Outputs:
    uniref50_esmc_pll.csv
    mgnify_esmc_pll.csv
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Import the PLL function from the parent directory
sys.path.insert(0, str(Path(__file__).parent))
from compute_esmc_ll import compute_pll

DIR = Path("/stor/home/dhc837/ToxFilter_data/Property_analysis/processed")

DATASETS = {
    "uniref50": {
        "input_csv":  DIR / "uniref50_sample.csv",
        "output_csv": DIR / "uniref50_esmc_pll.csv",
    },
    "mgnify": {
        "input_csv":  DIR / "mgnify_sample.csv",
        "output_csv": DIR / "mgnify_esmc_pll.csv",
    },
}


def run_dataset(name, model_name="esmc_600m", chunk_size=16, device=None):
    cfg = DATASETS[name]
    input_csv = cfg["input_csv"]
    output_csv = cfg["output_csv"]

    if not input_csv.exists():
        print(f"[{name}] {input_csv.name} not found — run cluster_downsample.sh first")
        return

    if output_csv.exists():
        existing = pd.read_csv(output_csv)
        print(f"[{name}] Output already exists ({len(existing)} rows). Skipping.")
        return

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"[{name}] Running ESMC PLL   device={device}  model={model_name}")

    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    print(f"[{name}] Loading model...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained(model_name).to(torch.float32).to(device)
    model.eval()

    df = pd.read_csv(input_csv)
    print(f"[{name}] Loaded {len(df)} sequences from {input_csv.name}")

    seqs = df["Protein_Sequence"].astype(str).str.strip().str.upper().tolist()
    scores = []
    t0 = time.time()

    for seq in tqdm(seqs, desc=f"[{name}] PLL", unit="seq"):
        scores.append(compute_pll(seq, model, tokenizer, device, chunk_size))

    df["esmc_full_LL_alone"] = scores
    df.to_csv(output_csv, index=False)
    elapsed = time.time() - t0
    print(f"[{name}] Done in {elapsed/60:.1f} min. Wrote {len(df)} rows → {output_csv.name}")

    # Quick summary stats
    arr = np.array(scores)
    print(f"[{name}] PLL  mean={arr.mean():.3f}  std={arr.std():.3f}  "
          f"min={arr.min():.3f}  max={arr.max():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["uniref50", "mgnify", "both"],
                        default="both")
    parser.add_argument("--model", default="esmc_600m",
                        choices=["esmc_300m", "esmc_600m"])
    parser.add_argument("--chunk-size", type=int, default=16,
                        help="Batch size for masked forward passes. Reduce if OOM.")
    parser.add_argument("--device", default=None,
                        help="cuda / cpu (default: auto-detect)")
    args = parser.parse_args()

    datasets = ["uniref50", "mgnify"] if args.dataset == "both" else [args.dataset]
    for name in datasets:
        run_dataset(name, model_name=args.model,
                    chunk_size=args.chunk_size, device=args.device)


if __name__ == "__main__":
    main()
