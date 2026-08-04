"""
compute_esm2_ll.py

Compute ESM2 pseudo-log-likelihood (PLL) for binder sequences.

Output column:
  esm2_full_LL_alone : mean per-residue masked marginal log-likelihood

How it works:
  For each residue position i, mask it, run a forward pass through ESM2,
  record log P(true token | all other tokens). Average across all positions.
  Higher (less negative) = sequence is more "natural" to the language model.
  This is O(L) forward passes per sequence — use a GPU for reasonable speed.

Install requirements:
    pip install torch transformers

Usage:
    python compute_esm2_ll.py --input sequences.csv --output esm2_metrics.csv

    # Custom sequence column name:
    python compute_esm2_ll.py --input sequences.csv --output out.csv --seq-col aa_seq

    # Choose ESM2 model size (default: 650M):
    python compute_esm2_ll.py --input sequences.csv --output out.csv --model esm2_t36_3B_UR50D

Available ESM2 models (larger = slower but better):
    esm2_t6_8M_UR50D       (8M params,  fastest)
    esm2_t12_35M_UR50D     (35M params)
    esm2_t30_150M_UR50D    (150M params)
    esm2_t33_650M_UR50D    (650M params, default)
    esm2_t36_3B_UR50D      (3B params)
    esm2_t48_15B_UR50D     (15B params, needs large GPU)
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, EsmForMaskedLM

# ── Configure these paths before running ──────────────────────────────────────
INPUT_CSV  = "/stor/home/dhc837/ToxFilter_data/Property_analysis/processed/pChem_stats_round1.csv"
OUTPUT_CSV = "/stor/home/dhc837/ToxFilter_data/Property_analysis/processed/pChem_stats_round1_esmPLL.csv"
SEQ_COL    = "Protein_Sequence"           # column name containing AA sequences
MODEL      = "esm2_t33_650M_UR50D"  # see model options in module docstring
DEVICE     = None                 # None = auto-detect (cuda if available, else cpu)
# ──────────────────────────────────────────────────────────────────────────────


def compute_pll(sequence: str, model, tokenizer, device: str, chunk_size: int = 64) -> float:
    """
    Batched pseudo-log-likelihood via masked marginals.
    All L masked copies are processed in one (or a few) forward passes instead of L separate ones.
    chunk_size controls max batch size — reduce if you get OOM errors.
    Returns mean log probability per residue.
    """
    tokens = tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
    input_ids = tokens["input_ids"].to(device)  # (1, L+2) — CLS + seq + EOS
    L = input_ids.shape[1]
    n_residues = L - 2  # exclude CLS and EOS

    # Build all masked versions: shape (n_residues, L+2)
    batch = input_ids.repeat(n_residues, 1)
    for i in range(1, L - 1):
        batch[i - 1, i] = tokenizer.mask_token_id

    all_scores = []
    with torch.no_grad():
        for start in range(0, n_residues, chunk_size):
            end = min(start + chunk_size, n_residues)
            chunk = batch[start:end]                          # (chunk, L+2)
            logits = model(chunk).logits                      # (chunk, L+2, vocab)
            log_probs = torch.log_softmax(logits, dim=-1)
            rows = torch.arange(end - start)
            positions = torch.arange(start + 1, end + 1)
            true_tokens = input_ids[0, start + 1: end + 1]
            all_scores.append(log_probs[rows, positions, true_tokens])

    return torch.cat(all_scores).mean().item()


def run(input_csv=INPUT_CSV, output_csv=OUTPUT_CSV, seq_col=SEQ_COL,
        model_name=MODEL, device=DEVICE):

    if os.path.exists(output_csv):
        answer = input(f"Output file already exists: {output_csv}\nOverwrite? [y/N]: ").strip().lower()
        if answer != "y":
            print("Aborting — output file not overwritten.")
            return None
        print("Overwriting existing output file.")
    else:
        print(f"Output file does not exist yet: {output_csv}")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_model_name = f"facebook/{model_name}"
    print(f"Loading {full_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(full_model_name)
    model = EsmForMaskedLM.from_pretrained(full_model_name).to(device)
    model.eval()

    print(f"Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    if seq_col not in df.columns:
        raise ValueError(f"Column '{seq_col}' not found. Columns: {list(df.columns)}")
    print(f"Loaded {len(df)} sequences.")

    seqs = df[seq_col].astype(str).str.strip().str.upper().tolist()
    scores = []
    t0 = time.time()
    for seq in tqdm(seqs, desc="Computing PLL", unit="seq"):
        scores.append(compute_pll(seq, model, tokenizer, device, 16))

    df["esm2_full_LL_alone"] = scores
    df.to_csv(output_csv, index=False)
    total = time.time() - t0
    print(f"\nDone in {total/60:.1f} min. Wrote {len(df)} rows to {output_csv}")
    return df


if __name__ == "__main__":
    run()
