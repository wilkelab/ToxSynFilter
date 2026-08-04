"""
compute_esmc_ll.py

Compute ESMC pseudo-log-likelihood (PLL) for binder sequences.

Output column:
  esmc_full_LL_alone : mean per-residue masked marginal log-likelihood

How it works:
  For each residue position i, mask it, run a forward pass through ESMC,
  record log P(true token | all other tokens). Average across all positions.
  Higher (less negative) = sequence is more "natural" to the language model.
  This is O(L) forward passes per sequence — use a GPU for reasonable speed.

Install requirements:
    pip install torch esm

Usage:
    python compute_esmc_ll.py --input sequences.csv --output esmc_metrics.csv

    # Custom sequence column name:
    python compute_esmc_ll.py --input sequences.csv --output out.csv --seq-col aa_seq

    # Choose ESMC model size:
    python compute_esmc_ll.py --input sequences.csv --output out.csv --model esmc_600m

Available ESMC models:
    esmc_300m   (300M params, faster)
    esmc_600m   (600M params, default)
"""

import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

# ── Configure these paths before running ──────────────────────────────────────
INPUT_CSV  = "/stor/home/dhc837/ToxFilter_data/Property_analysis/processed/uniref50_sample_lite5000.csv"
OUTPUT_CSV = "/stor/home/dhc837/ToxFilter_data/Property_analysis/processed/uniref50_5000_esmc_pll.csv"
SEQ_COL    = "Protein_Sequence"           # column name containing AA sequences
MODEL      = "esmc_300m"  # see model options in module docstring
DEVICE     = None                 # None = auto-detect (cuda if available, else cpu)
# ──────────────────────────────────────────────────────────────────────────────


def compute_pll(sequence: str, model, tokenizer, device: str, chunk_size: int = None) -> float:
    """
    Batched pseudo-log-likelihood via masked marginals.
    All L masked copies are processed in one (or a few) forward passes instead of L separate ones.
    chunk_size defaults to L (full sequence at once — fastest).
    On OOM it automatically halves chunk_size and retries until chunk_size=1.
    Returns mean log probability per residue.
    """
    tokens = tokenizer([sequence], padding=False, truncation=False, return_tensors='pt')
    input_ids = tokens['input_ids'].to(device)  # (1, L+2) — CLS + seq + EOS
    L = input_ids.shape[1]
    n_residues = L - 2  # exclude CLS and EOS

    if chunk_size is None:
        chunk_size = n_residues  # process all masked copies in one pass

    mask_token_id = tokenizer.mask_token_id

    # Build all masked versions: shape (n_residues, L+2)
    batch = input_ids.repeat(n_residues, 1)
    for i in range(1, L - 1):
        batch[i - 1, i] = mask_token_id

    while chunk_size >= 1:
        try:
            all_scores = []
            with torch.no_grad():
                for start in range(0, n_residues, chunk_size):
                    end = min(start + chunk_size, n_residues)
                    chunk = batch[start:end]                          # (chunk, L+2)
                    output = model(sequence_tokens=chunk)
                    logits = output.sequence_logits                   # (chunk, L+2, vocab)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    rows = torch.arange(end - start)
                    positions = torch.arange(start + 1, end + 1)
                    true_tokens = input_ids[0, start + 1: end + 1]
                    all_scores.append(log_probs[rows, positions, true_tokens])
            return torch.cat(all_scores).mean().item()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            chunk_size = chunk_size // 2
            if chunk_size >= 1:
                print(f"\n  OOM — retrying with chunk_size={chunk_size}", flush=True)

    raise RuntimeError(f"OOM even at chunk_size=1 for sequence of length {n_residues}")


def compute_pll_multi(sequences, model, tokenizer, device, chunk_size=None):
    """
    Compute PLL for a list of same-length sequences in one mega-batch.
    Creates n_seqs * n_residues masked copies and runs them together.
    chunk_size defaults to the full mega-batch; halves on OOM.
    Returns a list of per-sequence mean log-probabilities.
    """
    n_seqs = len(sequences)

    # Tokenize individually and stack — all same length so no padding needed
    input_ids = torch.cat([
        tokenizer([seq], padding=False, truncation=False, return_tensors='pt')['input_ids']
        for seq in sequences
    ], dim=0).to(device)                            # (n_seqs, L+2)

    L = input_ids.shape[1]
    n_residues = L - 2
    total = n_seqs * n_residues

    if chunk_size is None:
        chunk_size = total

    mask_token_id = tokenizer.mask_token_id

    # Build mega-batch: for sequence i, copy j → mask position j+1
    # Layout: [seq0_mask0, seq0_mask1, ..., seq1_mask0, seq1_mask1, ...]
    big_batch = input_ids.repeat_interleave(n_residues, dim=0)  # (total, L+2)
    col_indices = torch.arange(1, n_residues + 1, device=device).repeat(n_seqs)
    big_batch[torch.arange(total, device=device), col_indices] = mask_token_id

    while chunk_size >= 1:
        try:
            all_scores = []
            with torch.no_grad():
                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)
                    chunk = big_batch[start:end]
                    output = model(sequence_tokens=chunk)
                    logits = output.sequence_logits
                    log_probs = torch.log_softmax(logits, dim=-1)

                    global_rows = torch.arange(start, end, device=device)
                    seq_idx = global_rows // n_residues
                    res_idx = global_rows % n_residues
                    positions = res_idx + 1
                    true_tokens = input_ids[seq_idx, positions]

                    rows = torch.arange(end - start, device=device)
                    all_scores.append(log_probs[rows, positions, true_tokens])

            flat = torch.cat(all_scores)                        # (total,)
            return flat.view(n_seqs, n_residues).mean(dim=1).tolist()

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            chunk_size = chunk_size // 2
            if chunk_size >= 1:
                print(f"\n  OOM — retrying with chunk_size={chunk_size}", flush=True)

    raise RuntimeError(f"OOM even at chunk_size=1 for {n_seqs} sequences of length {n_residues}")


def run(input_csv=INPUT_CSV, output_csv=OUTPUT_CSV, seq_col=SEQ_COL,
        model_name=MODEL, device=DEVICE, seq_batch_size=8):
    """
    seq_batch_size: how many same-length sequences to process simultaneously.
    Sequences are grouped by length so no padding is needed.
    Increase for better GPU utilization; OOM fallback handles overshooting.
    """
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

    print(f"Loading ESMC model ({model_name})...")
    tokenizer = get_esmc_model_tokenizers()
    model = ESMC.from_pretrained(model_name).to(torch.float32).to(device)
    model.eval()

    print(f"Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    if seq_col not in df.columns:
        raise ValueError(f"Column '{seq_col}' not found. Columns: {list(df.columns)}")
    print(f"Loaded {len(df)} sequences.")

    seqs = df[seq_col].astype(str).str.strip().str.upper().tolist()

    # Group by length to avoid padding
    by_length = defaultdict(list)   # length -> [(original_index, seq), ...]
    for i, seq in enumerate(seqs):
        by_length[len(seq)].append((i, seq))

    scores = [None] * len(seqs)
    t0 = time.time()

    with tqdm(total=len(seqs), desc="Computing PLL", unit="seq") as pbar:
        for length, group in sorted(by_length.items()):
            for batch_start in range(0, len(group), seq_batch_size):
                batch = group[batch_start:batch_start + seq_batch_size]
                indices, batch_seqs = zip(*batch)
                batch_scores = compute_pll_multi(batch_seqs, model, tokenizer, device)
                for idx, score in zip(indices, batch_scores):
                    scores[idx] = score
                pbar.update(len(batch))

    df["esmc_full_LL_alone"] = scores
    df.to_csv(output_csv, index=False)
    total = time.time() - t0
    print(f"\nDone in {total/60:.1f} min. Wrote {len(df)} rows to {output_csv}")
    return df


if __name__ == "__main__":
    run()
