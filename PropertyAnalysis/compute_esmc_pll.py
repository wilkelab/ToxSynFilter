#!/usr/bin/env python
"""Compute ESM-C masked-marginal pseudo-log-likelihood, masking one residue at a time.

Writes pll_mean (per-residue mean, comparable across lengths) and pll_sum
(length-dependent total). Uses esmc_300m in float32, sequence cleaning, and
conditional start-Met prepending to match the NatFilter sequence convention.

    python PropertyAnalysis/compute_esmc_pll.py --input seqs.csv --id-col ID \
        --seq-col sequence --output pll.csv --device cpu
"""
# CUDA_VISIBLE_DEVICES must be set before torch is imported, as embed_sequences.py also
# does, otherwise --device cuda:1 still initialises cuda:0.
import argparse as _ap
import os
_pp = _ap.ArgumentParser(add_help=False)
_pp.add_argument("--device", default="cpu")
_pre, _ = _pp.parse_known_args()
if _pre.device.startswith("cuda:"):
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre.device.split(":", 1)[1]
    RESOLVED_DEVICE = "cuda:0"
else:
    RESOLVED_DEVICE = _pre.device

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def find_repo_root(start=None):
    here = (start or Path(__file__)).resolve()
    for p in here.parents:
        if (p / "data_paths.py").exists() and (p / "colors.py").exists():
            return p
    raise RuntimeError("repo root not found")


REPO = find_repo_root()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ToxNatFilterPipeline" / "data_prep"))

from embed_sequences import (            # noqa: E402  identical treatment, not a copy
    clean_protein_seqs, resolve_prepend_flags, apply_prepend,
)
from esm.models.esmc import ESMC          # noqa: E402
from esm.tokenization import get_esmc_model_tokenizers  # noqa: E402

MODEL_NAME = "esmc_300m"


def pll_for_batchable(model, tokenizer, seq, device, mask_id):
    """Masked-marginal PLL for one sequence. Returns (pll_mean, pll_sum, n_pos)."""
    ids = tokenizer(seq, return_tensors="pt")["input_ids"].to(device)   # [1, L+2]
    L = ids.shape[1] - 2
    if L <= 0:
        return np.nan, np.nan, 0
    batch = ids.repeat(L, 1)                                            # [L, L+2]
    pos = torch.arange(L, device=device)
    batch[pos, pos + 1] = mask_id                                       # mask one per row
    with torch.no_grad():
        logits = model(sequence_tokens=batch).sequence_logits           # [L, L+2, V]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    true_tok = ids[0, 1:L + 1]
    lp = logprobs[pos, pos + 1, true_tok]                               # [L]
    return lp.mean().item(), lp.sum().item(), L


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--id-col", default="design_id")
    ap.add_argument("--seq-col", default="sequence")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prepend-m", default="m_conditional",
                    choices=["m_conditional", "always", "never", "auto"])
    ap.add_argument("--limit", type=int, default=0, help="dry-run on the first N sequences")
    ap.add_argument("--checkpoint-every", type=int, default=500)
    args = ap.parse_args()

    df = pd.read_csv(args.input, usecols=[args.id_col, args.seq_col])
    if args.limit:
        df = df.head(args.limit)
    ids = df[args.id_col].astype(str).tolist()
    raw = df[args.seq_col].astype(str).tolist()

    cleaned, changed = clean_protein_seqs(raw, ids)
    if changed:
        print(f"  cleaned {len(changed)} sequence(s); first: {changed[:3]}")
    flags = resolve_prepend_flags(cleaned, args.prepend_m)
    seqs = apply_prepend(cleaned, flags)
    print(f"  M-prepend '{args.prepend_m}': {sum(flags)}/{len(flags)} sequences prepended")

    dev = RESOLVED_DEVICE
    print(f"Loading {MODEL_NAME} on {dev} ...")
    tokenizer = get_esmc_model_tokenizers()
    # Load on CPU so esm cannot pick the weight precision from the host, then round to
    # bfloat16 here: the stored scores came from bf16 weights, and float32 shifts them ~8e-4.
    model = (ESMC.from_pretrained(MODEL_NAME, device=torch.device("cpu"))
             .to(torch.bfloat16).to(torch.float32).to(dev).eval())
    mask_id = tokenizer.mask_token_id

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, tok_done, t0 = [], 0, time.time()
    for i, (sid, s) in enumerate(tqdm(list(zip(ids, seqs)), desc="PLL", unit="seq")):
        m, tot, n = pll_for_batchable(model, tokenizer, s, dev, mask_id)
        rows.append({"id": sid, "scored_sequence": s, "aa_len": n,
                     "pll_mean": m, "pll_sum": tot, "m_prepended": bool(flags[i])})
        tok_done += n * (n + 2)
        if args.checkpoint_every and (i + 1) % args.checkpoint_every == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    dt = time.time() - t0
    print(f"\nwrote {out_path}  ({len(rows):,} sequences)")
    print(f"  {dt/60:.1f} min, {tok_done/1e6:.0f}M masked tokens, {tok_done/max(dt,1e-9):,.0f} tok/s")


if __name__ == "__main__":
    main()
