#!/usr/bin/env python3
"""
04_predict_doublefilter_from_fasta.py

Stage 5 of the rescue pipeline — and a STANDALONE, reusable FASTA -> ESMC -> double-filter
entry point for any future design pipeline (not rescue-specific).

Two phases:
  1. ENCODE (GPU): ESMC mean-pool embeddings (esmc_300m, tokens[1:-1]) -> column_0..959,
     exactly as the models were trained (see rescue_lib.esmc_embed / embedFASTA.py).
  2. DOUBLE-FILTER (CPU, sklearn, n_jobs=1): the same 5-seed BC ToxFilter @ P0.70 +
     NatFilter logic as 05_predict_general_DF_inference_multiseed.py, via rescue_lib.

To keep the CPU path runnable without a GPU, pass --embeddings-csv (a CSV with an id
column + column_0..column_959); encoding is then skipped. Otherwise the FASTA is encoded
(GPU) and the embeddings are cached to --embeddings-csv if given.

Added/averaged columns:
  bc_tox_prob_seed_<seed> (x5), bc_tox_prob_mean, bc_tox_prob_std,
  nat_class_<seed>, n_nontoxic_seeds, n_natural_seeds, n_double_seeds,
  toxfilter_pass, naturalness_pass, doublefilter_pass

Output: doublefilter_predictions.csv (retains all provenance columns from --meta-csv).

Usage:
  # full (GPU encode + CPU filter):
  python 04_predict_doublefilter_from_fasta.py --fasta variants.fasta --meta-csv mpnn_variants_metadata.csv
  # reuse precomputed embeddings (CPU only):
  python 04_predict_doublefilter_from_fasta.py --embeddings-csv emb.csv --meta-csv meta.csv
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import rescue_lib as RL

DEFAULT_FASTA = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/mpnn_variants/mpnn_variants.fasta")
DEFAULT_META = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/mpnn_variants/mpnn_variants_metadata.csv")
DEFAULT_OUT = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/doublefilter_predictions.csv")
FEATURE_COLS = [f"column_{i}" for i in range(RL.N_EMBED_DIMS)]


def parse_args():
    p = argparse.ArgumentParser(description="FASTA -> ESMC -> 5-seed double-filter (Stage 5; reusable).")
    p.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    p.add_argument("--meta-csv", type=Path, default=None, help="Provenance CSV with an id col to merge back.")
    p.add_argument("--embeddings-csv", type=Path, default=None,
                   help="Precomputed embeddings (id col + column_0..959). If present, skip GPU encode; "
                        "if absent path given, cache freshly-computed embeddings there.")
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    p.add_argument("--id-col", default="seq_id")
    p.add_argument("--models-root", type=Path, default=RL.MODELS_ROOT_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=RL.ALL_SEEDS)
    p.add_argument("--bc-precision-target", type=float, default=RL.BC_PRECISION_TARGET_DEFAULT)
    p.add_argument("--min-nontoxic-seeds", type=int, default=4, help="Seeds nontoxic for toxfilter_pass (CLAUDE: >=4/5).")
    p.add_argument("--min-natural-seeds", type=int, default=3, help="Seeds natural(meta|uniref) for naturalness_pass.")
    p.add_argument("--min-double-seeds", type=int, default=3, help="Seeds passing BOTH for doublefilter_pass.")
    p.add_argument("--encode-only", action="store_true",
                   help="ESMC-encode the FASTA, cache --embeddings-csv, then STOP (run in the ESMC GPU env). "
                        "Re-run later with the cached --embeddings-csv (CPU env) to double-filter.")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def read_fasta(path):
    ids, seqs, cur, buf = [], [], None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur is not None:
                    ids.append(cur); seqs.append("".join(buf))
                cur, buf = line[1:].split()[0], []
            elif line:
                buf.append(line)
    if cur is not None:
        ids.append(cur); seqs.append("".join(buf))
    return ids, seqs


def get_embeddings(args):
    """Return (ids, X[n,960]). Load from --embeddings-csv if it exists, else ESMC-encode the FASTA."""
    if args.embeddings_csv and args.embeddings_csv.exists():
        print(f"Loading precomputed embeddings: {args.embeddings_csv}")
        df = pd.read_csv(args.embeddings_csv, low_memory=False)
        miss = [c for c in FEATURE_COLS if c not in df.columns]
        if miss:
            sys.exit(f"ERROR: embeddings CSV missing {miss[0]} ...")
        if args.id_col not in df.columns:
            sys.exit(f"ERROR: embeddings CSV missing id col '{args.id_col}'.")
        return df[args.id_col].astype(str).tolist(), df[FEATURE_COLS].to_numpy(dtype=float)

    if not args.fasta.exists():
        sys.exit(f"ERROR: FASTA not found: {args.fasta} (and no --embeddings-csv).")
    ids, seqs = read_fasta(args.fasta)
    print(f"Encoding {len(ids):,} sequences with ESMC (GPU)...")
    ids, X = RL.esmc_embed(list(zip(ids, seqs)))          # GPU; lazy torch import inside
    if args.embeddings_csv:                                # cache for reuse / restartability
        emb = pd.DataFrame(X, columns=FEATURE_COLS)
        emb.insert(0, args.id_col, ids)
        os.makedirs(args.embeddings_csv.parent, exist_ok=True)
        emb.to_csv(args.embeddings_csv, index=False)
        print(f"  cached embeddings -> {args.embeddings_csv}")
    return ids, X


def main():
    args = parse_args()
    if args.out_csv.exists() and not args.force:
        sys.exit(f"ERROR: {args.out_csv} exists. Use --force to overwrite.")

    ids, X = get_embeddings(args)
    if not np.isfinite(X).all():
        sys.exit("ERROR: non-finite embedding values.")
    if args.encode_only:
        print(f"[encode-only] {len(ids):,} embeddings cached to {args.embeddings_csv}. "
              f"Re-run with this --embeddings-csv (CPU env) to double-filter.")
        return
    n = len(ids)
    out = pd.DataFrame({args.id_col: ids})

    nontox_counts = np.zeros(n, dtype=int)
    natural_counts = np.zeros(n, dtype=int)
    double_counts = np.zeros(n, dtype=int)
    prob_cols = []

    print(f"\nDouble-filter: {len(args.seeds)} seeds @ P{int(args.bc_precision_target*100)} (CPU)")
    for seed in args.seeds:
        bc_path, nat_path = RL.resolve_seed_paths(seed, args.models_root)
        bc_bundle = RL.load_bundle(bc_path)
        nat_bundle = RL.load_bundle(nat_path)
        if list(nat_bundle["clf"].classes_) != [0, 1, 2]:
            sys.exit(f"ERROR: NatFilter seed {seed} classes_ != [0,1,2].")
        thr = RL.threshold_from_bundle(bc_bundle, args.bc_precision_target)
        bc_prob = RL.predict_scores(bc_bundle, X)
        pred_tox = bc_prob >= thr
        nat_idx = RL.predict_class(nat_bundle, X)
        nontoxic = ~pred_tox
        natural = (nat_idx == RL.META_IDX) | (nat_idx == RL.UNIREF_IDX)

        out[f"bc_tox_prob_seed_{seed}"] = bc_prob
        out[f"nat_class_{seed}"] = [RL.NAT_CLASSES[i] if 0 <= i < 3 else str(i) for i in nat_idx]
        prob_cols.append(f"bc_tox_prob_seed_{seed}")
        nontox_counts += nontoxic.astype(int)
        natural_counts += natural.astype(int)
        double_counts += (nontoxic & natural).astype(int)
        print(f"  seed {seed}: thr={thr:.4f}  nontoxic={int(nontoxic.sum())}  natural={int(natural.sum())}")

    out["bc_tox_prob_mean"] = out[prob_cols].mean(axis=1)
    out["bc_tox_prob_std"] = out[prob_cols].std(axis=1)
    out["n_nontoxic_seeds"] = nontox_counts
    out["n_natural_seeds"] = natural_counts
    out["n_double_seeds"] = double_counts
    out["toxfilter_pass"] = nontox_counts >= args.min_nontoxic_seeds
    out["naturalness_pass"] = natural_counts >= args.min_natural_seeds
    out["doublefilter_pass"] = double_counts >= args.min_double_seeds

    # merge provenance
    if args.meta_csv and args.meta_csv.exists():
        meta = pd.read_csv(args.meta_csv, low_memory=False)
        mid = args.id_col if args.id_col in meta.columns else ("seq_id" if "seq_id" in meta.columns else None)
        if mid is None:
            print(f"  WARNING: --meta-csv has no '{args.id_col}'/'seq_id' column; not merging provenance.")
        else:
            out = out.merge(meta, left_on=args.id_col, right_on=mid, how="left", suffixes=("", "_meta"))

    assert out[args.id_col].is_unique, "duplicate seq_id in predictions!"
    os.makedirs(args.out_csv.parent, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"\ndoublefilter_pass: {int(out['doublefilter_pass'].sum()):,} / {n:,}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
