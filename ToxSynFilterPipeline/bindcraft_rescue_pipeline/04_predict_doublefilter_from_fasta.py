#!/usr/bin/env python3
"""Apply the five-seed BindCraft ToxFilter and the NatFilter to rescue variants.

Loads an existing --embeddings-csv or embeds --fasta with conditional start-Met
prepending (GPU when one is visible). Toxicity uses each bundle's threshold for the
--bc-precision-target; naturalness means metagenomic or UniRef, with the relaxed ratio
override applied unless --nat-threshold is 0. Default pass rules require 5/5 votes,
including simultaneous nontoxic-and-natural votes per seed.
Writes doublefilter_predictions.csv with metadata from --meta-csv.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import rescue_lib as RL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_prep"))
import embed_runner as ER  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from data_paths import RESCUE_OUT  # noqa: E402

DEFAULT_FASTA = RESCUE_OUT / "mpnn_variants/mpnn_variants.fasta"
DEFAULT_OUT = RESCUE_OUT / "doublefilter_predictions.csv"
FEATURE_COLS = [f"column_{i}" for i in range(RL.N_EMBED_DIMS)]


def parse_args():
    p = argparse.ArgumentParser(description="FASTA -> ESMC -> 5-seed double-filter (reusable).")
    p.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    p.add_argument("--meta-csv", type=Path, default=None,
                   help="Provenance CSV with an id col to merge back. Defaults to "
                        "<fasta stem>_metadata.csv beside --fasta, which is what stages 03 "
                        "and 03b write.")
    p.add_argument("--embeddings-csv", type=Path, default=None,
                   help="Precomputed embeddings (id col + column_0..959). If present, skip GPU encode; "
                        "if absent path given, cache freshly-computed embeddings there.")
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    p.add_argument("--id-col", default="seq_id")
    p.add_argument("--models-root", type=Path, default=RL.MODELS_ROOT_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=RL.ALL_SEEDS)
    p.add_argument("--bc-precision-target", type=float, default=RL.BC_PRECISION_TARGET_DEFAULT)
    p.add_argument("--min-nontoxic-seeds", type=int, default=5, help="Seeds nontoxic for toxfilter_pass (unanimous 5/5).")
    p.add_argument("--min-natural-seeds", type=int, default=5, help="Seeds natural(meta|uniref) for naturalness_pass (unanimous 5/5).")
    p.add_argument("--min-double-seeds", type=int, default=5, help="Seeds passing BOTH for doublefilter_pass (unanimous 5/5).")
    p.add_argument("--nat-threshold", type=float, default=RL.NAT_RATIO_DEFAULT,
                   help="relaxed NatFilter for NatFilter, over BOTH natural classes "
                        "(canonical) -- equivalently P(bindcraft) <= 1 - t. 0.2 is the default "
                        "as of 2026-10-15; pass 0 for the plain per-seed rule that reproduces "
                        "the pre-canonical runs. A non-zero value gives --out-csv a "
                        "`_natrelaxed` stem suffix so it cannot overwrite a base run.")
    p.add_argument("--encode-only", action="store_true",
                   help="ESMC-encode the FASTA, cache --embeddings-csv, then STOP (run in the ESMC GPU env). "
                        "Re-run later with the cached --embeddings-csv (CPU env) to double-filter.")
    p.add_argument("--device", default=None,
                   help="Device for the ESMC encode step, e.g. cuda:1. Default: cuda:0 when a "
                        "GPU is visible, else cpu. Ignored when --embeddings-csv already exists.")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def resolve_device(requested):
    """Pick the encode device, preferring a GPU.

    The ESM-C encode is the only slow step here and a GPU shortens it several-fold, so a
    visible GPU is used unless --device names something else. The two devices agree on every
    pass call in the rescue set, so this is a speed choice, not an accuracy one.
    """
    if requested:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


def get_embeddings(args):
    """Return (ids, X[n, 960]) from a cache or FASTA with conditional start-Met prepending."""
    if args.embeddings_csv and args.embeddings_csv.exists():
        print(f"Loading precomputed embeddings: {args.embeddings_csv}")
        ids, X, _ = ER.load_embeddings_csv(args.embeddings_csv, id_col=args.id_col)
        return ids, X

    if not args.fasta.exists():
        sys.exit(
            f"ERROR: FASTA not found: {args.fasta} (and no --embeddings-csv).\n"
            "  Tier 1: run 03b_extract_variant_slice.py --temperature 0.7, then pass the\n"
            "  --fasta and --meta-csv it prints. Tier 2: run stage 03.")

    # embed_sequences.py always writes a CSV, so cache to --embeddings-csv when given and
    # to a sibling of the FASTA otherwise. Its FASTA path emits ID/Name/Protein, so the
    # ID column is renamed to --id-col for the rest of the pipeline.
    out_csv = args.embeddings_csv or args.fasta.with_name(args.fasta.stem + "_embeddings.csv")
    print(f"Encoding {args.fasta.name} with ESMC (device={args.device}) -> {out_csv}")
    ER.embed_to_csv(args.fasta, out_csv, prepend_m="m_conditional",
                    device=args.device, input_type="fasta")
    ids, X, _ = ER.load_embeddings_csv(out_csv)
    # embed_to_csv's FASTA path writes an "ID" header, so every cache is renamed to --id-col.
    # A cache that kept "ID" would be rejected when fed back as --embeddings-csv.
    df = pd.read_csv(out_csv, low_memory=False)
    if "ID" in df.columns and args.id_col != "ID":
        df = df.rename(columns={"ID": args.id_col})
        df.to_csv(out_csv, index=False)
    print(f"  cached embeddings -> {out_csv}")
    return ids, X


def main():
    args = parse_args()
    args.device = resolve_device(args.device)
    # Stage 05 groups by parent_identifier and dedups on sequence, and both columns reach it only
    # through this merge, so default to the metadata stages 03 and 03b write beside the FASTA.
    if args.meta_csv is None:
        args.meta_csv = args.fasta.with_name(f"{args.fasta.stem}_metadata.csv")
    if args.meta_csv.exists():
        print(f"provenance: {args.meta_csv}")
    else:
        print(f"provenance: NOT FOUND at {args.meta_csv}; stage 05 needs parent_identifier "
              "and sequence and will fail without it. Pass --meta-csv.")
        args.meta_csv = None
    # No column records which naturalness rule produced a row, so the filename must.
    if args.nat_threshold:
        args.out_csv = args.out_csv.with_name(
            args.out_csv.stem + RL.nat_out_suffix(args.nat_threshold) + args.out_csv.suffix)
        print(f"NatFilter: relaxed at {args.nat_threshold} "
              f"-> {args.out_csv}")
    # Checked before the encode, so an unwritable --out-csv fails now rather than after
    # the embedding pass.
    os.makedirs(args.out_csv.parent, exist_ok=True)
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
        # Base call from predict() (OvO voting), NOT proba.argmax -- see RL.apply_nat_ratio.
        nat_idx = RL.predict_class(nat_bundle, X)
        if args.nat_threshold:
            nat_idx = RL.apply_nat_ratio(RL.predict_proba_class(nat_bundle, X), nat_idx,
                                         args.nat_threshold)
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
    if args.meta_csv:
        meta = pd.read_csv(args.meta_csv, low_memory=False)
        mid = args.id_col if args.id_col in meta.columns else ("seq_id" if "seq_id" in meta.columns else None)
        if mid is None:
            print(f"  WARNING: --meta-csv has no '{args.id_col}'/'seq_id' column; not merging provenance.")
        else:
            out = out.merge(meta, left_on=args.id_col, right_on=mid, how="left", suffixes=("", "_meta"))

    assert out[args.id_col].is_unique, "duplicate seq_id in predictions!"
    out.to_csv(args.out_csv, index=False)
    print(f"\ndoublefilter_pass: {int(out['doublefilter_pass'].sum()):,} / {n:,}")
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
