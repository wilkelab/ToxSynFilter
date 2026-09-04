#!/usr/bin/env python3
"""
predict.py — score your own protein sequences with the ToxFilter + NatFilter double filter.

This is the public entry point. It needs nothing but a clone of this repo: the 5 trained
seed bundles live in models/mfix0611/, so no external data download is required.

    python predict.py --fasta inference/input/my_seqs.fasta
    python predict.py --csv my_designs.csv --id design_id --seq sequence
    python predict.py --fasta seqs.fasta --device cuda:1        # GPU encode
    python predict.py --embeddings-csv precomputed.csv          # skip encoding entirely

Two stages:
  1. ENCODE  — ESMC mean-pool embeddings via embed_sequences.py (--prepend-m m_conditional,
               the inference convention: prepend M only where absent). GPU optional.
  2. SCORE   — all 5 seed models vote. CPU sklearn, n_jobs=1.

WHAT THE TOXICITY CALL MEANS — read this before acting on the output.
The models were trained on an inducible pooled NGS growth-depletion assay in E. coli, so
"toxic" means "predicted to cause an induction-dependent host-fitness burden", NOT intrinsic
toxicity and NOT an expression measurement. The assay is ASYMMETRIC: depletion is strong
evidence of burden, but the absence of depletion is NOT evidence of good behaviour. A
non-toxic call means only "no detected induction-dependent fitness defect" — it says nothing
about whether the sequence expresses, folds, is soluble, binds, or functions.

READING THE OUTPUT.
Rows are sorted by n_seeds_toxic, highest first, so the designs to worry about are at the top.
  toxic                 YES only when all 5 seeds agree. See tox_confidence for the rest.
  n_seeds_toxic         0-5. This is the decision; the probabilities are a ranking aid.
  tox_prob_mean         Mean of the 5 per-seed probabilities. NOT comparable to any single
                        threshold — each seed has its own operating point (0.687-0.832 at the
                        75%-precision target), so a row can sit above the mean and still be
                        voted non-toxic by every seed. Never threshold this column.
  n_seeds_natural       0-5. The naturalness decision: a seed votes natural when its NatFilter
                        calls metagenomic OR uniref — both are natural classes.
  nat_prob_mean         Mean over the 5 seeds of P(natural) = P(metagenomic) + P(uniref)
                        = 1 - P(bindcraft). 
  nat_prob_std          Spread of P(natural) across the 5 seeds.
  passes_double_filter  YES only when all 5 seeds say non-toxic AND all 5 say natural. This is
                        strictly stronger than `toxic == NO`, which merely means "not unanimous".
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "data_prep"))

# TSF = the ToxSynFilter model helpers: bundle loading, per-seed path resolution,
# precision-target thresholding, and the NatFilter class indices. Despite the module and
# directory name, none of what we import here is rescue-related. Just reusing the existing code for convenience.
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
import embed_runner as ER          # noqa: E402
import rescue_lib as TSF           # noqa: E402

DEFAULT_OUT = _REPO / "inference" / "output" / "predictions.csv"
INFERENCE_PREPEND_M = "m_conditional"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("input (give exactly one)")
    src.add_argument("--fasta", type=Path, help="Protein FASTA")
    src.add_argument("--csv", type=Path, help="CSV with an id column and a sequence column")
    src.add_argument("--embeddings-csv", type=Path,
                     help="Precomputed embeddings (id col + column_0..column_959). "
                          "If it exists, encoding is skipped; if it does not, freshly computed "
                          "embeddings are cached there for reuse.")
    p.add_argument("--id", default="ID", dest="id_col", help="--csv only (default: ID)")
    p.add_argument("--seq", default="sequence", dest="seq_col", help="--csv only (default: sequence)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", help="cpu (default) or cuda:N for the encode step")
    p.add_argument("--models-root", type=Path, default=TSF.MODELS_ROOT_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=TSF.ALL_SEEDS)
    p.add_argument("--bc-precision-target", type=float, default=TSF.BC_PRECISION_TARGET_DEFAULT,
                   help="Operating point of the toxicity head (default 0.75 = 75%% precision)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing --out")
    return p.parse_args()


def get_embeddings(args):
    """Return (ids, X[n,960] float64, sequences or None)."""
    if args.embeddings_csv and args.embeddings_csv.exists():
        print(f"Loading precomputed embeddings: {args.embeddings_csv}")
        ids, X, meta = ER.load_embeddings_csv(args.embeddings_csv)
        seq_col = next((c for c in ("Protein", "sequence", args.seq_col) if c in meta.columns), None)
        return ids, X, (meta[seq_col].astype(str).tolist() if seq_col else None)

    if args.fasta:
        src, itype, kw = args.fasta, "fasta", {}
    else:
        src, itype = args.csv, "csv"
        kw = {"id_col": args.id_col, "seq_col": args.seq_col}
    if not src.exists():
        sys.exit(f"ERROR: input not found: {src}")

    out_csv = args.embeddings_csv or (args.out.parent / (src.stem + "_embeddings.csv"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"Encoding {src.name} with ESMC (device={args.device}, "
          f"--prepend-m {INFERENCE_PREPEND_M}) -> {out_csv}", flush=True)
    ER.embed_to_csv(src, out_csv, prepend_m=INFERENCE_PREPEND_M,
                    device=args.device, input_type=itype, **kw)
    ids, X, meta = ER.load_embeddings_csv(out_csv)
    seq_col = next((c for c in ("Protein", args.seq_col) if c in meta.columns), None)
    return ids, X, (meta[seq_col].astype(str).tolist() if seq_col else None)


def predict_natural_prob(nat_bundle, X):
    """P(natural) = P(metagenomic) + P(uniref) = 1 - P(bindcraft), per sequence.

    Same definition as predict_natural_prob() in
    bindcraft_rescue_pipeline/09_plot_rescue_temperature_panels.py, which is where
    the nat_prob_mean column name comes from. main() has already asserted
    classes_ == [0, 1, 2], so META_IDX/UNIREF_IDX index the two natural columns.
    """
    clf = nat_bundle["clf"]
    pca = nat_bundle.get("pca")
    Xt = pca.transform(X) if pca is not None else X
    proba = clf.predict_proba(Xt)
    return proba[:, [TSF.META_IDX, TSF.UNIREF_IDX]].sum(axis=1)


def confidence_label(n_toxic, n_seeds):
    if n_toxic == n_seeds:
        return "UNANIMOUS_TOXIC"
    if n_toxic == 0:
        return "UNANIMOUS_NONTOXIC"
    if n_toxic > n_seeds / 2:
        return "MAJORITY_TOXIC"
    return "MAJORITY_NONTOXIC"


def main():
    args = parse_args()
    if sum(bool(x) for x in (args.fasta, args.csv)) != 1 and not (
            args.embeddings_csv and args.embeddings_csv.exists()):
        sys.exit("ERROR: give exactly one of --fasta / --csv (or an existing --embeddings-csv).")
    if args.out.exists() and not args.force:
        sys.exit(f"ERROR: {args.out} exists. Use --force to overwrite.")

    ids, X, seqs = get_embeddings(args)
    n, n_seeds = len(ids), len(args.seeds)
    print(f"\nScoring {n:,} sequences with {n_seeds} seed models "
          f"@ precision target {args.bc_precision_target:.0%} (CPU)")

    out = pd.DataFrame({"seq_id": ids})
    if seqs is not None:
        out["sequence"] = seqs

    toxic_votes = np.zeros(n, dtype=int)
    natural_votes = np.zeros(n, dtype=int)
    tox_prob_cols, nat_prob_cols = [], []

    for seed in args.seeds:
        bc_path, nat_path = TSF.resolve_seed_paths(seed, args.models_root)
        bc_bundle, nat_bundle = TSF.load_bundle(bc_path), TSF.load_bundle(nat_path)
        if list(nat_bundle["clf"].classes_) != [0, 1, 2]:
            sys.exit(f"ERROR: NatFilter seed {seed} classes_ != [0,1,2].")
        thr = TSF.threshold_from_bundle(bc_bundle, args.bc_precision_target)
        prob = TSF.predict_scores(bc_bundle, X)
        nat_idx = TSF.predict_class(nat_bundle, X)
        nat_prob = predict_natural_prob(nat_bundle, X)

        is_toxic = prob >= thr
        is_natural = (nat_idx == TSF.META_IDX) | (nat_idx == TSF.UNIREF_IDX)
        toxic_votes += is_toxic.astype(int)
        natural_votes += is_natural.astype(int)

        out[f"tox_prob_seed_{seed}"] = prob
        out[f"nat_class_seed_{seed}"] = [TSF.NAT_CLASSES[i] if 0 <= i < 3 else str(i)
                                         for i in nat_idx]
        out[f"nat_prob_seed_{seed}"] = nat_prob
        tox_prob_cols.append(f"tox_prob_seed_{seed}")
        nat_prob_cols.append(f"nat_prob_seed_{seed}")
        print(f"  seed {seed}: threshold={thr:.4f}  toxic={int(is_toxic.sum()):,}  "
              f"natural={int(is_natural.sum()):,}")

    yn = lambda mask: np.where(mask, "YES", "NO")  # noqa: E731
    out["n_seeds_toxic"] = toxic_votes
    out["n_seeds_natural"] = natural_votes
    out["toxic"] = yn(toxic_votes == n_seeds)
    out["natural"] = yn(natural_votes == n_seeds)
    out["tox_confidence"] = [confidence_label(v, n_seeds) for v in toxic_votes]
    out["tox_prob_mean"] = out[tox_prob_cols].mean(axis=1)
    out["tox_prob_std"] = out[tox_prob_cols].std(axis=1)
    out["nat_prob_mean"] = out[nat_prob_cols].mean(axis=1)
    out["nat_prob_std"] = out[nat_prob_cols].std(axis=1)
    out["passes_double_filter"] = yn((toxic_votes == 0) & (natural_votes == n_seeds))

    lead = ["seq_id", "sequence", "toxic", "n_seeds_toxic", "tox_confidence",
            "tox_prob_mean", "tox_prob_std", "natural", "n_seeds_natural",
            "nat_prob_mean", "nat_prob_std", "passes_double_filter"]
    lead = [c for c in lead if c in out.columns]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out = out.sort_values(["n_seeds_toxic", "tox_prob_mean"], ascending=[False, False])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\n{'consensus':<22} {'n':>7}")
    print("-" * 30)
    for lab in ("UNANIMOUS_TOXIC", "MAJORITY_TOXIC", "MAJORITY_NONTOXIC", "UNANIMOUS_NONTOXIC"):
        print(f"{lab:<22} {int((out['tox_confidence'] == lab).sum()):>7,}")
    print("-" * 30)
    print(f"{'passes double filter':<22} {int((out['passes_double_filter'] == 'YES').sum()):>7,} / {n:,}")
    print(f"\nSaved: {args.out}")
    print("Reminder: a non-toxic call means 'no predicted fitness burden'. It is NOT evidence "
          "that the sequence expresses, folds, or functions.")


if __name__ == "__main__":
    main()
