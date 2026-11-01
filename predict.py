#!/usr/bin/env python3
"""Score protein sequences with the five-seed ToxFilter and NatFilter ensemble.

    python predict.py --csv tests/Example_sequences.csv --seq Sequence
    python predict.py --fasta designs.fasta --device cpu
    python predict.py --embeddings-csv precomputed.csv

Embeds with ESMC after adding a start methionine (M) if it doesn't already have one; encodes
on GPU when one is present and falls back to CPU when it is not. Writes
predictions.csv in the working directory, sorted by decreasing toxic-vote count.

NatFilter runs relaxed by default: a sequence counts as natural when P(bindcraft) <= 0.8. 
Pass --nat-threshold 0 for the most stringent condition.

See README.md for more details.
"""
import argparse
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO / "ToxSynFilterPipeline" / "data_prep"))
sys.path.insert(0, str(_REPO))
import embed_runner as ER          # noqa: E402
import toxsynfilter as TSF         # noqa: E402

DEFAULT_OUT = Path("predictions.csv")   # beside wherever you run it
INFERENCE_PREPEND_M = "m_conditional" #this setting adds M wherever M doesn't exist as the starting amino acid, since ToxSynFilter was trained on M-containing sequences. 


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
    p.add_argument("--seq", default="sequence", dest="seq_col",
                   help="Sequence column name; a column called Protein is preferred when present")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    # embed_sequences.py resolves this to cuda when one is visible and cpu when none is, so
    # the default is a preference rather than a requirement. cuda:N pins that physical GPU.
    p.add_argument("--device", default="cuda",
                   help="encode step device: cuda (default), cuda:N, or cpu")
    p.add_argument("--models-root", type=Path, default=TSF.MODELS_ROOT_DEFAULT)
    p.add_argument("--seeds", nargs="+", default=TSF.ALL_SEEDS)
    p.add_argument("--bc-precision-target", type=float, default=TSF.BC_PRECISION_TARGET_DEFAULT,
                   help="Operating point of the toxicity head (default 0.75 = 75%% precision)")
    p.add_argument("--nat-threshold", type=float, default=TSF.NAT_RATIO_DEFAULT,
                   help="Relaxed-NatFilter ratio: natural when P(meta)+P(uniref) >= this "
                        "(default %(default)s, i.e. P(bindcraft) <= 0.8). 0 skips the override and "
                        "keeps each seed's own predict() call.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing --out")
    return p.parse_args()


def _report_reuse(path):
    """Say which embedding file is being reused and when it was written.

    Without the date, a stale file silently scores yesterday's sequences.
    """
    ts = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    print(f"Reusing embeddings written {ts}: {path}")
    print("  ESMC did not run. Delete that file to re-encode.", flush=True)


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
    if out_csv.exists():
        _report_reuse(out_csv)
    else:
        print(f"Encoding {src.name} with ESMC (device={args.device}, "
              f"--prepend-m {INFERENCE_PREPEND_M}) -> {out_csv}", flush=True)
        ER.embed_to_csv(src, out_csv, prepend_m=INFERENCE_PREPEND_M,
                        device=args.device, input_type=itype, **kw)
    ids, X, meta = ER.load_embeddings_csv(out_csv)
    seq_col = next((c for c in ("Protein", args.seq_col) if c in meta.columns), None)
    return ids, X, (meta[seq_col].astype(str).tolist() if seq_col else None)


def confidence_label(n_toxic, n_seeds):
    if n_toxic == n_seeds:
        return "UNANIMOUS_TOXIC"
    if n_toxic == 0:
        return "UNANIMOUS_NONTOXIC"
    if n_toxic > n_seeds / 2:
        return "MAJORITY_TOXIC"
    return "MAJORITY_NONTOXIC"


def score_embeddings(X, ids, seqs=None, seeds=TSF.ALL_SEEDS,
                     models_root=TSF.MODELS_ROOT_DEFAULT,
                     bc_precision_target=TSF.BC_PRECISION_TARGET_DEFAULT,
                     nat_threshold=TSF.NAT_RATIO_DEFAULT):
    """Score ESMC embeddings with the seed ensemble and return the prediction table.

    Each seed carries its own score threshold, so the per-seed calls are summed into
    votes rather than averaged into one probability. Rows come back sorted by toxic-vote
    count, which is the order predict.py writes to CSV.
    """
    n, n_seeds = len(ids), len(seeds)
    out = pd.DataFrame({"seq_id": ids})
    if seqs is not None:
        out["sequence"] = seqs

    toxic_votes = np.zeros(n, dtype=int)
    natural_votes = np.zeros(n, dtype=int)
    tox_prob_cols, nat_prob_cols = [], []

    for seed in seeds:
        bc_path, nat_path = TSF.resolve_seed_paths(seed, models_root)
        bc_bundle, nat_bundle = TSF.load_bundle(bc_path), TSF.load_bundle(nat_path)
        if list(nat_bundle["clf"].classes_) != [0, 1, 2]:
            raise ValueError(f"NatFilter seed {seed} classes_ != [0,1,2].")
        thr = TSF.threshold_from_bundle(bc_bundle, bc_precision_target)
        prob = TSF.predict_scores(bc_bundle, X)

        nat_proba = TSF.predict_proba_class(nat_bundle, X)
        nat_idx = TSF.apply_nat_ratio(nat_proba, TSF.predict_class(nat_bundle, X),
                                      nat_threshold)
        nat_prob = nat_proba[:, [TSF.META_IDX, TSF.UNIREF_IDX]].sum(axis=1)

        is_toxic = prob >= thr
        is_natural = nat_idx != TSF.BC_IDX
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
    return out.sort_values(["n_seeds_toxic", "tox_prob_mean"], ascending=[False, False])


def predict(df, id_col="ID", seq_col="sequence", device="cuda", embeddings_csv=None, **kw):
    """Embed the sequences in a dataframe and score them.

    Accepts a polars or pandas dataframe holding an id column and a sequence column.
    Returns (predictions, embeddings): the same table predict.py writes to CSV, and the
    960-dimensional ESMC embeddings it was scored from. Without embeddings_csv the
    embeddings are computed in a temporary directory every call; pass a path to cache
    them, and that file is reused on the next call instead of re-encoding.

    Remaining keyword arguments go to score_embeddings (seeds, bc_precision_target,
    nat_threshold, models_root).
    """
    if hasattr(df, "to_pandas"):          # polars in, pandas out
        df = df.to_pandas()
    missing = [c for c in (id_col, seq_col) if c not in df.columns]
    if missing:
        raise ValueError(f"dataframe has no column {missing}; it has {list(df.columns)}")

    with tempfile.TemporaryDirectory() as tmp:
        in_csv = Path(tmp) / "sequences.csv"
        df[[id_col, seq_col]].to_csv(in_csv, index=False)
        out_csv = Path(embeddings_csv) if embeddings_csv else Path(tmp) / "embeddings.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        if out_csv.exists():
            _report_reuse(out_csv)
        else:
            print(f"Encoding {len(df):,} sequences with ESMC (device={device}, "
                  f"--prepend-m {INFERENCE_PREPEND_M})", flush=True)
            ER.embed_to_csv(in_csv, out_csv, prepend_m=INFERENCE_PREPEND_M, device=device,
                            input_type="csv", id_col=id_col, seq_col=seq_col)
        ids, X, meta = ER.load_embeddings_csv(out_csv, id_col=id_col)
        embeddings = pd.read_csv(out_csv)

    seqs = meta[seq_col].astype(str).tolist() if seq_col in meta.columns else None
    print(f"\nScoring {len(ids):,} sequences with {len(kw.get('seeds', TSF.ALL_SEEDS))} "
          f"seed models (CPU)")
    return score_embeddings(X, ids, seqs, **kw), embeddings


def main():
    args = parse_args()
    if sum(bool(x) for x in (args.fasta, args.csv)) != 1 and not (
            args.embeddings_csv and args.embeddings_csv.exists()):
        sys.exit("ERROR: give exactly one of --fasta / --csv (or an existing --embeddings-csv).")
    if args.out.exists() and not args.force:
        sys.exit(f"ERROR: {args.out} exists. Use --force to overwrite.")

    ids, X, seqs = get_embeddings(args)
    n, n_seeds = len(ids), len(args.seeds)
    nat_rule = (f"relaxed @ ratio {args.nat_threshold:g}" if args.nat_threshold
                else "plain argmax")
    print(f"\nScoring {n:,} sequences with {n_seeds} seed models "
          f"@ precision target {args.bc_precision_target:.0%} (CPU)")
    print(f"NatFilter rule: {nat_rule}")

    out = score_embeddings(X, ids, seqs, args.seeds, args.models_root,
                           args.bc_precision_target, args.nat_threshold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\n{'consensus':<22} {'n':>7}")
    print("-" * 30)
    for lab in ("UNANIMOUS_TOXIC", "MAJORITY_TOXIC", "MAJORITY_NONTOXIC", "UNANIMOUS_NONTOXIC"):
        print(f"{lab:<22} {int((out['tox_confidence'] == lab).sum()):>7,}")
    print("-" * 30)
    print(f"{'passes double filter':<22} {int((out['passes_double_filter'] == 'YES').sum()):>7,} / {n:,}")
    print(f"\nSaved: {args.out}")
    print("Reminder: a non-toxic call means 'no predicted fitness burden' only.")


if __name__ == "__main__":
    main()
