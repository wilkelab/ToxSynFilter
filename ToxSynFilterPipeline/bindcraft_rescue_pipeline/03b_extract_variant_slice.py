#!/usr/bin/env python3
"""Rebuild one temperature's SolubleMPNN variants as a stage-04 input, from the bundle.

Stage 03 needs LigandMPNN and a GPU, and the analysis bundle ships generated sequences for
only one temperature. The bundle's combined predictions table, however, carries the sequence
and every stage-03 provenance column for the whole temperature ladder, so any single
temperature can be written back out as the FASTA + metadata pair stage 04 reads.

Only the provenance columns are copied. The table's own prediction columns are left behind
so stage 04 recomputes them with the current models rather than inheriting an older run's
calls.
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]

import argparse
import sys

import pandas as pd

sys.path.insert(0, str(_REPO / "src"))
from data_paths import RESCUE_OUT, RESCUE_T10_PRED  # noqa: E402

# Stage 03's metadata columns, in its order. mpnn_overall_confidence and mpnn_seq_rec are
# what stage 05b reads back for its head fields, so a slice missing them is not a substitute.
META_COLS = ["seq_id", "parent_identifier", "parent_design", "parent_pdb_path", "temperature",
             "sample_index", "sequence", "is_control", "fixed_residues",
             "redesignable_residues", "mpnn_overall_confidence", "mpnn_seq_rec", "duplicate",
             "mpnn_command"]


def parse_args():
    p = argparse.ArgumentParser(description="Extract one temperature's variants as a stage-04 input.")
    p.add_argument("--source-csv", type=Path, default=RESCUE_T10_PRED,
                   help="Combined predictions table carrying the sequence and provenance columns.")
    p.add_argument("--temperature", default="0.7",
                   help="Temperature to extract, as written in the table (e.g. 0.7), or 'all' "
                        "for the whole ladder.")
    p.add_argument("--parents", nargs="+", default=["T01A1011", "T01A1470"],
                   help="Parent identifiers to keep. Default: the published Figure 5 pair.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Default: <rescue out>/T<temperature>_mpnn_variants/")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    tag = f"T{args.temperature.replace('.', 'p')}"
    out_dir = args.out_dir or RESCUE_OUT / f"{tag}_mpnn_variants"
    fasta_path = out_dir / "mpnn_variants.fasta"
    meta_path = out_dir / "mpnn_variants_metadata.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pth in (fasta_path, meta_path):
        if pth.exists() and not args.force:
            sys.exit(f"ERROR: {pth} exists. Use --force to overwrite.")

    if not args.source_csv.exists():
        sys.exit(f"ERROR: source table not found: {args.source_csv}\n"
                 "  It ships as rescue_inputs/T10_combined_final/doublefilter_predictions_natrelaxed.csv.")

    df = pd.read_csv(args.source_csv, low_memory=False)
    missing = [c for c in META_COLS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: source table lacks stage-03 provenance columns: {missing}")

    keep = df["parent_identifier"].isin(args.parents)
    # Each parent's unredesigned sequence is stored with temperature="control", so it is
    # selected by parent rather than by the requested temperature.
    is_control = df["is_control"].astype(str).str.lower().isin(("true", "1"))
    if args.temperature == "all":
        wanted = keep
    else:
        wanted = keep & ((df["temperature"].astype(str) == args.temperature) | is_control)
    out = df[wanted][META_COLS].copy()
    # The table pools several runs, so each parent's control sequence appears once per run
    # and stage 04 would reject the duplicate seq_ids.
    out = out.drop_duplicates("seq_id", keep="first")
    if out.empty:
        temps = sorted(df.loc[keep, "temperature"].astype(str).unique())
        sys.exit(f"ERROR: no rows for temperature {args.temperature!r} and parents "
                 f"{args.parents}. Available: {temps}")

    counts = out.groupby(["parent_identifier", "temperature"]).size()
    print(f"source: {args.source_csv}")
    print(counts.to_string())

    out.to_csv(meta_path, index=False)
    with open(fasta_path, "w") as fh:
        for _, r in out.iterrows():
            fh.write(f">{r['seq_id']}\n{r['sequence']}\n")
    print(f"\nSaved: {fasta_path}\nSaved: {meta_path}")
    print(f"\nNext: python 04_predict_doublefilter_from_fasta.py "
          f"--fasta {fasta_path} --meta-csv {meta_path} \\\n"
          f"         --embeddings-csv {out_dir / 'mpnn_variants_embeddings.csv'} "
          f"--out-csv {RESCUE_OUT / 'doublefilter_predictions.csv'}")


if __name__ == "__main__":
    main()
