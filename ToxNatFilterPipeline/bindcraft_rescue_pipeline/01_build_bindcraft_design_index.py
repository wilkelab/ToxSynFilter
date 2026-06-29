#!/usr/bin/env python3
"""
01_build_bindcraft_design_index.py

Stage 2 of the BindCraft toxic-design rescue pipeline.

Read the authoritative mega-metadata table (Stage 1 output) and build a reusable
index that maps each design to its Accepted BindCraft complex PDB, with the binder
chain, target chain(s), binder length, the original accepted sequence, and the
fixed/redesignable binder positions needed for SolubleMPNN.

Accepted PDBs are named ``<Design>_model<N>.pdb`` (binder = chain B, target = chain A
for the SpCas9 designs verified in Stage 0). The index is keyed by ``Design`` (never
the workbook ``file`` column, which is unreliable).

Optional ``--allow-fallback`` resolves designs lacking an Accepted PDB to a Trajectory
backbone (matched by length+seed token l<L>_s<S>) or an MPNN/relaxed PDB, recording
which source was used.

Output (to --out-csv): bindcraft_accepted_design_index.csv — one row per design that
resolves to a structure.

Usage:
  python 01_build_bindcraft_design_index.py
  python 01_build_bindcraft_design_index.py --mega-csv PATH --bindcraft-roots A B --out-csv PATH
  python 01_build_bindcraft_design_index.py --allow-fallback
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import pandas as pd

from rescue_lib import parse_pdb_chains

DEFAULT_MEGA = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/"
                    "mega_metadata_final_design_stats.csv")
DEFAULT_ROOTS = [Path("/stor/work/Ellington/DougC/DARPA-RIDDL/03_Anti-CRISPRs/BindCraft")]
DEFAULT_OUT = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/"
                   "bindcraft_accepted_design_index.csv")

MODEL_RE = re.compile(r"(.+)_model\d+\.pdb$")
LS_RE = re.compile(r"l(\d+)_s(\d+)")


def parse_args():
    p = argparse.ArgumentParser(description="Build BindCraft accepted-design -> PDB index (Stage 2).")
    p.add_argument("--mega-csv", type=Path, default=DEFAULT_MEGA)
    p.add_argument("--bindcraft-roots", type=Path, nargs="+", default=DEFAULT_ROOTS)
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    p.add_argument("--binder-chain", default="B", help="Binder chain ID (default B).")
    p.add_argument("--allow-fallback", action="store_true",
                   help="If no Accepted PDB, fall back to Trajectory (by l_s) or MPNN PDB.")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def ls_token(s):
    m = LS_RE.search(str(s))
    return (int(m.group(1)), int(m.group(2))) if m else None


def index_pdbs(roots, subdir):
    """Map Design (from <Design>_model<N>.pdb) -> sorted list of PDB paths under */<subdir>/."""
    idx = {}
    for r in roots:
        for p in glob.glob(os.path.join(str(r), "**", subdir, "*.pdb"), recursive=True):
            m = MODEL_RE.match(os.path.basename(p))
            if m:
                idx.setdefault(m.group(1), []).append(p)
    return {d: sorted(v) for d, v in idx.items()}


def index_pdbs_by_ls(roots, subdir):
    """Map (length, seed) -> sorted PDB paths for files under */<subdir>/ (recursively)."""
    idx = {}
    for r in roots:
        for p in glob.glob(os.path.join(str(r), "**", subdir, "**", "*.pdb"), recursive=True):
            k = ls_token(os.path.basename(p))
            if k:
                idx.setdefault(k, []).append(p)
    return {k: sorted(v) for k, v in idx.items()}


def interface_positions(interface_residues, binder_chain):
    """Parse 'B7,B10,...' -> sorted unique resnum strings on binder_chain."""
    if not isinstance(interface_residues, str) or not interface_residues.strip():
        return []
    out = []
    for tok in interface_residues.split(","):
        tok = tok.strip()
        if tok and tok[0] == binder_chain:
            out.append(tok[1:])
    # preserve numeric order
    return sorted(set(out), key=lambda x: int(x) if x.isdigit() else 1 << 30)


def main():
    args = parse_args()
    if args.out_csv.exists() and not args.force:
        sys.exit(f"ERROR: {args.out_csv} exists. Use --force to overwrite.")
    if not args.mega_csv.exists():
        sys.exit(f"ERROR: mega CSV not found: {args.mega_csv}. Run Stage 1 (00_*) first.")

    mega = pd.read_csv(args.mega_csv, low_memory=False)
    if "Design" not in mega.columns:
        sys.exit("ERROR: mega CSV has no 'Design' column.")
    mega["Design"] = mega["Design"].astype(str)
    print(f"mega rows: {len(mega):,}")

    accepted = index_pdbs(args.bindcraft_roots, "Accepted")
    print(f"Accepted-PDB designs on disk: {len(accepted):,}")
    if args.allow_fallback:
        mpnn = index_pdbs(args.bindcraft_roots, "MPNN")
        traj_ls = index_pdbs_by_ls(args.bindcraft_roots, "Trajectory")
        print(f"  fallback: MPNN designs={len(mpnn):,} | Trajectory (l,s) tokens={len(traj_ls):,}")
    else:
        mpnn, traj_ls = {}, {}

    # carry-through metadata columns when present
    keep_meta = [c for c in ["identifier", "Design", "targeted_nuclease", "Target_Hotspot",
                             "workbook_Target_Hotspot", "workbook_Sequence", "finalstats_Sequence",
                             "workbook_Length", "finalstats_Length", "InterfaceResidues",
                             "Average_i_pTM", "finalstats_Average_i_pTM", "MPNN_score",
                             "MPNN_seq_recovery", "source_final_design_stats_csv",
                             "bindcraft_run_dir", "file"] if c in mega.columns]

    rows, warnings = [], []
    for _, r in mega.iterrows():
        design = r["Design"]
        notes = []
        source_kind, pdb_paths = None, []
        if design in accepted:
            source_kind, pdb_paths = "Accepted", accepted[design]
        elif args.allow_fallback and design in mpnn:
            source_kind, pdb_paths = "MPNN", mpnn[design]
            notes.append("no Accepted PDB; used MPNN PDB")
        elif args.allow_fallback and ls_token(design) in traj_ls:
            source_kind, pdb_paths = "Trajectory", traj_ls[ls_token(design)]
            notes.append("no Accepted/MPNN PDB; used Trajectory backbone by (length,seed)")
        else:
            continue  # no structure -> not in the index

        rep_pdb = pdb_paths[0]
        try:
            chains = parse_pdb_chains(rep_pdb)
        except Exception as e:
            warnings.append(f"{design}: failed to parse {rep_pdb} ({e})")
            continue

        bc = args.binder_chain
        if bc not in chains:
            warnings.append(f"{design}: binder chain '{bc}' absent in {os.path.basename(rep_pdb)} "
                            f"(chains={list(chains)})")
            notes.append(f"binder chain {bc} missing")
            binder_seq, binder_resnums = "", []
        else:
            binder_seq, binder_resnums = chains[bc]
        target_chains = [c for c in chains if c != bc]

        fixed_pos = interface_positions(r.get("InterfaceResidues"), bc)
        # only keep fixed positions that actually exist in the binder chain
        fixed_pos = [p for p in fixed_pos if p in set(binder_resnums)]
        redesignable = [p for p in binder_resnums if p not in set(fixed_pos)]
        if binder_seq and not fixed_pos:
            notes.append("no interface residues found; whole binder chain redesignable")

        row = {c: r.get(c) for c in keep_meta}
        row.update({
            "structure_source": source_kind,
            "accepted_pdb_path": rep_pdb,
            "accepted_pdb_basename": os.path.basename(rep_pdb),
            "n_structure_pdbs": len(pdb_paths),
            "all_structure_pdbs": ";".join(pdb_paths),
            "accepted_dir": os.path.dirname(rep_pdb),
            "binder_chain": bc,
            "target_chains": ",".join(target_chains),
            "binder_length": len(binder_seq),
            "accepted_sequence_chainB": binder_seq,
            "fixed_residues": " ".join(f"{bc}{p}" for p in fixed_pos),       # MPNN format
            "redesignable_residues": " ".join(f"{bc}{p}" for p in redesignable),
            "n_fixed": len(fixed_pos),
            "n_redesignable": len(redesignable),
            "notes": "; ".join(notes),
        })
        rows.append(row)

    idx_df = pd.DataFrame(rows)
    print(f"\nDesigns indexed (resolved to a structure): {len(idx_df):,}")
    if len(idx_df):
        print("  by structure_source:", idx_df["structure_source"].value_counts().to_dict())
    if warnings:
        print(f"  warnings: {len(warnings)} (showing up to 5)")
        for w in warnings[:5]:
            print(f"    - {w}")

    os.makedirs(args.out_csv.parent, exist_ok=True)
    idx_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
