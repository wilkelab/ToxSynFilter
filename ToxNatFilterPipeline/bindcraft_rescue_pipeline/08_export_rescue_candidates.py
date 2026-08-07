#!/usr/bin/env python3
"""
08_export_rescue_candidates.py

Export the final rescue candidates as:
  A. rescue_candidates.fasta  — FASTA ranked by Average_i_pTM descending (BindCraft convention)
  B. rescue_candidates.csv    — full table with BindCraft metrics + tox/nat probabilities

Reads rescue_final_design_stats.csv (built by 06_summarize_rescue_funnel.py), which carries:
  - All Tier-2 interface metrics (dG, ShapeComplementarity, Binder_RMSD, etc.)
  - pass_all_filters (from 05b check_filters — BindCraft's own filter function)
  - bc_tox_prob_mean, bc_tox_prob_std, naturalness_pass, doublefilter_pass (from Stage 04)
  - BindCraft head cols: Rank, Design, Protocol, Seed, Helicity, Target_Hotspot, MPNN_score, etc.

Run 06_summarize_rescue_funnel.py before this script to regenerate rescue_final_design_stats.csv.

Optional:
  --copy-to-accepted  — copy best-model relaxed PDB to Accepted/ for each passing design.

Usage:
  python 08_export_rescue_candidates.py
  python 08_export_rescue_candidates.py --copy-to-accepted
  python 08_export_rescue_candidates.py --input-csv /path/to/rescue_final_design_stats.csv
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import RESCUE_OUT  # noqa: E402

BASE = RESCUE_OUT
DEFAULT_INPUT_CSV = BASE / "af2_validation/rescue_final_design_stats.csv"
DEFAULT_OUT_DIR = BASE / "summary"
AF2_ROOT = BASE / "af2_validation"


def parse_args():
    p = argparse.ArgumentParser(description="Export final rescue candidates to FASTA + CSV.")
    p.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV,
                   help="rescue_final_design_stats.csv from 06 (default). Contains all metrics + tox/nat cols.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--copy-to-accepted", action="store_true",
                   help="Copy best-model relaxed PDB to Accepted/ for each passing design.")
    return p.parse_args()


def best_model_num(row):
    """Return 1 or 2 based on which model has higher i_pTM (BindCraft convention)."""
    v1 = row.get("1_i_pTM", float("nan"))
    v2 = row.get("2_i_pTM", float("nan"))
    try:
        if pd.isna(v1) and pd.isna(v2):
            return 1
        if pd.isna(v1):
            return 2
        if pd.isna(v2):
            return 1
        return 1 if float(v1) >= float(v2) else 2
    except (TypeError, ValueError):
        return 1


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.input_csv.exists():
        sys.exit(
            f"ERROR: input CSV not found: {args.input_csv}\n"
            "Run 06_summarize_rescue_funnel.py first."
        )

    df = pd.read_csv(args.input_csv, low_memory=False)
    print(f"Loaded {len(df)} rows from {args.input_csv}")

    if "pass_all_filters" not in df.columns:
        sys.exit(
            "ERROR: pass_all_filters column missing.\n"
            "Re-run 05b (filters are default-on): 05b_bindcraft_tier2_scoring.py --recompute\n"
            "Then re-run 06_summarize_rescue_funnel.py."
        )

    # select rows that passed ALL three gates:
    #   1. pass_all_filters  — Tier-2 BindCraft structural filters (dG, SC, Binder_RMSD, etc.)
    #   2. toxfilter_pass    — ESMC-based ToxFilter (majority-vote across seeds)
    #   3. naturalness_pass  — ESMC-based NatFilter (majority-vote across seeds)
    tier2_scored = df["pass_all_filters"].notna()
    tox_ok  = df["toxfilter_pass"]    == True if "toxfilter_pass"    in df.columns else True  # noqa: E712
    nat_ok  = df["naturalness_pass"]  == True if "naturalness_pass"  in df.columns else True  # noqa: E712
    passers = df[tier2_scored & (df["pass_all_filters"] == True) & tox_ok & nat_ok].copy()  # noqa: E712
    print(f"Tier-2 scored: {tier2_scored.sum()} | pass_all_filters: {(df['pass_all_filters']==True).sum()} "  # noqa: E712
          f"| also tox+nat pass: {len(passers)}")

    if len(passers) == 0:
        sys.exit("ERROR: no rows passed filters — re-run 05b --recompute then 06.")

    # rename safe_name → Design if not already done by the merge
    if "safe_name" in passers.columns and "Design" not in passers.columns:
        passers = passers.rename(columns={"safe_name": "Design"})

    # sort by Average_i_pTM descending — matches BindCraft's ranking convention
    if "Average_i_pTM" in passers.columns:
        passers = passers.sort_values("Average_i_pTM", ascending=False)
    passers.insert(0, "Rank", range(1, len(passers) + 1))

    # ---- A. FASTA ----
    fasta_path = args.out_dir / "rescue_candidates.fasta"
    with open(fasta_path, "w") as fh:
        for _, row in passers.iterrows():
            design = str(row.get("Design", row.get("seq_id", "unknown")))
            rank   = str(int(row["Rank"])) if pd.notna(row.get("Rank")) else "?"
            iptm   = f"{row['Average_i_pTM']:.3f}" if pd.notna(row.get("Average_i_pTM")) else "NA"
            dg     = f"{row['Average_dG']:.2f}"    if pd.notna(row.get("Average_dG"))    else "NA"
            sc     = f"{row['Average_ShapeComplementarity']:.2f}" if pd.notna(row.get("Average_ShapeComplementarity")) else "NA"
            rmsd   = f"{row['Average_Hotspot_RMSD']:.2f}" if pd.notna(row.get("Average_Hotspot_RMSD")) else "NA"
            tox    = f"{row['bc_tox_prob_mean']:.3f}" if pd.notna(row.get("bc_tox_prob_mean")) else "NA"
            temp   = str(row.get("temperature", "NA"))
            seq    = str(row.get("sequence", ""))
            fh.write(f">{rank}_{design} | i_pTM={iptm} dG={dg} SC={sc} Hotspot_RMSD={rmsd} tox_prob={tox} temp={temp}\n{seq}\n")
    print(f"Saved FASTA: {fasta_path}  ({len(passers)} sequences)")

    # ---- B. Summary CSV ----
    csv_path = args.out_dir / "rescue_candidates.csv"
    passers.to_csv(csv_path, index=False)
    print(f"Saved CSV:   {csv_path}")

    # report tox/nat summary for the passers
    for col in ("bc_tox_prob_mean", "naturalness_pass", "doublefilter_pass", "n_nontoxic_seeds", "n_natural_seeds"):
        if col in passers.columns:
            val = passers[col]
            if val.dtype == bool or col.endswith("_pass"):
                print(f"  {col}: {(val == True).sum()}/{len(passers)} True")  # noqa: E712
            else:
                print(f"  {col}: mean={val.mean():.3f} min={val.min():.3f} max={val.max():.3f}")

    # ---- C. --copy-to-accepted ----
    if args.copy_to_accepted:
        print("\nCopying best-model PDBs to Accepted/ ...")
        copied, missing = [], []
        for _, row in passers.iterrows():
            design = str(row.get("Design", ""))
            parent = str(row.get("parent_identifier", ""))
            if not design or not parent:
                missing.append(f"(no Design/parent for row {_})")
                continue

            model_n = best_model_num(row)
            src = AF2_ROOT / parent / "MPNN" / "Relaxed" / f"{design}_model{model_n}.pdb"
            if not src.exists():
                alt = model_n % 2 + 1
                src_alt = AF2_ROOT / parent / "MPNN" / "Relaxed" / f"{design}_model{alt}.pdb"
                if src_alt.exists():
                    src = src_alt
                    model_n = alt
                else:
                    missing.append(str(src))
                    continue

            accepted_dir = AF2_ROOT / parent / "Accepted"
            accepted_dir.mkdir(parents=True, exist_ok=True)
            dst = accepted_dir / f"{design}_best.pdb"
            shutil.copy(src, dst)
            copied.append(f"  {src.name} -> {dst.name}")

        for line in copied:
            print(line)
        if missing:
            print(f"\nWARNING: {len(missing)} PDB(s) not found:")
            for m in missing:
                print(f"  {m}")
        print(f"\nCopied {len(copied)} PDB(s) to Accepted/")


if __name__ == "__main__":
    main()
