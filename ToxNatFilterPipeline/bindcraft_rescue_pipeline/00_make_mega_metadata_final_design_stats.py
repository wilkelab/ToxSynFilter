#!/usr/bin/env python3
"""
00_make_mega_metadata_final_design_stats.py

Stage 1 of the BindCraft toxic-design rescue pipeline.

Reconstruct a full design-metadata table by merging every available
``final_design_stats.csv`` column back onto the BindCraft design workbook.

The workbook's ``file`` column is unreliable (the BindCraft tree was reorganized
after the workbook was generated, so only ~half of the relative paths resolve).
This script therefore IGNORES ``file`` as a join key and instead builds a
``Design -> final_design_stats.csv`` index by scanning the BindCraft tree(s)
under ``--bindcraft-roots`` and joins on the unique ``Design`` column, which is
present in both the workbook and every final_design_stats.csv.

Outputs (to --out-dir):
  mega_metadata_final_design_stats.csv   authoritative downstream metadata table
  mega_metadata_QA_report.txt            human-readable counts + warnings
  mega_metadata_QA_report.json           same, structured
  unmatched_designs.csv                  workbook Designs with no stats CSV on disk
  ambiguous_designs.csv                  Designs found in >1 stats CSV (+ candidates)

This script does NOT modify the source .xlsx (opened read-only).

Usage:
  python 00_make_mega_metadata_final_design_stats.py
  python 00_make_mega_metadata_final_design_stats.py --workbook PATH --bindcraft-roots A B
  python 00_make_mega_metadata_final_design_stats.py --dry-run
  python 00_make_mega_metadata_final_design_stats.py --force      # overwrite existing mega CSV
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_paths import RESCUE_OUT  # noqa: E402

# ==================== CONFIGURATION ====================
DEFAULT_WORKBOOK = Path(
    "/stor/work/Ellington/DougC/DARPA-RIDDL/03_Anti-CRISPRs/BindCraft/"
    "bindcraft_designs_as_of_2025-08-10.xlsx"
)
# Large working data lives outside the repo; the paths are named in data_paths.py
# (DATA_ROOT / RESCUE_OUT / RESCUE_INPUTS).
DEFAULT_OUT_DIR = RESCUE_OUT

JOIN_KEY = "Design"          # unique in workbook AND in each final_design_stats.csv
STATS_GLOB = "final_design_stats.csv"
# =======================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Merge all final_design_stats.csv columns onto the BindCraft workbook (Stage 1)."
    )
    p.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK,
                   help="BindCraft design workbook .xlsx (read-only).")
    p.add_argument("--bindcraft-roots", type=Path, nargs="+", default=None,
                   help="Root dir(s) to scan for final_design_stats.csv. "
                        "Default: the workbook's parent directory.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Output directory for the mega CSV + QA report.")
    p.add_argument("--sheet", default=None,
                   help="Workbook sheet name (default: first sheet).")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be merged, write nothing.")
    p.add_argument("--force", action="store_true",
                   help="Overwrite an existing mega CSV (otherwise exit if present).")
    return p.parse_args()


def find_stats_csvs(roots):
    """Return the sorted, de-duplicated list of final_design_stats.csv under roots."""
    csvs = []
    for r in roots:
        csvs += glob.glob(os.path.join(str(r), "**", STATS_GLOB), recursive=True)
    return sorted(set(csvs))


def build_stats_table(csvs, warnings):
    """Concatenate all readable final_design_stats.csv files.

    Returns (stats_all, design_to_csvs):
      stats_all      : DataFrame, one row per (Design, source csv), all stat columns
                       (union across files) plus provenance columns.
      design_to_csvs : dict Design -> sorted list of csv paths it appears in.
    """
    frames = []
    design_to_csvs = {}
    n_ok = 0
    for c in csvs:
        try:
            df = pd.read_csv(c, low_memory=False)
        except Exception as e:  # unreadable / corrupt CSV
            warnings.append(f"UNREADABLE stats CSV skipped: {c} ({e})")
            continue
        if JOIN_KEY not in df.columns:
            warnings.append(f"stats CSV missing '{JOIN_KEY}' column, skipped: {c}")
            continue
        df = df.copy()
        df["source_final_design_stats_csv"] = c
        df["bindcraft_run_dir"] = os.path.dirname(c)
        for d in df[JOIN_KEY].dropna().astype(str).unique():
            design_to_csvs.setdefault(d, set()).add(c)
        frames.append(df)
        n_ok += 1

    if not frames:
        sys.exit("ERROR: no usable final_design_stats.csv found under the given roots.")

    stats_all = pd.concat(frames, ignore_index=True, sort=False)
    stats_all[JOIN_KEY] = stats_all[JOIN_KEY].astype(str)
    design_to_csvs = {d: sorted(v) for d, v in design_to_csvs.items()}
    return stats_all, design_to_csvs, n_ok


def main():
    args = parse_args()
    roots = args.bindcraft_roots or [args.workbook.parent]
    warnings = []

    if not args.workbook.exists():
        sys.exit(f"ERROR: workbook not found: {args.workbook}")

    out_csv = args.out_dir / "mega_metadata_final_design_stats.csv"
    if out_csv.exists() and not args.force and not args.dry_run:
        sys.exit(f"ERROR: {out_csv} already exists. Use --force to overwrite.")

    # ---- 1. workbook (read-only) ----
    print(f"Reading workbook (read-only): {args.workbook}")
    wb = pd.read_excel(args.workbook, sheet_name=args.sheet or 0)
    print(f"  workbook rows: {len(wb):,} | columns: {len(wb.columns)}")
    if JOIN_KEY not in wb.columns:
        sys.exit(f"ERROR: workbook has no '{JOIN_KEY}' column. Found: {list(wb.columns)}")
    wb[JOIN_KEY] = wb[JOIN_KEY].astype(str)
    if not wb[JOIN_KEY].is_unique:
        n_dup = int(wb[JOIN_KEY].duplicated().sum())
        warnings.append(f"workbook '{JOIN_KEY}' has {n_dup} duplicate values "
                        f"(merge may attach the same stats to multiple rows)")

    # ---- 2. scan stats CSVs ----
    print(f"Scanning for {STATS_GLOB} under: {[str(r) for r in roots]}")
    csvs = find_stats_csvs(roots)
    print(f"  found {len(csvs)} {STATS_GLOB} files")
    stats_all, design_to_csvs, n_ok = build_stats_table(csvs, warnings)
    print(f"  readable: {n_ok} | unique Designs on disk: {len(design_to_csvs):,} | "
          f"stats rows: {len(stats_all):,} | stats columns: {len(stats_all.columns)}")

    # ---- 3. resolve ambiguous Designs (in >1 CSV); dedupe to one stats row/Design ----
    ambiguous = {d: cs for d, cs in design_to_csvs.items() if len(cs) > 1}
    if ambiguous:
        warnings.append(f"{len(ambiguous)} Design(s) appear in >1 stats CSV; "
                        f"keeping first occurrence (see ambiguous_designs.csv)")
    stats_dedup = stats_all.drop_duplicates(subset=JOIN_KEY, keep="first").copy()
    stats_dedup["finalstats_n_candidate_csvs"] = stats_dedup[JOIN_KEY].map(
        lambda d: len(design_to_csvs.get(d, []))
    )

    # ---- 4. collision-safe column namespacing ----
    provenance_added = {"source_final_design_stats_csv", "bindcraft_run_dir",
                        "finalstats_n_candidate_csvs"}
    collisions = (set(wb.columns) & set(stats_dedup.columns)) - {JOIN_KEY} - provenance_added
    collisions = sorted(collisions)
    if collisions:
        print(f"  collision columns (namespaced workbook_/finalstats_): {collisions}")
    wb_ns = wb.rename(columns={c: f"workbook_{c}" for c in collisions})
    stats_ns = stats_dedup.rename(columns={c: f"finalstats_{c}" for c in collisions})

    # ---- 5. merge (left: keep every workbook row) ----
    mega = wb_ns.merge(stats_ns, on=JOIN_KEY, how="left")
    mega["source_workbook_path"] = str(args.workbook)
    mega["finalstats_matched"] = mega["source_final_design_stats_csv"].notna()
    mega["finalstats_ambiguous"] = mega[JOIN_KEY].isin(set(ambiguous))

    # ---- 6. QA ----
    n_rows = len(mega)
    id_col = "identifier" if "identifier" in mega.columns else None
    n_unique_ids = int(mega[id_col].nunique()) if id_col else None
    n_matched = int(mega["finalstats_matched"].sum())
    n_unmatched = n_rows - n_matched
    unmatched_designs = mega.loc[~mega["finalstats_matched"], JOIN_KEY].tolist()

    qa = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "workbook": str(args.workbook),
        "bindcraft_roots": [str(r) for r in roots],
        "n_workbook_rows": n_rows,
        "n_unique_identifiers": n_unique_ids,
        "n_stats_csvs_found": len(csvs),
        "n_stats_csvs_readable": n_ok,
        "n_unique_designs_on_disk": len(design_to_csvs),
        "n_matched_to_stats": n_matched,
        "n_unmatched": n_unmatched,
        "n_ambiguous_designs": len(ambiguous),
        "n_collision_columns": len(collisions),
        "collision_columns": collisions,
        "n_mega_columns": len(mega.columns),
        "warnings": warnings,
    }

    print("\n==================== QA SUMMARY ====================")
    for k in ["n_workbook_rows", "n_unique_identifiers", "n_matched_to_stats",
              "n_unmatched", "n_stats_csvs_readable", "n_unique_designs_on_disk",
              "n_ambiguous_designs", "n_collision_columns", "n_mega_columns"]:
        print(f"  {k}: {qa[k]}")
    if warnings:
        print("  warnings:")
        for w in warnings:
            print(f"    - {w}")
    print("====================================================")

    if args.dry_run:
        print("\n[dry-run] no files written.")
        return

    # ---- 7. write outputs ----
    os.makedirs(args.out_dir, exist_ok=True)
    mega.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}  ({n_rows:,} rows x {len(mega.columns)} cols)")

    qa_txt = args.out_dir / "mega_metadata_QA_report.txt"
    with open(qa_txt, "w") as f:
        f.write("BindCraft mega-metadata QA report\n")
        for k, v in qa.items():
            if k in ("collision_columns", "warnings"):
                f.write(f"{k}:\n")
                for item in v:
                    f.write(f"    - {item}\n")
            else:
                f.write(f"{k}: {v}\n")
    qa_json = args.out_dir / "mega_metadata_QA_report.json"
    with open(qa_json, "w") as f:
        json.dump(qa, f, indent=2)
    print(f"Saved: {qa_txt}")
    print(f"Saved: {qa_json}")

    # sidecar lists
    unmatched_path = args.out_dir / "unmatched_designs.csv"
    pd.DataFrame({JOIN_KEY: unmatched_designs}).to_csv(unmatched_path, index=False)
    print(f"Saved: {unmatched_path}  ({len(unmatched_designs):,} rows)")

    amb_rows = [{JOIN_KEY: d, "candidate_csvs": ";".join(cs)} for d, cs in sorted(ambiguous.items())]
    amb_path = args.out_dir / "ambiguous_designs.csv"
    pd.DataFrame(amb_rows, columns=[JOIN_KEY, "candidate_csvs"]).to_csv(amb_path, index=False)
    print(f"Saved: {amb_path}  ({len(amb_rows):,} rows)")

    print(f"\nDone. Authoritative metadata table: {out_csv}")


if __name__ == "__main__":
    main()
