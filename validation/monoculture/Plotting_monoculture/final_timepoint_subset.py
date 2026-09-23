#!/usr/bin/env python3
"""Keep the last OD600 reading per (trial, well_uid), optionally selecting plate rows.

Works with the tidy monoculture tables and retains KEEP_COLS. --rows selects
plate geometry; consult that plate's tidy script for condition/colony assignments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OD = HERE / "BC" / "bc_monoculture_od_tidy.csv"

# The columns the output keeps, in this order. Edit here to change the slice.
KEEP_COLS = ["well_uid", "construct_id", "OD600_corr"]


def final_timepoint_subset(df: pd.DataFrame, rows: list[str] | None) -> pd.DataFrame:
    last = df.loc[df.groupby(["trial", "well_uid"])["time_idx"].idxmax()]
    if rows:
        wanted = [r.strip().upper() for r in rows]
        missing = sorted(set(wanted) - set(last["row_letter"].unique()))
        if missing:
            raise SystemExit(f"row_letter(s) not present in the plate: {', '.join(missing)}")
        last = last[last["row_letter"].isin(wanted)]
    return last.sort_values(["trial", "row_letter", "col_num"])[KEEP_COLS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--od", type=Path, default=DEFAULT_OD,
                    help="tidy OD600 CSV to slice (default: the BC plate)")
    ap.add_argument("--rows", nargs="*", default=[], metavar="ROW",
                    help="plate row letters to keep, e.g. --rows B C (default: all rows)")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="output CSV (default: <input stem minus _tidy>_final_timepoint"
                         "[_rows<ROWS>].csv next to the input)")
    args = ap.parse_args()

    df = pd.read_csv(args.od)
    out_df = final_timepoint_subset(df, args.rows)

    out = args.out
    if out is None:
        stem = args.od.stem.removesuffix("_tidy")
        suffix = f"_rows{''.join(r.strip().upper() for r in args.rows)}" if args.rows else ""
        out = args.od.parent / f"{stem}_final_timepoint{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False)

    print(f"{len(out_df)} rows -> {out}")


if __name__ == "__main__":
    main()
