#!/usr/bin/env python3
"""
Slice a monoculture tidy OD600 table down to one row per well at the FINAL timepoint,
optionally restricted to a set of plate rows, keeping only KEEP_COLS.

Works on any of the *_monoculture_od_tidy.csv files in this tree (BC, BoltzGen, LEAH,
RFD3, Rescue) -- they all carry trial / well_uid / row_letter / time_idx / construct_id /
OD600_corr, which is everything this needs.

"Final timepoint" is taken per (trial, well_uid), not as one global max, so a plate whose
wells were read for different durations still yields each well's own last reading.

CAVEAT on --rows: on these plates the row letter encodes plate geometry, not biology, and
the encoding differs per plate. On the BC/BoltzGen/LEAH row-block layout, rows A-D are
trial 1 and E-H are trial 2, and treatment (M1 uninduced / M2 induced) also varies by row
-- so e.g. `--rows B C` keeps one uninduced and one induced replicate of trial 1 only, not
a matched pair. On the RFD3 layout the map is transposed again (construct by column, row
PAIRS = colony x induction). Check the plate map in the relevant tidy_monoculture_od.py
before reading anything into a row subset.

Usage:
    python final_timepoint_subset.py --od BC/bc_monoculture_od_tidy.csv --rows B C
    python final_timepoint_subset.py --od RFD3/rfd3_monoculture_od_tidy.csv   # all rows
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
