#!/usr/bin/env python3
"""Tidy the mixed-library monoculture plate and join both DESeq2 label tables.

Uses the fixed map below: eight metagenomic constructs on the left, two
BindCraft constructs plus GFP/blanks on the right; each has M1/M2 triplicates.
Changing --od or --prefix does not change this map. Figure 1d uses a different
BindCraft plate and requires its matched tidy inputs.

Default input is metagenomic_first_try.csv. Writes <prefix>trial2_tidy.csv and
<prefix>trial2_well_summary.csv; trial2 is a filename suffix, not a map selector.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import REPO
from od_common import WELL_RE, blank_correct, parse_plate_csv, well_summary

HERE = Path(__file__).resolve().parent
DEFAULT_OD = HERE / "metagenomic_first_try.csv"
_DATA = REPO / "paper" / "data"
DEFAULT_DESEQ = [
    _DATA / "T2_M1_vs_M2_DESeq2_shrunken_7k.csv",   # BindCraft library
    _DATA / "T2_M1_vs_M2_DESeq2_shrunken_30k.csv",  # metagenomic library
]

# --- plate map -------------------------------------------------------------
# Row -> construct, per 6-column block. "BLANK" = media only, "GFP" = control.
LEFT_BLOCK = {
    "A": "KLV09598.1_1",
    "B": "EOJ97614.1_1",
    "C": "EOJ57585.1_1",
    "D": "AUJI01000018.16164061954_4",
    "E": "KMV15954.1_8",
    "F": "BAE46251.1_8",
    "G": "EGG92674.1",
    "H": "KMK52890.1",
}
RIGHT_BLOCK = {
    "A": "T08A0122",
    "B": "T04A0949",
    "C": "GFP",
    "D": "BLANK",
    "E": "BLANK",
    "F": "BLANK",
    "G": "BLANK",
    "H": "BLANK",
}
# column -> (block, treatment). Replicate = ((col - 1) % 3) + 1.
COL_MAP = {
    **{c: ("left", "M1") for c in (1, 2, 3)},
    **{c: ("left", "M2") for c in (4, 5, 6)},
    **{c: ("right", "M1") for c in (7, 8, 9)},
    **{c: ("right", "M2") for c in (10, 11, 12)},
}

# --- NGS stats -------------------------------------------------------------
NGS_COLS = {
    "ID": "construct_id",
    "baseMean": "NGS_baseMean",
    "log2FoldChange": "NGS_lfc",
    "lfcSE": "NGS_lfcSE",
    "pvalue": "NGS_pvalue",
    "padj": "NGS_padj",
}
CANONICAL_LIB = "7k"  # if an ID appears in both tables, the 7k stats win

# These columns are the same for every timepoint of a well, so the per-well summary
# takes them from its first row.
SUMMARY_META_COLS = [
    "source_file", "well", "row_letter", "col_num", "block", "construct_id",
    "sample_type", "treatment", "replicate", "NGS_source", "NGS_lfc", "NGS_lfcSE",
    "NGS_padj", "NGS_baseMean", "NGS_toxic_label",
]


def annotate_plate_map(df: pd.DataFrame) -> pd.DataFrame:
    """Attach construct / treatment / replicate from the hard-coded plate map."""
    parts = df["well"].str.extract(WELL_RE)
    df["row_letter"] = parts[0]
    df["col_num"] = parts[1].astype(int)

    df["block"] = df["col_num"].map(lambda c: COL_MAP[c][0])
    df["treatment"] = df["col_num"].map(lambda c: COL_MAP[c][1])
    df["replicate"] = ((df["col_num"] - 1) % 3) + 1

    df["construct_id"] = [
        (LEFT_BLOCK if blk == "left" else RIGHT_BLOCK)[row]
        for blk, row in zip(df["block"], df["row_letter"])
    ]
    df["sample_type"] = np.select(
        [df["construct_id"] == "BLANK", df["construct_id"] == "GFP"],
        ["blank", "GFP"],
        default="construct",
    )
    return df


def _library_tag(path: Path) -> str:
    """'T2_M1_vs_M2_DESeq2_shrunken_7k.csv' -> '7k'. Falls back to the file stem."""
    m = re.search(r"(\d+k)$", path.stem)
    return m.group(1) if m else path.stem


def load_ngs(deseq_csvs: list[Path]) -> pd.DataFrame:
    """Stack the per-library DESeq2 tables into one construct_id -> stats lookup."""
    frames = []
    for p in deseq_csvs:
        tbl = pd.read_csv(p).rename(columns=NGS_COLS)[list(NGS_COLS.values())]
        tbl["NGS_source"] = _library_tag(p)
        print(f"  NGS {tbl['NGS_source'].iloc[0]:>4}: {len(tbl):,} rows from {p.name}")
        frames.append(tbl)
    ngs = pd.concat(frames, ignore_index=True)

    dups = sorted(ngs.loc[ngs["construct_id"].duplicated(), "construct_id"].unique())
    if dups:
        print(f"  NOTE: {len(dups)} ID(s) present in >1 DESeq2 table; keeping the "
              f"'{CANONICAL_LIB}' row: {dups[:10]}", file=sys.stderr)
        # Sort canonical-library rows first, then keep one row per ID.
        ngs = ngs.sort_values(
            "NGS_source", key=lambda s: s != CANONICAL_LIB, kind="stable"
        ).drop_duplicates("construct_id", keep="first")
    return ngs


def join_ngs(df: pd.DataFrame, deseq_csvs: list[Path]) -> pd.DataFrame:
    """Add NGS DESeq2 stats per construct. Negative LFC = depleted in M2 = toxic."""
    ngs = load_ngs(deseq_csvs)

    hits = set(ngs["construct_id"])
    wanted = {c for c in df["construct_id"].unique() if c not in ("GFP", "BLANK")}
    if wanted - hits:
        print(f"  WARNING: no NGS row in any DESeq2 table for {sorted(wanted - hits)}",
              file=sys.stderr)

    df = df.merge(ngs, on="construct_id", how="left")
    # DESeq2 toxic call used throughout the project: padj < 0.05 AND log2FC < -1
    df["NGS_toxic_label"] = np.where(
        df["NGS_lfc"].isna(),
        np.nan,
        ((df["NGS_padj"] < 0.05) & (df["NGS_lfc"] < -1)).astype(float),
    )
    return df


def coverage_report(df: pd.DataFrame) -> None:
    """Which plate-map wells have no data, and per-group replicate counts."""
    expected = {
        f"{row}{col}"
        for col, (blk, _) in COL_MAP.items()
        for row in (LEFT_BLOCK if blk == "left" else RIGHT_BLOCK)
    }
    seen = set(df["well"])
    missing = sorted(expected - seen, key=lambda w: (w[0], int(w[1:])))
    print(f"  wells parsed : {len(seen)} / {len(expected)} in plate map")
    if missing:
        print(f"  wells MISSING: {missing}")

    n_rep = (
        df.groupby(["construct_id", "treatment"])["well"].nunique()
        .rename("n_wells").reset_index()
    )
    odd = n_rep[(n_rep["n_wells"] != 3) & (n_rep["construct_id"] != "BLANK")]
    if not odd.empty:
        print("  NOTE: groups without exactly 3 replicate wells:")
        print(odd.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--od", nargs="+", type=Path, default=[DEFAULT_OD],
                    help="plate-reader wide CSV(s)")
    ap.add_argument("--deseq", nargs="+", type=Path, default=DEFAULT_DESEQ,
                    help="DESeq2 shrunken results CSV(s) (M1 vs M2); the 7k and 30k "
                         "libraries are stacked, 7k wins any ID collision")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--prefix", default="monoculture_od")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    frames = []
    for p in args.od:
        print(f"reading {p}")
        frames.append(parse_plate_csv(p))
    df = pd.concat(frames, ignore_index=True)

    df = annotate_plate_map(df)
    coverage_report(df)
    df = blank_correct(df)
    df = join_ngs(df, args.deseq)

    col_order = [
        "source_file", "well", "row_letter", "col_num", "block",
        "construct_id", "sample_type", "treatment", "replicate",
        "time_s", "time_h", "temp_C",
        "OD600", "OD600_blank", "OD600_corr", "ln_OD600_corr", "OD600_corr_norm_t0",
        "NGS_source", "NGS_lfc", "NGS_lfcSE", "NGS_pvalue", "NGS_padj", "NGS_baseMean",
        "NGS_toxic_label",
    ]
    tidy = df[col_order].sort_values(
        ["source_file", "construct_id", "treatment", "replicate", "time_s"]
    ).reset_index(drop=True)

    tidy_path = args.outdir / f"{args.prefix}trial2_tidy.csv"
    summ_path = args.outdir / f"{args.prefix}trial2_well_summary.csv"
    tidy.to_csv(tidy_path, index=False)
    well_summary(tidy, SUMMARY_META_COLS).to_csv(summ_path, index=False)

    print(f"wrote {tidy_path}  ({len(tidy):,} rows x {tidy.shape[1]} cols)")
    print(f"wrote {summ_path}")


if __name__ == "__main__":
    main()
