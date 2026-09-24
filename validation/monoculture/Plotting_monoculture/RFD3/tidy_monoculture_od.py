#!/usr/bin/env python3
"""Tidy OD600 exports for the RFD3-style prediction-validation plate.

Columns 1-5 hold Tox_1..5, 6-10 Safe_1..5, 11 GFP, and 12 blanks.
Rows A/B and C/D are uninduced/induced colony 1; E/F and G/H are colony 2.
Each condition has two technical wells per colony, four when pooled.
trial denotes colony within one plate run. construct_class records predicted
groups; no NGS depletion labels are joined.

Writes rfd3_monoculture_od_tidy.csv and rfd3_monoculture_od_well_summary.csv.
Use plot_monoculture_rfd3.py for these tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from od_common import (  # noqa: E402
    BLANK_GROWTH_TOL, BLANK_OUTLIER_FACTOR, WELL_RE,
    blank_correct, parse_plate_csv, well_summary,
)

DEFAULT_OD = HERE / "rfd3 trial 1 and 2.csv"

# --- plate map -------------------------------------------------------------
# Column -> construct. "BLANK" = media only, "GFP" = positive control.
COL_CONSTRUCT = {
    **{c: f"Tox_{c}" for c in range(1, 6)},         # cols 1-5
    **{c: f"Safe_{c - 5}" for c in range(6, 11)},   # cols 6-10
    11: "GFP",
    12: "BLANK",
}
# Row -> (trial, treatment, replicate). The two rows of a pair are technical replicates of
# the same colony under the same induction; the pairs alternate M1/M2 within each colony.
ROW_MAP = {
    "A": (1, "M1", 1), "B": (1, "M1", 2),
    "C": (1, "M2", 1), "D": (1, "M2", 2),
    "E": (2, "M1", 1), "F": (2, "M1", 2),
    "G": (2, "M2", 1), "H": (2, "M2", 2),
}
N_REPLICATE_WELLS = 2  # technical wells per (trial, treatment, construct); 4 when colonies pool

# --- predicted-group split -------------------------------------------------
# Read off the plate label, which records the double-filter call. These are MODEL
# PREDICTIONS, not measurements: the Safe group is named "Nontoxic and natural" (what
# the filters predicted) and figures title the legend "Predicted groups" for the same
# reason. Growth is the measured outcome; the group is the prediction being tested.
TOXIC_PREFIX = "TOX_"
SAFE_PREFIX = "SAFE_"
CLASS_TOXIC = "Toxic"
CLASS_SAFE = "Nontoxic and natural"
CLASS_CONTROL = "control"
CLASS_ORDER = [CLASS_TOXIC, CLASS_SAFE, CLASS_CONTROL]

# Blanks are averaged per (trial, treatment) rather than per plate: each of the four
# row pairs has its own two col-12 blanks, so every arm gets the media baseline read
# alongside it.
BLANK_KEYS = ("source_file", "trial", "treatment", "time_s")

# Per-well metrics carry these straight through from the well's first row.
SUMMARY_META_COLS = [
    "trial", "well_uid", "source_file", "well", "row_letter", "col_num",
    "construct_id", "construct_class", "sample_type", "treatment", "replicate",
]


def annotate_plate_map(df: pd.DataFrame) -> pd.DataFrame:
    """Attach construct / trial / treatment / replicate / class from the plate map."""
    parts = df["well"].str.extract(WELL_RE)
    df["row_letter"] = parts[0]
    df["col_num"] = parts[1].astype(int)

    unknown_col = sorted(set(df["col_num"]) - set(COL_CONSTRUCT))
    unknown_row = sorted(set(df["row_letter"]) - set(ROW_MAP))
    if unknown_col or unknown_row:
        raise ValueError(f"plate map covers cols {sorted(COL_CONSTRUCT)} and rows "
                         f"{sorted(ROW_MAP)}; data has extra col(s) {unknown_col} / "
                         f"row(s) {unknown_row}")

    df["construct_id"] = df["col_num"].map(COL_CONSTRUCT)
    df["trial"] = df["row_letter"].map(lambda r: ROW_MAP[r][0])
    df["treatment"] = df["row_letter"].map(lambda r: ROW_MAP[r][1])
    df["replicate"] = df["row_letter"].map(lambda r: ROW_MAP[r][2])

    df["sample_type"] = np.select(
        [df["construct_id"] == "BLANK", df["construct_id"] == "GFP"],
        ["blank", "GFP"],
        default="construct",
    )
    df["construct_class"] = classify_construct(df["construct_id"], df["sample_type"])
    unknown = sorted(set(df.loc[df["construct_class"] == "", "construct_id"]))
    if unknown:
        raise ValueError(
            f"construct(s) {unknown} are neither {TOXIC_PREFIX}* nor {SAFE_PREFIX}* -- "
            f"fix COL_CONSTRUCT or add the prefix to the classifier")
    return df


def classify_construct(construct_id: pd.Series, sample_type: pd.Series) -> pd.Series:
    """Toxic / Nontoxic and natural / control. Empty string for anything else."""
    upper = construct_id.str.upper()
    return pd.Series(
        np.select(
            [sample_type != "construct",
             upper.str.startswith(TOXIC_PREFIX),
             upper.str.startswith(SAFE_PREFIX)],
            [CLASS_CONTROL, CLASS_TOXIC, CLASS_SAFE],
            default="",
        ),
        index=construct_id.index,
    )


def drop_wells(df: pd.DataFrame, wells: list[str]) -> pd.DataFrame:
    """Remove individual wells before anything reads them (contamination, pipetting)."""
    wells = [w.strip().upper() for w in wells]
    if not wells:
        return df
    unknown = sorted(set(wells) - set(df["well"]))
    if unknown:
        print(f"  WARNING: --drop-wells {unknown} not on the plate", file=sys.stderr)
    hit = df["well"].isin(wells)
    gone = sorted(df.loc[hit, "well"].unique(), key=lambda w: (w[0], int(w[1:])))
    print(f"  dropped well(s): {len(gone)} removed ({gone})")
    return df[~hit].copy()


def report_blank_quality(df: pd.DataFrame) -> None:
    """Flag blank growth for review. An elevated blank mean is subtracted from its arm
    and therefore lowers OD600_corr; this warning does not drop wells automatically."""
    blanks = df[df["sample_type"] == "blank"]
    if blanks.empty:
        return
    srt = blanks.sort_values("time_s").groupby("well")["OD600"]
    final, first = srt.last().rename("final_OD"), srt.first().rename("t0_OD")
    med = float(final.median())
    print(f"  blank wells kept: {len(final)}, median final OD = {med:.4f}")

    # Two independent checks. The relative one catches a single dirty well among clean
    # ones; it goes blind when every blank is contaminated, because the median moves with
    # them. The growth check does not care what the other blanks did -- media alone cannot
    # gain OD over its own t0.
    grew = final - first
    bad = sorted(set(final[final > BLANK_OUTLIER_FACTOR * med].index)
                 | set(grew[grew > BLANK_GROWTH_TOL].index))
    if bad:
        print(f"  WARNING: {len(bad)}/{len(final)} blank well(s) look CONTAMINATED "
              f"(>{BLANK_OUTLIER_FACTOR}x the blank median, or gained >"
              f"{BLANK_GROWTH_TOL} OD over their own t0):", file=sys.stderr)
        for w in bad:
            print(f"           {w}: {first[w]:.4f} -> {final[w]:.4f} (+{grew[w]:.4f})",
                  file=sys.stderr)


def coverage_report(df: pd.DataFrame, dropped: list[str]) -> None:
    """Which plate-map wells have no data, and per-group replicate counts."""
    dropped = {w.strip().upper() for w in dropped}
    expected = {f"{row}{col}" for row in ROW_MAP for col in COL_CONSTRUCT} - dropped
    seen = set(df["well"])
    missing = sorted(expected - seen, key=lambda w: (w[0], int(w[1:])))
    excl = f" ({len(dropped)} dropped)" if dropped else ""
    print(f"  wells parsed : {len(seen)} / {len(expected)} in plate map{excl}")
    if missing:
        print(f"  wells MISSING: {missing}")

    n_rep = (df.groupby(["construct_id", "trial", "treatment"])["well"].nunique()
             .rename("n_wells").reset_index())
    odd = n_rep[n_rep["n_wells"] != N_REPLICATE_WELLS]
    if not odd.empty:
        print(f"  NOTE: groups without exactly {N_REPLICATE_WELLS} replicate wells:")
        print(odd.to_string(index=False))

    con = df[df["sample_type"] == "construct"]
    counts = con.groupby("construct_class")["construct_id"].nunique()
    print("  constructs by predicted group: "
          + ", ".join(f"{k} = {int(v)}" for k, v in counts.items()))
    print("  trials (colonies): "
          + ", ".join(f"{int(t)} = rows {''.join(sorted(g['row_letter'].unique()))}"
                      for t, g in df.groupby("trial")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--od", type=Path, default=DEFAULT_OD,
                    help="plate-reader wide CSV. One file only: `trial` is read from the "
                         "plate ROW, not from a flag, so two files would collide")
    ap.add_argument("--drop-wells", nargs="*", default=[], metavar="WELL",
                    help="individual wells to discard entirely, e.g. --drop-wells C5 G5")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--prefix", default="rfd3_monoculture_od")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.od}")
    df = annotate_plate_map(parse_plate_csv(args.od, time_idx=True))
    df = drop_wells(df, args.drop_wells)
    coverage_report(df, args.drop_wells)
    report_blank_quality(df)
    df = blank_correct(df, keys=BLANK_KEYS)

    # Identify a well within this dataset by trial + well. The identifier repeats across
    # timepoints and can collide across datasets; combined analyses must also key on dataset.
    # plot_monoculture_three_datasets.py includes dataset in its per-well AUC grouping.
    df["well_uid"] = "t" + df["trial"].astype(str) + "_" + df["well"]

    col_order = [
        "trial", "well_uid", "source_file", "well", "row_letter", "col_num",
        "construct_id", "construct_class", "sample_type", "treatment", "replicate",
        "time_idx", "time_s", "time_h", "temp_C",
        "OD600", "OD600_blank", "OD600_corr", "ln_OD600_corr", "OD600_corr_norm_t0",
    ]
    tidy = df[col_order].sort_values(
        ["trial", "construct_class", "construct_id", "treatment", "replicate", "time_s"]
    ).reset_index(drop=True)

    tidy_path = args.outdir / f"{args.prefix}_tidy.csv"
    summ_path = args.outdir / f"{args.prefix}_well_summary.csv"
    tidy.to_csv(tidy_path, index=False)
    well_summary(tidy, SUMMARY_META_COLS).to_csv(summ_path, index=False)

    print(f"wrote {tidy_path}  ({len(tidy):,} rows x {tidy.shape[1]} cols)")
    print(f"wrote {summ_path}")


if __name__ == "__main__":
    main()
