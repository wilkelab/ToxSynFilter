#!/usr/bin/env python3
"""
Tidy monoculture OD600 growth-curve data for the RFdiffusion3 (RFD3) double-filter plate.

RFD3 variant of ../tidy_monoculture_od.py. Three differences, all deliberate:

  * TRANSPOSED plate map. The metagenomic and Rescue plates put one construct per ROW and
    split M1 | M2 by column block. This plate is the other way round: one construct per
    COLUMN, and the four ROW PAIRS are (colony x induction). Nothing in the row-block
    scripts can be reused for the map, so it is written out fresh below.
  * NO DESeq2 join. The RFD3 designs were never in the NGS pool, so there is no
    log2FoldChange for any of them -- every NGS_* column would be NaN. The comparison
    this plate is for is predicted-toxic vs predicted-nontoxic GROWTH, not growth-vs-NGS.
    Consequence: the output does NOT carry the NGS_* columns, so it is NOT readable by
    ../plot_monoculture_growth.py or ../plot_monoculture_combined.py. Use
    plot_monoculture_rfd3.py in this directory.
  * A `construct_class` column replaces the NGS call as the thing figures colour by, read
    straight off the plate label: "Toxic" for Tox_*, "Nontoxic and natural" for Safe_*,
    "control" for GFP and the media blank.

    IMPORTANT -- what that class is and is not. It is the double-filter PREDICTION on an
    RFD3 design (ToxFilter for the toxicity axis, NatFilter for the naturalness axis --
    hence "and natural" on the Safe group, which the toxicity head alone cannot say);
    growth on this plate is the OUTCOME being tested against it. It is not a measured
    depletion label and must never be plotted as one -- figures label the legend
    "Predicted groups" for exactly that reason. And per the assay note in CLAUDE.md the
    comparison is asymmetric: a Tox_ construct that crushes growth after induction
    confirms an induction-dependent host-fitness burden, but a Safe_ construct that grows
    normally only means no burden was detected -- it says nothing about whether the
    protein was expressed, folded or functional.

`trial` here means COLONY, not a repeated experiment: rows A-D and rows E-H are two
colonies of the same 12 constructs, picked separately but grown side by side in the same
wells of the same plate in the same run. Pooling them therefore carries between-colony
variance but NO between-run or between-day variance. The user asked for them to be
labelled as trials 1 and 2, so that is what the column is called; this note is the caveat
that goes with it.

Input  : plate-reader wide export -- one row per timepoint, one column per well
         ("Time [s]", "Temp. [degC]", A1, A2, ... H12)
Output : rfd3_monoculture_od_tidy.csv         -- one row per (well, timepoint)
         rfd3_monoculture_od_well_summary.csv -- one row per well (growth metrics)

Plate layout (96-well; construct by COLUMN, colony x induction by ROW PAIR):

              col 1-5        col 6-10       col 11   col 12
    row A     Tox_1..Tox_5   Safe_1..Safe_5   GFP     BLANK   | M1 uninduced, colony 1
    row B          "               "           "       "      | M1 uninduced, colony 1
    row C          "               "           "       "      | M2 induced,   colony 1
    row D          "               "           "       "      | M2 induced,   colony 1
    row E          "               "           "       "      | M1 uninduced, colony 2
    row F          "               "           "       "      | M1 uninduced, colony 2
    row G          "               "           "       "      | M2 induced,   colony 2
    row H          "               "           "       "      | M2 induced,   colony 2

so each (trial, treatment, construct) cell has n=2 technical wells (the two rows of its
pair), and n=4 once the two trials are pooled.

Usage:
    python tidy_monoculture_od.py
    python tidy_monoculture_od.py --od "rfd3 trial 1 and 2.csv" --outdir .
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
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
N_REPLICATE_WELLS = 2  # per (trial, treatment, construct); see the docstring

# --- predicted-group split -------------------------------------------------
# Read off the plate label, which records the double-filter call. See the docstring for
# why the Safe group is named "Nontoxic and natural" and why figures call the legend
# "Predicted groups" rather than stating these as measurements.
TOXIC_PREFIX = "TOX_"
SAFE_PREFIX = "SAFE_"
CLASS_TOXIC = "Toxic"
CLASS_SAFE = "Nontoxic and natural"
CLASS_CONTROL = "control"
CLASS_ORDER = [CLASS_TOXIC, CLASS_SAFE, CLASS_CONTROL]

WELL_RE = re.compile(r"^([A-H])(\d{1,2})$")
LOG_FLOOR = 1e-3  # OD floor before log, so blank-corrected <=0 does not blow up
MU_WINDOW = 5     # points per rolling ln(OD) slope fit (5 x 15 min = 1 h)
BLANK_OUTLIER_FACTOR = 3.0  # flag a blank well whose final OD exceeds N x the median
BLANK_GROWTH_TOL = 0.10     # flag a blank well that gains more than this OD over its own t0


def parse_plate_csv(path: Path) -> pd.DataFrame:
    """Wide plate-reader export -> long (well, timepoint) frame."""
    wide = pd.read_csv(path, encoding="utf-8-sig")
    time_col = next(c for c in wide.columns if c.lower().startswith("time"))
    temp_col = next((c for c in wide.columns if c.lower().startswith("temp")), None)

    well_cols = [c for c in wide.columns if WELL_RE.match(str(c).strip())]
    ignored = [c for c in wide.columns if c not in well_cols + [time_col, temp_col]]
    if ignored:
        print(f"  note: ignoring non-well columns {ignored}", file=sys.stderr)
    if not well_cols:
        raise ValueError(f"no well columns (A1..H12) found in {path}")

    keep = [time_col] + ([temp_col] if temp_col else []) + well_cols
    long = wide[keep].melt(
        id_vars=[time_col] + ([temp_col] if temp_col else []),
        var_name="well",
        value_name="OD600",
    )
    long = long.rename(columns={time_col: "time_s",
                                **({temp_col: "temp_C"} if temp_col else {})})
    if temp_col is None:
        long["temp_C"] = np.nan

    long["source_file"] = path.name
    long["time_s"] = pd.to_numeric(long["time_s"], errors="coerce")
    long["OD600"] = pd.to_numeric(long["OD600"], errors="coerce")
    long["time_h"] = long["time_s"] / 3600.0
    # Position of each timepoint in the read sequence, kept for parity with the Rescue
    # tidy script: time_s values drift by fractions of a second between plates, so the
    # index is the safe key if this table is ever joined to another run's.
    long["time_idx"] = long["time_s"].rank(method="dense").astype(int) - 1
    return long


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


def blank_correct(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract the mean blank-well OD at each (trial, treatment, timepoint).

    Per (trial, treatment) rather than per plate: each of the four row pairs has its own
    two col-12 blanks, so every arm gets the media baseline read alongside it.
    """
    blanks = df[df["sample_type"] == "blank"]
    if blanks.empty:
        print("  WARNING: no blank wells found -- OD600_corr == OD600", file=sys.stderr)
        df["OD600_blank"] = 0.0
    else:
        per_arm = (
            blanks.groupby(["source_file", "trial", "treatment", "time_s"])["OD600"]
            .mean().rename("OD600_blank")
        )
        df = df.merge(per_arm, on=["source_file", "trial", "treatment", "time_s"],
                      how="left")
        # fall back to the pooled blank if an arm lost all of its blank wells
        pooled = blanks.groupby(["source_file", "time_s"])["OD600"].mean().rename("_pooled")
        df = df.merge(pooled, on=["source_file", "time_s"], how="left")
        missing = df["OD600_blank"].isna()
        if missing.any():
            arms = sorted(set(zip(df.loc[missing, "trial"], df.loc[missing, "treatment"])))
            print(f"  WARNING: no blanks for arm(s) {arms}; using the pooled blank",
                  file=sys.stderr)
            df.loc[missing, "OD600_blank"] = df.loc[missing, "_pooled"]
        df = df.drop(columns="_pooled")

    df["OD600_corr"] = df["OD600"] - df["OD600_blank"]
    df["ln_OD600_corr"] = np.log(df["OD600_corr"].clip(lower=LOG_FLOOR))

    # per-well fold change over its own t0 (curve-shape comparisons)
    t0 = (df.sort_values("time_s").groupby(["source_file", "well"])["OD600_corr"]
          .transform("first"))
    df["OD600_corr_norm_t0"] = df["OD600_corr"] / t0.replace(0, np.nan)
    return df


def well_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-well growth metrics for predicted-toxic vs predicted-nontoxic comparisons."""
    meta_cols = [
        "trial", "well_uid", "source_file", "well", "row_letter", "col_num",
        "construct_id", "construct_class", "sample_type", "treatment", "replicate",
    ]
    rows = []
    for _, g in df.sort_values("time_s").groupby(["source_file", "well"], sort=False):
        t = g["time_h"].to_numpy()
        od = g["OD600_corr"].to_numpy()
        ln = g["ln_OD600_corr"].to_numpy()

        mu, t_mu = np.nan, np.nan
        if len(t) >= MU_WINDOW:
            slopes = np.array([
                np.polyfit(t[i:i + MU_WINDOW], ln[i:i + MU_WINDOW], 1)[0]
                for i in range(len(t) - MU_WINDOW + 1)
            ])
            j = int(np.nanargmax(slopes))
            mu = float(slopes[j])
            t_mu = float(t[j + MU_WINDOW // 2])

        rows.append({
            **{c: g.iloc[0][c] for c in meta_cols},
            "n_timepoints": len(t),
            "t_max_h": float(t.max()),
            "OD600_corr_t0": float(od[0]),
            "OD600_corr_final": float(od[-1]),
            "OD600_corr_max": float(np.nanmax(od)),
            "auc_OD_h": float(np.trapezoid(od, t)) if len(t) > 1 else np.nan,
            "mu_max_per_h": mu,
            "t_at_mu_max_h": t_mu,
            "doubling_time_h": float(np.log(2) / mu) if mu and mu > 0 else np.nan,
        })
    return pd.DataFrame(rows)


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
    df = annotate_plate_map(parse_plate_csv(args.od))
    df = drop_wells(df, args.drop_wells)
    coverage_report(df, args.drop_wells)
    report_blank_quality(df)
    df = blank_correct(df)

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
    well_summary(tidy).to_csv(summ_path, index=False)

    print(f"wrote {tidy_path}  ({len(tidy):,} rows x {tidy.shape[1]} cols)")
    print(f"wrote {summ_path}")


if __name__ == "__main__":
    main()
