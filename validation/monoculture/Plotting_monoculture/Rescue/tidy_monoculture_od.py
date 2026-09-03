#!/usr/bin/env python3
"""
Tidy monoculture OD600 growth-curve data for the MPNN RESCUE plate.

Rescue variant of ../tidy_monoculture_od.py. Two differences, both deliberate:

  * NO DESeq2 join. The Rescue_* variants were never in the NGS pool, so there is no
    log2FoldChange for them. Rather than emit a column that is NaN for 10 of the 12
    constructs, the NGS join is dropped entirely -- the comparison this plate is for is
    parent-vs-rescued GROWTH, not growth-vs-NGS. (The two parents T01A1011 / T01A1470 do
    have 7k DESeq2 rows if that is ever wanted; join them back downstream.)
    Consequence: the output does NOT carry the NGS_* columns, so it is NOT readable by
    ../plot_monoculture_growth.py or ../plot_monoculture_combined.py. Use
    plot_monoculture_rescue.py in this directory.
  * `mpnn_variant_id` + `mpnn_temperature` columns, filled from the hand-maintained
    RESCUE_VARIANT map below (see the note there -- the plate export does not carry it).
  * A `construct_class` column replaces the NGS call as the thing figures colour by:
    "Parent (toxic)" for the two experimentally-toxic parents, "Rescued variant" for
    their SolubleMPNN children, "control" for GFP and the media blank.

The plate keeps the same two-block layout as the metagenomic plates: the left block
(cols 1-6) is the T01A1011 family, the right block (cols 7-12) is the T01A1470 family,
and each block is M1 (uninduced) | M2 (induced) triplicates.

Input  : plate-reader wide export(s) -- one row per timepoint, one column per well
         ("Time [s]", "Temp. [degC]", A1, A2, ... H12)
Output : rescue_monoculture_od_tidy.csv         -- one row per (well, timepoint)
         rescue_monoculture_od_well_summary.csv -- one row per well (growth metrics)

Plate layout (96-well, two 6-column blocks; each block is M1 | M2 triplicates):
              cols 1-3 (M1)   cols 4-6 (M2)   |   cols 7-9 (M1)   cols 10-12 (M2)
    row A     Rescue_1011_1                   |   Rescue_1470_1
    row B     Rescue_1011_2                   |   Rescue_1470_2
    row C     Rescue_1011_3                   |   Rescue_1470_3
    row D     Rescue_1011_4                   |   Rescue_1470_4
    row E     Rescue_1011_5                   |   Rescue_1470_5
    row F     T01A1011  (parent)              |   T01A1470  (parent)
    row G     GFP       (positive control)    |   BLANK
    row H     BLANK                           |   BLANK

Row H is DROPPED by default (--drop-rows): every H well on rescue_trial_1.csv was
contaminated -- H3 reached OD 0.78 and H4-H6 sat at ~2x the clean blanks -- so the blank
mean is taken from the right-block G row (G7-G12) only. Pass `--drop-rows` with no
argument to keep the whole plate.

Usage:
    python tidy_monoculture_od.py
    python tidy_monoculture_od.py --od rescue_trial_1.csv --outdir .
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OD = HERE / "rescue_trial_1.csv"

# --- plate map -------------------------------------------------------------
# Row -> construct, per 6-column block. "BLANK" = media only, "GFP" = control.
LEFT_BLOCK = {
    "A": "Rescue_1011_1",
    "B": "Rescue_1011_2",
    "C": "Rescue_1011_3",
    "D": "Rescue_1011_4",
    "E": "Rescue_1011_5",
    "F": "T01A1011",
    "G": "GFP",
    "H": "BLANK",
}
RIGHT_BLOCK = {
    "A": "Rescue_1470_1",
    "B": "Rescue_1470_2",
    "C": "Rescue_1470_3",
    "D": "Rescue_1470_4",
    "E": "Rescue_1470_5",
    "F": "T01A1470",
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

# --- parent / rescued split ------------------------------------------------
# The two experimentally toxic BindCraft designs this plate tries to rescue. Everything
# matching RESCUE_RE is one of their SolubleMPNN children.
PARENT_IDS = ("T01A1011", "T01A1470")
RESCUE_PREFIX = "RESCUE_"
CLASS_PARENT = "Parent (toxic)"
CLASS_RESCUED = "Rescued variant"
CLASS_CONTROL = "control"
CLASS_ORDER = [CLASS_PARENT, CLASS_RESCUED, CLASS_CONTROL]

# Rescue family: a parent and the variants derived from it. `Rescue_1011_3` -> `T01A1011`,
# keyed on the numeric tail of the parent ID, so adding a third parent needs no new code.
FAMILY_OF_KEY = {re.search(r"(\d+)$", pid).group(1): pid for pid in PARENT_IDS}
FAMILY_CONTROL = "control"

# --- MPNN variant behind each rescued well ---------------------------------
# The plate map above records POSITION, not provenance: the plate export says which well a
# variant sat in, not which SolubleMPNN design went into it. This table supplies it.
#
# Source: the tested-variant list supplied by the experimenter (2026-08-21), cross-checked
# against the pipeline records:
#   * all 10 resolve to real points in the combined rescue UMAP cache
#     ($TOXFILTER_DATA/bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz)
#   * all 10 appear in the filtered candidate pools
#     ($TOXFILTER_DATA/bindcraft_rescue_mfix{,_T01A1011}/summary/rescue_candidates.csv),
#     i.e. every one is a genuine double-filter survivor.
# They do NOT fully agree with the "Rescue (8)" sheet of
# validation/monoculture/Sequence ordering planning.xlsx, which lists only 8 variants:
# T01A1011_t0p5_n000510 and T01A1470_t0p5_n000989 are in that sheet but were NOT tested,
# and 4 tested variants are absent from it. The sheet is an earlier draft; this table is
# the plate that was actually run.
#
# The well assignment below was CONFIRMED by the experimenter on 2026-08-21 (explicit
# well -> safe_name table, diffed against this dict: all 10 agree). It is not inferred
# from plate order -- do not "fix" it against the workbook sheet, which disagrees.
RESCUE_VARIANT: dict[str, str] = {
    "Rescue_1011_1": "T01A1011_t0p3_n000808",
    "Rescue_1011_2": "T01A1011_t0p7_n000319",
    "Rescue_1011_3": "T01A1011_t1p0_n000028",
    "Rescue_1011_4": "T01A1011_t0p5_n000784",
    "Rescue_1011_5": "T01A1011_t1p0_n000109",
    "Rescue_1470_1": "T01A1470_t0p5_n000351",
    "Rescue_1470_2": "T01A1470_t0p7_n000317",
    "Rescue_1470_3": "T01A1470_t0p7_n000196",
    "Rescue_1470_4": "T01A1470_t0p7_n000007",
    "Rescue_1470_5": "T01A1470_t1p0_n000311",
}
# safe_name -> MPNN temperature. `T01A1011_t0p7_n000319` -> 0.7
SAFE_NAME_RE = re.compile(r"^(T01A\d+)_t(\d)p(\d)_n(\d+)$")

# Plate rows discarded before blank correction. See the module docstring: every row-H well
# on the first rescue plate was contaminated, so it cannot be used as a blank OR as data.
DROP_ROWS = ["H"]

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
    long = long.rename(columns={time_col: "time_s", **({temp_col: "temp_C"} if temp_col else {})})
    if temp_col is None:
        long["temp_C"] = np.nan

    long["source_file"] = path.name
    long["time_s"] = pd.to_numeric(long["time_s"], errors="coerce")
    long["OD600"] = pd.to_numeric(long["OD600"], errors="coerce")
    long["time_h"] = long["time_s"] / 3600.0
    # Position of each timepoint in the read sequence. Plates read on different days land
    # on time_s values that differ by ~0.06 s, so time_s is NOT a safe key for joining one
    # plate's blanks onto another -- the index is.
    long["time_idx"] = long["time_s"].rank(method="dense").astype(int) - 1
    return long


def annotate_plate_map(df: pd.DataFrame) -> pd.DataFrame:
    """Attach construct / treatment / replicate / class from the hard-coded plate map."""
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
    df["construct_class"] = classify_construct(df["construct_id"], df["sample_type"])
    df["family"] = [
        FAMILY_CONTROL if cls == CLASS_CONTROL else family_of(cid)
        for cid, cls in zip(df["construct_id"], df["construct_class"])
    ]
    # NaN for parents, controls, and any rescued variant not listed in RESCUE_TEMPERATURE
    df["mpnn_variant_id"] = df["construct_id"].map(RESCUE_VARIANT)
    df["mpnn_temperature"] = df["mpnn_variant_id"].map(temperature_of)

    unknown = sorted(set(df.loc[df["construct_class"] == "", "construct_id"]))
    if unknown:
        raise ValueError(
            f"construct(s) {unknown} are neither a known parent {list(PARENT_IDS)} nor a "
            f"Rescue_* variant -- add them to PARENT_IDS or fix the plate map")
    orphan = sorted(set(df.loc[df["family"].isna(), "construct_id"]))
    if orphan:
        raise ValueError(
            f"construct(s) {orphan} do not map to a parent family {sorted(FAMILY_OF_KEY)} "
            f"-- expected an ID of the form Rescue_<parent key>_<n>")
    return df


def classify_construct(construct_id: pd.Series, sample_type: pd.Series) -> pd.Series:
    """Parent / Rescued / control. Empty string for anything the plate map misses."""
    return pd.Series(
        np.select(
            [
                sample_type != "construct",
                construct_id.isin(PARENT_IDS),
                construct_id.str.upper().str.startswith(RESCUE_PREFIX),
            ],
            [CLASS_CONTROL, CLASS_PARENT, CLASS_RESCUED],
            default="",
        ),
        index=construct_id.index,
    )


def temperature_of(safe_name) -> float | None:
    """`T01A1011_t0p7_n000319` -> 0.7. None for anything unmapped."""
    if not isinstance(safe_name, str):
        return None
    m = SAFE_NAME_RE.match(safe_name)
    if not m:
        raise ValueError(f"{safe_name!r} is not a rescue safe_name "
                         f"(expected e.g. T01A1011_t0p7_n000319)")
    return float(f"{m.group(2)}.{m.group(3)}")


def family_of(construct_id: str) -> str | None:
    """`T01A1011` -> `T01A1011`; `Rescue_1011_3` -> `T01A1011`; unknown -> None."""
    if construct_id in PARENT_IDS:
        return construct_id
    parts = construct_id.split("_")
    return FAMILY_OF_KEY.get(parts[1]) if len(parts) > 1 else None


def drop_rows(df: pd.DataFrame, rows: list[str], wells: list[str]) -> pd.DataFrame:
    """Remove whole plate rows and/or individual wells before anything reads them.

    Both are for contamination: a row when a whole strip is gone (trial 1's row H), single
    wells when the damage is scattered (trial 2's G7-G12 blanks).
    """
    rows = [r.strip().upper() for r in rows]
    wells = [w.strip().upper() for w in wells]
    if not rows and not wells:
        print("  --drop-rows/--drop-wells: nothing dropped, using the whole plate")
        return df
    unknown = sorted(set(wells) - set(df["well"]))
    if unknown:
        print(f"  WARNING: --drop-wells {unknown} not on the plate", file=sys.stderr)
    hit = df["row_letter"].isin(rows) | df["well"].isin(wells)
    gone = sorted(df.loc[hit, "well"].unique(), key=lambda w: (w[0], int(w[1:])))
    print(f"  dropped row(s) {rows} + well(s) {wells}: {len(gone)} wells removed ({gone})")
    return df[~hit].copy()


def donor_blanks(path: Path, rows: list[str], wells: list[str]) -> pd.Series:
    """Per (treatment, timepoint index) mean blank OD taken from ANOTHER plate.

    For a plate whose own blanks are unusable. The donor is parsed through the identical
    map + drop path, so its contaminated wells are excluded the same way. Joining on
    time_idx rather than time_s is deliberate (see parse_plate_csv).
    """
    print(f"  blank donor: {path}")
    d = annotate_plate_map(parse_plate_csv(path))
    d = drop_rows(d, rows, wells)
    b = d[d["sample_type"] == "blank"]
    if b.empty:
        sys.exit(f"blank donor {path} has no surviving blank wells")
    per = b.groupby(["treatment", "time_idx"])["OD600"].mean().rename("OD600_blank")
    n = b.groupby("treatment")["well"].nunique().to_dict()
    print(f"  donor blank wells per treatment: {n}")
    return per


def report_blank_quality(df: pd.DataFrame) -> None:
    """Flag any surviving blank well that grew -- a contaminated blank inflates every
    OD600_corr in its arm, silently, and no downstream plot would show it."""
    blanks = df[df["sample_type"] == "blank"]
    if blanks.empty:
        return
    srt = blanks.sort_values("time_s").groupby(["source_file", "well"])["OD600"]
    final, first = srt.last().rename("final_OD"), srt.first().rename("t0_OD")
    med = float(final.median())
    print(f"  blank wells kept: {len(final)}, median final OD = {med:.4f}")

    # Two independent checks. The relative one catches a single dirty well among clean
    # ones; it goes BLIND when every blank is contaminated, because the median moves with
    # them (trial 2: median 0.66, so nothing is 3x it). The growth check does not care
    # what the other blanks did -- media alone cannot gain OD over its own t0.
    grew = (final - first)
    bad = sorted(set(final[final > BLANK_OUTLIER_FACTOR * med].index)
                 | set(grew[grew > BLANK_GROWTH_TOL].index))
    if bad:
        print(f"  WARNING: {len(bad)}/{len(final)} blank well(s) look CONTAMINATED "
              f"(>{BLANK_OUTLIER_FACTOR}x the blank median, or gained >"
              f"{BLANK_GROWTH_TOL} OD over their own t0):", file=sys.stderr)
        for k in bad[:12]:
            print(f"           {k[1]}: {first[k]:.4f} -> {final[k]:.4f} "
                  f"(+{grew[k]:.4f})", file=sys.stderr)
        if len(bad) > 12:
            print(f"           ... and {len(bad) - 12} more", file=sys.stderr)
        if len(bad) == len(final):
            print("           EVERY blank well on this plate grew -- there is no usable "
                  "media baseline here. Use --blank-from to borrow one.", file=sys.stderr)


def blank_correct(df: pd.DataFrame, donor: pd.Series | None = None) -> pd.DataFrame:
    """Subtract the mean blank-well OD at each (file, treatment, timepoint).

    `donor` (from donor_blanks) overrides this plate's own blanks entirely and is joined on
    (treatment, time_idx). Use it only when this plate has no usable blank of its own -- it
    imports another plate's media baseline, so OD600_corr is no longer internally sourced.
    """
    if donor is not None:
        df = df.merge(donor, on=["treatment", "time_idx"], how="left")
        missing = int(df["OD600_blank"].isna().sum())
        if missing:
            sys.exit(f"blank donor covers only part of this plate ({missing} rows "
                     f"unmatched) -- the two plates have different timepoint counts")
        print("  blank correction: DONOR plate (this plate's own blanks not used)")
        return _finish_correction(df)

    blanks = df[df["sample_type"] == "blank"]
    if blanks.empty:
        print("  WARNING: no blank wells found -- OD600_corr == OD600", file=sys.stderr)
        df["OD600_blank"] = 0.0
    else:
        per_trt = (
            blanks.groupby(["source_file", "treatment", "time_s"])["OD600"]
            .mean()
            .rename("OD600_blank")
        )
        df = df.merge(per_trt, on=["source_file", "treatment", "time_s"], how="left")
        # fall back to the pooled blank if a treatment block has no blank wells
        pooled = blanks.groupby(["source_file", "time_s"])["OD600"].mean().rename("_pooled")
        df = df.merge(pooled, on=["source_file", "time_s"], how="left")
        missing = df["OD600_blank"].isna()
        if missing.any():
            trts = sorted(df.loc[missing, "treatment"].unique())
            print(f"  WARNING: no blanks for treatment(s) {trts}; using pooled blank",
                  file=sys.stderr)
            df.loc[missing, "OD600_blank"] = df.loc[missing, "_pooled"]
        df = df.drop(columns="_pooled")

    return _finish_correction(df)


def _finish_correction(df: pd.DataFrame) -> pd.DataFrame:
    df["OD600_corr"] = df["OD600"] - df["OD600_blank"]
    df["ln_OD600_corr"] = np.log(df["OD600_corr"].clip(lower=LOG_FLOOR))

    # per-well fold change over its own t0 (curve-shape comparisons)
    t0 = (
        df.sort_values("time_s")
        .groupby(["source_file", "well"])["OD600_corr"]
        .transform("first")
    )
    df["OD600_corr_norm_t0"] = df["OD600_corr"] / t0.replace(0, np.nan)
    return df


def well_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-well growth metrics for parent-vs-rescued comparisons."""
    meta_cols = [
        "trial", "well_uid",
        "source_file", "well", "row_letter", "col_num", "block", "construct_id",
        "construct_class", "family", "mpnn_variant_id", "mpnn_temperature",
        "sample_type", "treatment", "replicate",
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
    dropped = [r.strip().upper() for r in dropped]
    expected = {
        f"{row}{col}"
        for col, (blk, _) in COL_MAP.items()
        for row in (LEFT_BLOCK if blk == "left" else RIGHT_BLOCK)
        if row not in dropped
    }
    seen = set(df["well"])
    missing = sorted(expected - seen, key=lambda w: (w[0], int(w[1:])))
    excl = f" (rows {dropped} excluded)" if dropped else ""
    print(f"  wells parsed : {len(seen)} / {len(expected)} in plate map{excl}")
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

    con = df[df["sample_type"] == "construct"]
    counts = con.groupby("construct_class")["construct_id"].nunique()
    print("  constructs by class: "
          + ", ".join(f"{k} = {int(v)}" for k, v in counts.items()))
    fam = con.groupby("family")["construct_id"].nunique()
    print("  constructs by family: "
          + ", ".join(f"{k} = {int(v)}" for k, v in fam.items()))

    resc = con[con["construct_class"] == CLASS_RESCUED]
    missing = sorted(resc.loc[resc["mpnn_temperature"].isna(), "construct_id"].unique())
    n_res = resc["construct_id"].nunique()
    if not RESCUE_VARIANT:
        print(f"  MPNN temperature: RESCUE_VARIANT is empty -- all {n_res} rescued "
              f"variants unmapped, the temperature figure will be skipped", file=sys.stderr)
    elif missing:
        print(f"  WARNING: no MPNN temperature for {missing} -- they will be left out of "
              f"the temperature figure", file=sys.stderr)
    else:
        temps = (resc.groupby("mpnn_temperature")["construct_id"].nunique()
                 .sort_index())
        print("  rescued variants by MPNN temperature: "
              + ", ".join(f"T={k:g} = {int(v)}" for k, v in temps.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--od", nargs="+", type=Path, default=[DEFAULT_OD],
                    help="plate-reader wide CSV(s)")
    ap.add_argument("--drop-rows", nargs="*", default=DROP_ROWS, metavar="ROW",
                    help="plate row letters to discard entirely (contaminated wells); "
                         "default H. Pass a bare --drop-rows to keep the whole plate")
    ap.add_argument("--drop-wells", nargs="*", default=[], metavar="WELL",
                    help="individual wells to discard entirely, e.g. --drop-wells G7 G8. "
                         "Composes with --drop-rows; use it when contamination is "
                         "scattered rather than a whole strip")
    ap.add_argument("--blank-from", type=Path, default=None, metavar="CSV",
                    help="take the media blank from ANOTHER plate CSV instead of this "
                         "one's own blank wells (for a plate whose blanks are "
                         "contaminated). The donor is parsed through the same plate map "
                         "but with its OWN drop rules -- see --blank-from-drop-rows / "
                         "--blank-from-drop-wells. The recipient's --drop-rows/"
                         "--drop-wells name wells contaminated on THIS plate, which on "
                         "the donor are usually the good blanks, so they are NOT reused")
    ap.add_argument("--blank-from-drop-rows", nargs="*", default=DROP_ROWS, metavar="ROW",
                    help=f"rows to discard from the --blank-from donor plate "
                         f"(default {DROP_ROWS}, the contaminated row on trial 1)")
    ap.add_argument("--blank-from-drop-wells", nargs="*", default=[], metavar="WELL",
                    help="wells to discard from the --blank-from donor plate")
    ap.add_argument("--trial", type=int, default=1,
                    help="trial number stamped into the output, so per-trial tables can "
                         "be concatenated without well IDs colliding (default 1)")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--prefix", default="rescue_monoculture_od")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    frames = []
    for p in args.od:
        print(f"reading {p}")
        frames.append(parse_plate_csv(p))
    df = pd.concat(frames, ignore_index=True)

    df = annotate_plate_map(df)
    df = drop_rows(df, args.drop_rows, args.drop_wells)
    coverage_report(df, args.drop_rows)
    report_blank_quality(df)
    donor = (donor_blanks(args.blank_from, args.blank_from_drop_rows,
                          args.blank_from_drop_wells)
             if args.blank_from else None)
    df = blank_correct(df, donor)

    # Well IDs repeat across plates (every plate has an A1), so `well` alone is not a
    # unique key once trials are concatenated. well_uid is.
    df["trial"] = args.trial
    df["well_uid"] = f"t{args.trial}_" + df["well"]

    col_order = [
        "trial", "well_uid",
        "source_file", "well", "row_letter", "col_num", "block",
        "construct_id", "construct_class", "family", "mpnn_variant_id",
        "mpnn_temperature", "sample_type", "treatment", "replicate",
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
