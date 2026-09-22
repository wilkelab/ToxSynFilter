#!/usr/bin/env python3
"""
Tidy monoculture OD600 growth-curve data and join NGS DESeq2 log2FoldChange.

The plate mixes both NGS libraries -- the left block is metagenomic (30k library)
and the right block is BindCraft (7k library) -- so stats are pulled from BOTH
DESeq2 tables and stacked into one ID -> stats lookup before the join.

Input  : plate-reader wide export(s) -- one row per timepoint, one column per well
         ("Time [s]", "Temp. [degC]", A1, A2, ... H12)
Default input: metagenomic_first_try.csv.
Output : <prefix>trial2_tidy.csv         -- one row per (well, timepoint)
         <prefix>trial2_well_summary.csv -- one row per well (growth metrics)
The default prefix is monoculture_od, giving monoculture_odtrial2_*.csv. The trial2
suffix is a legacy filename convention; it does not select a plate map or input trial.

Current fixed plate map (eight metagenomic constructs, two BindCraft, GFP and blanks):
              cols 1-3 (M1), 4-6 (M2)       |   cols 7-9 (M1), 10-12 (M2)
    row A     KLV09598.1_1                   |   T08A0122
    row B     EOJ97614.1_1                   |   T04A0949
    row C     EOJ57585.1_1                   |   GFP
    row D     AUJI01000018.16164061954_4      |   BLANK
    row E     KMV15954.1_8                   |   BLANK
    row F     BAE46251.1_8                   |   BLANK
    row G     EGG92674.1                     |   BLANK
    row H     KMK52890.1                     |   BLANK

Changing --od or --prefix does not change this map. This is not a regeneration recipe
for the 13-construct BindCraft plate in Figure 1c; use that plate's matched tidy inputs.

Usage:
    python tidy_monoculture_od.py
    python tidy_monoculture_od.py --od metagenomic_first_try.csv --outdir /tmp/metagenomic_tidy
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OD = HERE / "metagenomic_first_try.csv"
_DATA = HERE.parents[2] / "data"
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

WELL_RE = re.compile(r"^([A-H])(\d{1,2})$")
LOG_FLOOR = 1e-3  # OD floor before log, so blank-corrected <=0 does not blow up
MU_WINDOW = 5     # points per rolling ln(OD) slope fit (5 x 15 min = 1 h)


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
    return long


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


def blank_correct(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract the mean blank-well OD at each (file, treatment, timepoint)."""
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
        # stable sort floats the canonical library to the top, so keep='first' wins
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


def well_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-well growth metrics for scatter plots against NGS LFC."""
    meta_cols = [
        "source_file", "well", "row_letter", "col_num", "block", "construct_id",
        "sample_type", "treatment", "replicate", "NGS_source", "NGS_lfc", "NGS_lfcSE",
        "NGS_padj", "NGS_baseMean", "NGS_toxic_label",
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
    well_summary(tidy).to_csv(summ_path, index=False)

    print(f"wrote {tidy_path}  ({len(tidy):,} rows x {tidy.shape[1]} cols)")
    print(f"wrote {summ_path}")


if __name__ == "__main__":
    main()
