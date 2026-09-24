#!/usr/bin/env python3
"""Plate-reader parsing, blank correction and per-well metrics shared by the
three tidy_monoculture_od.py scripts (this directory, RFD3/, Rescue/).

Only the plate-independent half lives here. Each tidy script keeps its own plate
map, annotate_plate_map, coverage_report and main; the subdirectory scripts also
keep their own drop-well and blank-quality reporting, which are not identical.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WELL_RE = re.compile(r"^([A-H])(\d{1,2})$")
LOG_FLOOR = 1e-3  # OD floor before log, so blank-corrected <=0 does not blow up
MU_WINDOW = 5     # points per rolling ln(OD) slope fit (5 x 15 min = 1 h)
BLANK_OUTLIER_FACTOR = 3.0  # flag a blank well whose final OD exceeds N x the median
BLANK_GROWTH_TOL = 0.10     # flag a blank well that gains more than this OD over its own t0


def parse_plate_csv(path: Path, time_idx: bool = False) -> pd.DataFrame:
    """Wide plate-reader export -> long (well, timepoint) frame.

    time_idx adds each timepoint's position in the read sequence: time_s values
    drift by fractions of a second between plates, so the index is the safe key
    when a table may be joined to another run's.
    """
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
    if time_idx:
        long["time_idx"] = long["time_s"].rank(method="dense").astype(int) - 1
    return long


def blank_correct(df: pd.DataFrame,
                  keys: tuple[str, ...] = ("source_file", "treatment", "time_s")
                  ) -> pd.DataFrame:
    """Subtract the mean blank-well OD within each `keys` group.

    Every plate is corrected by ITS OWN blanks; the only fallback is the plate's
    pooled blank, used when a group has no blank wells of its own.
    """
    blanks = df[df["sample_type"] == "blank"]
    if blanks.empty:
        print("  WARNING: no blank wells found -- OD600_corr == OD600", file=sys.stderr)
        df["OD600_blank"] = 0.0
    else:
        keys = list(keys)
        per_arm = (
            blanks.groupby(keys)["OD600"]
            .mean()
            .rename("OD600_blank")
        )
        df = df.merge(per_arm, on=keys, how="left")
        # fall back to the pooled blank if an arm has no blank wells
        pooled = blanks.groupby(["source_file", "time_s"])["OD600"].mean().rename("_pooled")
        df = df.merge(pooled, on=["source_file", "time_s"], how="left")
        missing = df["OD600_blank"].isna()
        if missing.any():
            arm_cols = [k for k in keys if k not in ("source_file", "time_s")]
            arms = sorted(set(df.loc[missing, arm_cols]
                              .itertuples(index=False, name=None)))
            print(f"  WARNING: no blanks for {'/'.join(arm_cols)} {arms}; "
                  f"using the pooled blank", file=sys.stderr)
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


def well_summary(df: pd.DataFrame, meta_cols: list[str]) -> pd.DataFrame:
    """Per-well growth metrics. meta_cols are copied from each well's first row."""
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
