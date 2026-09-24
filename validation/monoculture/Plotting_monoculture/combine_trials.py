#!/usr/bin/env python3
"""Combine two blank-corrected monoculture tidy tables on a shared time grid.

Drops incorrect trial-1 samples specified in EXCLUDE_PER_TRIAL; these constructs
retain three wells from trial 2, while others have six. Adds well_uid and
replicate_uid because well names repeat across trials. Preserves each plate's
blank correction and applies no trial-offset correction; ratios should be
formed within trials before pooling. Writes monoculture_od_combined_tidy.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# trial number -> tidy CSV produced by tidy_monoculture_od.py
TRIALS = {
    1: "monoculture_od_tidy.csv",
    2: "monoculture_odtrial2_tidy.csv",
}

# Construct IDs to drop FROM A SPECIFIC TRIAL ONLY. These were the wrong samples in the
# first run; the trial-2 measurements of the same constructs are good and are kept.
EXCLUDE_PER_TRIAL = {
    1: ["T08A0122", "T04A0949"],
}

# columns that must describe the same thing in both files
KEY_COLS = ["construct_id", "sample_type", "treatment", "replicate", "time_h", "OD600"]
# per-construct annotations that must not disagree between trials
ANNOT_COLS = ["NGS_lfc", "NGS_padj", "NGS_baseMean", "NGS_toxic_label"]


def load_trial(path: Path, trial: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in KEY_COLS if c not in df.columns]
    if missing:
        sys.exit(f"{path.name}: missing required column(s) {missing}")
    df.insert(0, "trial", trial)
    return df


def validate(frames: dict[int, pd.DataFrame]) -> None:
    """Fail loudly on the things that would silently corrupt a vertical concat."""
    ref_trial, ref = next(iter(frames.items()))

    for t, df in frames.items():
        if list(df.columns) != list(ref.columns):
            only_a = sorted(set(ref.columns) - set(df.columns))
            only_b = sorted(set(df.columns) - set(ref.columns))
            sys.exit(f"trial {t}: column mismatch vs trial {ref_trial}; "
                     f"missing {only_a}, extra {only_b}")

    ref_n = ref["time_h"].nunique()
    for t, df in frames.items():
        if df["time_h"].nunique() != ref_n:
            sys.exit(f"trial {t}: {df['time_h'].nunique()} distinct timepoints vs "
                     f"{ref_n} in trial {ref_trial} -- cannot pool by reading index")

    # NGS annotations are a property of the construct, not the plate: they must agree
    for col in ANNOT_COLS:
        if col not in ref.columns:
            continue
        per_trial = {t: df.groupby("construct_id")[col].first() for t, df in frames.items()}
        base_t, base = next(iter(per_trial.items()))
        for t, s in per_trial.items():
            shared = base.index.intersection(s.index)
            if not np.allclose(base.loc[shared].astype(float),
                               s.loc[shared].astype(float), equal_nan=True):
                bad = shared[~np.isclose(base.loc[shared].astype(float),
                                         s.loc[shared].astype(float), equal_nan=True)]
                sys.exit(f"trial {t}: {col} disagrees with trial {base_t} for "
                         f"{list(bad)[:5]} -- the two tidy tables used different NGS data")


def align_timegrid(frames: dict[int, pd.DataFrame], max_drift_s: float) -> None:
    """Align readings by index across trials, rejecting drift above max_drift_s.

    Replaces timestamps with across-trial means so groupby pools nominally identical
    readings. Preserves original timestamps as time_s_raw and time_h_raw.
    """
    grids = {t: np.sort(df["time_h"].unique()) for t, df in frames.items()}
    stacked = np.vstack(list(grids.values()))          # (n_trials, n_reads)
    drift_s = (stacked.max(axis=0) - stacked.min(axis=0)) * 3600.0

    if drift_s.max() > max_drift_s:
        i = int(np.argmax(drift_s))
        sys.exit(f"reading {i}: trials disagree by {drift_s.max():.2f} s "
                 f"(> --max-drift {max_drift_s} s) -- these are not the same time grid")

    canonical = stacked.mean(axis=0)
    for t, df in frames.items():
        lut = pd.Series(canonical, index=grids[t])
        df["time_h_raw"] = df["time_h"]
        df["time_s_raw"] = df["time_s"]
        df["t_index"] = df["time_h"].map(pd.Series(np.arange(len(canonical)), index=grids[t]))
        df["time_h"] = df["time_h"].map(lut)
        df["time_s"] = df["time_h"] * 3600.0
        if df["time_h"].isna().any():
            sys.exit(f"trial {t}: failed to map {int(df['time_h'].isna().sum())} rows "
                     f"onto the canonical time grid")

    print(f"  aligned {len(canonical)} reading times across trials "
          f"(max drift {drift_s.max()*1000:.0f} ms; raw stamps kept as time_*_raw)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", type=Path, default=HERE)
    ap.add_argument("--out", type=Path, default=HERE / "monoculture_od_combined_tidy.csv")
    ap.add_argument("--max-drift", type=float, default=5.0, metavar="SEC",
                    help="largest allowed disagreement between trials at the same reading "
                         "index before refusing to pool them onto one time grid")
    args = ap.parse_args()

    frames = {}
    for trial, fname in TRIALS.items():
        path = args.indir / fname
        if not path.exists():
            sys.exit(f"missing {path}")
        frames[trial] = load_trial(path, trial)
        print(f"trial {trial}: {path.name}  {len(frames[trial]):,} rows, "
              f"{frames[trial]['construct_id'].nunique()} construct IDs")

    validate(frames)
    align_timegrid(frames, args.max_drift)

    # per-trial exclusions, applied before the concat so they cannot leak
    for trial, ids in EXCLUDE_PER_TRIAL.items():
        if trial not in frames:
            continue
        df = frames[trial]
        absent = sorted(set(ids) - set(df["construct_id"]))
        if absent:
            print(f"  WARNING: trial {trial} exclusion ID(s) not present: {absent}",
                  file=sys.stderr)
        hit = sorted(set(ids) & set(df["construct_id"]))
        n_rows = int(df["construct_id"].isin(ids).sum())
        frames[trial] = df[~df["construct_id"].isin(ids)]
        print(f"  trial {trial}: dropped {hit} ({n_rows:,} rows) -- wrong samples in "
              f"this run; their trial-2 data is retained")

    combined = pd.concat(frames.values(), ignore_index=True)

    # well IDs repeat across trials, so make the cross-trial identity explicit
    combined["well_uid"] = ("t" + combined["trial"].astype(str) + "_"
                            + combined["well"].astype(str))
    combined["replicate_uid"] = ("t" + combined["trial"].astype(str) + "r"
                                 + combined["replicate"].astype(str))

    cols = combined.columns.tolist()
    for c in ("well_uid", "replicate_uid"):
        cols.insert(cols.index("replicate") + 1, cols.pop(cols.index(c)))
    combined = combined[cols].sort_values(
        ["construct_id", "treatment", "trial", "replicate", "time_h"]).reset_index(drop=True)

    combined.to_csv(args.out, index=False)

    # ---- report replicate depth so reduced-n constructs are never silent ----
    con = combined[combined["sample_type"] == "construct"]
    depth = (con.groupby(["construct_id", "treatment"])["well_uid"].nunique()
             .groupby("construct_id").min())
    full = sorted(depth[depth == depth.max()].index)
    low = sorted(depth[depth < depth.max()].index)

    print(f"\nwrote {args.out}  ({len(combined):,} rows x {combined.shape[1]} cols)")
    print(f"  {len(full)} constructs @ n={int(depth.max())} replicates")
    if low:
        for cid in low:
            trials = sorted(int(t) for t in con.loc[con["construct_id"] == cid, "trial"].unique())
            print(f"  REDUCED n: {cid} @ n={int(depth[cid])} "
                  f"(trial {', '.join(map(str, trials))} only)")
    ctl = combined[combined["sample_type"] != "construct"]
    if not ctl.empty:
        cd = ctl.groupby(["construct_id", "treatment"])["well_uid"].nunique()
        print("  controls (wells per condition): "
              + ", ".join(f"{k}={v}" for k, v in cd.groupby("construct_id").min().items()))


if __name__ == "__main__":
    main()
