"""Resolve the CAR-T `team` label that the Fig 4e panels cluster their bootstrap on.

Shared by cart_doublefilter_recovery.py and natfilter_alone_enrichment.py rather than copied
into both, because getting it wrong is silent: only the confidence interval moves, so a
broken join still renders a plausible figure.
"""
import numpy as np
import pandas as pd


def resolve_teams(df, results_csv, id_col):
    """Return (df, teamcol, clustered).

    `team` either already sits in the predictions table -- the tracked slim copy carries it,
    so a clean clone needs no external LEAH file -- or is merged in from `results_csv` for a
    full stage-04b tree. Merging when the column is already there collides into
    `team_x`/`team_y`, leaving no plain `team`; every sequence then falls back to its own
    singleton cluster and the bootstrap CI collapses while the plotted recovery rate stays
    identical, so check before merging. `clustered` is False only when no team information
    was available at all, and the caller should then say so rather than show a clustered CI.
    """
    if "team" not in df.columns:
        try:
            teams = pd.read_csv(results_csv, usecols=[id_col, "team"])
            df = df.merge(teams, on=id_col, how="left")
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: team join failed ({e}); each sequence is its own team, so a "
                  f"team-clustered CI is not available.")
            df["_seq"] = np.arange(len(df))
            return df, "_seq", False

    missing = int(df["team"].isna().sum())
    if missing:
        print(f"  WARNING: {missing} rows without a team; assigning them singleton teams.")
        df.loc[df["team"].isna(), "team"] = [f"_solo_{i}" for i in range(missing)]
    return df, "team", True
