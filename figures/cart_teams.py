"""Resolve the CAR-T `team` label that the Fig 5e panels cluster their bootstrap on.

Shared by `cart_doublefilter_recovery.py` and `natfilter_alone_enrichment.py`. It lives here
rather than being copied into both because getting it wrong is silent: the recovery rate is
unaffected, only the confidence interval moves, so a broken join still renders a plausible
figure. Three divergent copies of the NatFilter override caused exactly that class of bug on
2026-10-15 -- one implementation only.
"""
import numpy as np
import pandas as pd


def resolve_teams(df, results_csv, id_col):
    """Return (df, teamcol, clustered).

    `team` can arrive two ways:

    * **already in the predictions table** -- the tracked slim copy under
      `outputs/figure_tables/leah_canonical/` carries it, so a clean clone reproduces the
      panel without the external LEAH results file; or
    * **merged from `results_csv`** -- a full stage-04b tree has no team column.

    Merging when the column is already present collides into `team_x`/`team_y`, leaving no
    plain `team`; every sequence then falls back to its own singleton cluster and the
    bootstrap CI shrinks roughly 13x (measured: +/-0.180 -> +/-0.014 on Fig 5e) while the
    plotted recovery rate stays identical. Check before merging.

    `clustered` is False only when no team information could be obtained at all, in which
    case the caller should say so rather than present a team-clustered CI.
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
