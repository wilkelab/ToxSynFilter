"""Figure 4e as a GridSpec panel: CAR-T recovery rate per predicted group.

Same data and statistics as figures/scripts/cart_doublefilter_recovery.py -- that module is
imported rather than copied -- but drawn into an axes supplied by the caller, so the composite
figure owns the layout. Nothing here resizes the axes it is given.
"""
import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np
import pandas as pd

from figures.cart_teams import resolve_teams
from figures.figure_style import FS
from figures.ggplot_theme import ggplot_panel
from figures.scripts.cart_doublefilter_recovery import (  # noqa: E402
    DEF_IN, DEF_RESULTS, GROUP_EDGE, GROUP_FILL, GROUP_ORDER, N_BOOT, RNG_SEED,
    X_AXIS_TITLE, assign_group)
from figures.scripts.natfilter_alone_enrichment import team_clustered_ci  # noqa: E402

ID_COL = "global_id"
# Two balanced lines each, breaking at the slash: the widest line is then "Non-toxic /"
# (0.60 in at FS["tick"]), so the three categories clear each other once every one of them
# has that much of the plot box to itself.
GROUP_LABEL = {
    "model_positive": "Toxic",
    "tox_pass_nat_fail": "Non-toxic /\nBindCraft",
    "double_pass": "Non-toxic /\nNatural",
}


def _stats():
    """Per-group recovery rate, 95% team-clustered CI half-widths, group size, overall rate."""
    df = pd.read_csv(Path(DEF_IN) / "predictions.csv")
    df["group"] = assign_group(df)
    df, teamcol, _ = resolve_teams(df, DEF_RESULTS, ID_COL)

    rates, counts = {}, {}
    for g in GROUP_ORDER:
        sub = df[df["group"] == g]
        rates[g] = float((sub["label"] == 0).mean()) if len(sub) else np.nan
        counts[g] = len(sub)
    # Pass both explicitly: the shared helper's own defaults differ (N_BOOT=2000).
    ci = team_clustered_ci(df, "group", teamcol, GROUP_ORDER, n_boot=N_BOOT, seed=RNG_SEED)
    err = {g: (max(0.0, rates[g] - ci[g][0]), max(0.0, ci[g][1] - rates[g]))
           for g in GROUP_ORDER}
    return rates, err, counts, float((df["label"] == 0).mean())


def draw(ax):
    rates, err, counts, base_rate = _stats()
    x = np.arange(len(GROUP_ORDER))
    y = [rates[g] for g in GROUP_ORDER]
    lo = [err[g][0] for g in GROUP_ORDER]
    hi = [err[g][1] for g in GROUP_ORDER]

    ax.bar(x, y, width=0.62,
           color=[GROUP_FILL[g] for g in GROUP_ORDER],
           edgecolor=[GROUP_EDGE[g] for g in GROUP_ORDER],
           linewidth=0.5, zorder=2)
    ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8,
                capsize=2.5, zorder=3)
    ax.axhline(base_rate, ls="--", lw=0.8, color="#999999", zorder=1)
    for i, g in enumerate(GROUP_ORDER):
        ax.text(x[i], y[i] + hi[i] + 0.03, f"n={counts[g]:,}", ha="center", va="bottom",
                fontsize=FS["annot"], color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUP_ORDER])
    # margins(y=0) as well as the limit: a later autoscale re-pads the bar bases otherwise.
    ax.set_ylim(0, 1.0)
    ax.margins(y=0)
    ggplot_panel(ax)
    ax.set_ylabel("Recovery rate", fontsize=FS["axis"], labelpad=2)
    ax.set_xlabel(X_AXIS_TITLE, fontsize=FS["axis"])


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(3.5, 2.5))
    rect = [0.28, 0.30, 0.40, 0.56]
    ax = fig.add_axes(rect)
    before = ax.get_position()
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position()
    out = _repo / "outputs_std_explore/F4/panel_e.png"
    fig.savefig(out, dpi=600)
    assert np.allclose(before.bounds, after.bounds), f"axes moved: {before} -> {after}"
    print(f"before {before.bounds}\nafter  {after.bounds}\nsaved  {out}")
