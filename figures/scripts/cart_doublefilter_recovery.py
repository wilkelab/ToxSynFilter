"""Plot CAR-T recovery rate for three predicted groups: toxic, non-toxic but
BindCraft-like, and non-toxic and natural (double-pass).

Reads a saved stage-04b predictions table. Each group's rate is the fraction of its
sequences recovered in the CAR-T screen (label 0), and the three groups partition the
input. A sequence counts as natural when NatFilter calls it metagenomic or UniRef --
including calls that the relaxed ratio override (threshold 0.2, i.e. P(bindcraft) <= 0.8)
promoted from bindcraft, which is how the default input table was produced.

Default error bars are 95% CIs from resampling whole CAR-T teams with replacement; team
labels come from the input table, or are joined from --results-csv. --errorbar se assumes
sequences are independent; sd shows the spread of per-team rates. These are per-group
intervals, not a test of between-group differences. The dashed line marks the recovery
rate over all input sequences.
"""
from pathlib import Path


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(_REPO))
from figures.cart_teams import resolve_teams  # noqa: E402
from figures.figure_style import apply_style, FS, save_figure
from figures.ggplot_theme import ggplot_panel  # noqa: E402
from figures.scripts.natfilter_alone_enrichment import team_clustered_ci  # noqa: E402
from data_paths import LEAH_RESULTS  # noqa: E402

# Tracked slim copy (relaxed rule, `team` folded in) so a clean clone can render this.
# Regenerate with tools/export_figure_tables.py --panel 4e; pass --input-dir to use a
# full stage-04b tree instead.
_TRACKED_IN = _REPO / "ToxNatFilterPipeline/outputs/figure_tables/leah_canonical"
_FULL_IN = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_04b_LEAH_canonical_natrelaxed"
DEF_IN = _TRACKED_IN if (_TRACKED_IN / "predictions.csv").exists() else _FULL_IN
DEF_RESULTS = str(LEAH_RESULTS)
DEF_OUT = _REPO / "figures/_renders"

GROUP_ORDER = ["model_positive", "tox_pass_nat_fail", "double_pass"]
# uniref + metagenomic are both natural sources, so both count as natural.
NAT_NATURAL = {"metagenomic", "uniref"}
GROUP_LABEL = {
    "model_positive": "Toxic",
    "tox_pass_nat_fail": "Non-toxic /\nBindCraft",
    "double_pass": "Non-toxic /\nNatural",
}
X_AXIS_TITLE = "Predicted group"
GROUP_FILL = {
    "model_positive": "#9E9E9E",
    "tox_pass_nat_fail": "#9E9E9E",
    "double_pass": "#9E9E9E",
}
GROUP_EDGE = {
    "model_positive": "#616161",
    "tox_pass_nat_fail": "#616161",
    "double_pass": "#616161",
}
N_BOOT = 5000
RNG_SEED = 0
NARROW_W_IN = 3  # saved canvas size, inches (square)
NARROW_H_IN = 3



def assign_group(df):
    tox = df["pred_tox_bcmodel"].astype(int) == 1
    nat = df["pred_nat_str"].isin(NAT_NATURAL)
    g = np.where(tox, "model_positive",
                 np.where(nat, "double_pass", "tox_pass_nat_fail"))
    return pd.Series(g, index=df.index)


def per_group_error(df, teamcol, mode):
    """Return {group: (lo, hi)} error-bar half-widths; the lower bar never crosses zero.

    mode "se" is the binomial standard error of that group's own rate. mode "sd" is the
    standard deviation of the per-team rates inside the group.
    """
    err = {}
    for g in GROUP_ORDER:
        sub = df[df["group"] == g]
        n = len(sub)
        p = float((sub["label"] == 0).mean()) if n else np.nan
        if not n or not np.isfinite(p):
            err[g] = (0.0, 0.0)
            continue
        if mode == "se":
            e = float(np.sqrt(p * (1.0 - p) / n))
        else:  # sd across teams
            per_team = (sub.assign(rec=(sub["label"] == 0).astype(int))
                          .groupby(teamcol)["rec"].mean())
            e = float(per_team.std(ddof=1)) if per_team.notna().sum() > 1 else 0.0
        err[g] = (min(p, e), e)
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=str(DEF_IN))
    ap.add_argument("--results-csv", default=DEF_RESULTS)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--width-class", default="one_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--stem", default="cart_doublefilter_recovery")
    ap.add_argument("--id-col", default="global_id")
    ap.add_argument("--errorbar", choices=["cluster", "se", "sd"], default="cluster",
                    help="cluster = 95%% team-clustered bootstrap CI (default, primary); "
                         "se = binomial standard error (assumes sequence independence); "
                         "sd = SD of per-team rates (heterogeneity, not an uncertainty).")
    args = ap.parse_args()

    ind = Path(args.input_dir)
    df = pd.read_csv(ind / "predictions.csv")
    df["group"] = assign_group(df)
    labels = GROUP_LABEL

    # Give every row a team label; the default cluster CI and the sd bars group by it.
    df, teamcol, teams_ok = resolve_teams(df, args.results_csv, args.id_col)

    rates, counts = {}, {}
    for g in GROUP_ORDER:
        sub = df[df["group"] == g]
        n = len(sub)
        n_rec = int((sub["label"] == 0).sum())
        rates[g] = n_rec / n if n else np.nan
        counts[g] = (n, n_rec, n - n_rec)
    if args.errorbar == "cluster":
        # Pass both explicitly: the shared helper's own defaults differ (N_BOOT=2000).
        ci = team_clustered_ci(df, "group", teamcol, GROUP_ORDER,
                               n_boot=N_BOOT, seed=RNG_SEED)
        err = {g: (max(0.0, rates[g] - ci[g][0]), max(0.0, ci[g][1] - rates[g]))
               for g in GROUP_ORDER}
    else:
        err = per_group_error(df, teamcol, args.errorbar)
    base_rate = float((df["label"] == 0).mean())

    apply_style()
    fig, ax = plt.subplots(figsize=(NARROW_W_IN, NARROW_H_IN), layout="constrained")
    x = np.arange(len(GROUP_ORDER))
    yvals = [rates[g] for g in GROUP_ORDER]
    lo = [err[g][0] for g in GROUP_ORDER]
    hi = [err[g][1] for g in GROUP_ORDER]

    ax.bar(x, yvals, width=0.62,
           color=[GROUP_FILL[g] for g in GROUP_ORDER],
           edgecolor=[GROUP_EDGE[g] for g in GROUP_ORDER],
           linewidth=0.5, zorder=2)
    ax.errorbar(x, yvals, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8,
                capsize=2.5, zorder=3)
    ax.axhline(base_rate, ls="--", lw=0.8, color="#999999", zorder=1)

    # n above each bar (above the upper CI cap).
    for i, g in enumerate(GROUP_ORDER):
        n = counts[g][0]
        ax.text(x[i], yvals[i] + hi[i] + 0.03, f"n={n:,}",
                ha="center", va="bottom", fontsize=FS["annot"], color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([labels[g] for g in GROUP_ORDER])
    # margins(y=0) as well as the limit: a later autoscale re-pads the bar bases otherwise.
    ax.set_ylim(0, 1.0)
    ax.margins(y=0)
    # The plotnine panel every other Figure 4 panel draws: grey box, grey major grid, and
    # tick labels sized and coloured to match. It also sizes the ticks from FS.
    ggplot_panel(ax)
    ax.set_ylabel("Recovery rate", fontsize=FS["axis"], labelpad=2)
    ax.set_xlabel(X_AXIS_TITLE, fontsize=FS["axis"])

    out = Path(args.output_dir) / args.stem
    # This panel always saves at NARROW_W_IN, so --width-class has no effect.
    size = save_figure(fig, str(out), target_w_in=NARROW_W_IN)
    plt.close(fig)

    print(f"[fig4e] input={ind.name}  errorbar={args.errorbar}  "
          f"teams={'joined' if teams_ok else 'MISSING'}")
    for g in GROUP_ORDER:
        n, n_rec, n_nr = counts[g]
        print(f"  {g:20s} recovery={rates[g]:.4f}  err=-{err[g][0]:.3f}/+{err[g][1]:.3f}  "
              f"n={n} ({n_rec} rec / {n_nr} not)")
    print(f"  base_rate={base_rate:.4f}")
    print(f"  saved {out}.png at {size} in")


if __name__ == "__main__":
    main()
