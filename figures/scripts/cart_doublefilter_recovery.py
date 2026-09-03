"""
CAR-T transfer: naturalness filtering further enriches recovered sequences among
MPNN CAR-T designs.

(Was panel_D_doublefilter.py. Renamed because the companion panels A-C are not used
in the paper; the figure is assembled from other material.)

Recovery rate for three nested groups, with error bars set by --errorbar:
  1. Model-positive          (BC ToxFilter predicts toxic)
  2. ToxFilter-pass / BindCraft-like
  3. Double-pass             (ToxFilter-pass AND NatFilter-natural)
A dashed reference line marks the overall MPNN recovery base rate.

NatFilter axis: natural is the union of BOTH natural classes, metagenomic + uniref,
by argmax on pred_nat_str. Matches natfilter_alone_enrichment.py.

  This used to be selectable. It is not any more. The pre-2026-09-01 cut scored
  naturalness as `natfilter_pass_strict` (metagenomic argmax only), which counted
  uniref -- the other NATURAL class -- as a naturalness failure. That is a conceptual
  error, not a stricter setting: it routed 2,692 uniref-called sequences recovering at
  55.6% into the "fail" group, pulling that group onto the base-rate line (42.6% vs a
  45.0% base) and shrinking the apparent naturalness increment. A --nat-def flag that
  reproduced it was added and then removed on 2026-09-03; there is no reason to plot
  the old grouping, so the option is gone rather than deprecated. Recover from git if
  the old numbers are ever needed for a rebuttal.

Error bars (--errorbar, default 'cluster'):
  'cluster' = 95% CI from a TEAM-clustered bootstrap: resample whole teams (with all
              their sequences), recompute all three group rates jointly per resample,
              take 2.5/97.5 percentiles. Treats TEAMS (design methods), not sequences,
              as the independent replication unit -- the honest primary error bar given
              within-team correlation. On this data it is ~4-11x wider than binomial SE
              and the MARGINAL CIs overlap -- but that is not the test: because groups
              share teams, a paired team-clustered bootstrap of the DIFFERENCES still
              finds them significant (broad cut, seed 5132030: ToxFilter-pass vs
              model-positive p=0.004; double vs model-positive p<2e-4; double vs
              ToxFilter-pass p=0.03). Judge separation from the difference bootstrap,
              not from marginal-CI overlap.
  'se'      = binomial standard error sqrt(p(1-p)/n). ASSUMES sequences are independent
              (they are not) -> underestimates the uncertainty here.
  'sd'      = SD of per-team recovery rates: a team-to-team HETEROGENEITY measure, not
              an uncertainty interval for the pooled rate.
Rates are sequence-weighted (total recovered / total sequences). The team column is
joined from --results-csv; 'cluster'/'sd' need it, 'se' does not.

Reads the existing 04b double-filter predictions (no re-inference). Embedding convention is
whatever --input-dir points at (default = m_conditional).
"""
from pathlib import Path


def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and ship in the release bundle, so this
    keeps resolving correctly if the script moves between directory levels. The old
    fixed-hop form silently retargeted every path it built, with no error.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



_REPO = _find_repo_root()

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from data_paths import LEAH_RESULTS  # noqa: E402

DEF_IN = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_04b_LEAH_mpnn_DoubleFilter"
DEF_RESULTS = str(LEAH_RESULTS)
DEF_OUT = _REPO / "figures/_renders"

GROUP_ORDER = ["model_positive", "tox_pass_nat_fail", "double_pass"]
# uniref + metagenomic are both natural sources, so both count as natural. See the
# docstring for why the metagenomic-only alternative was removed rather than kept.
# Matches natfilter_alone_enrichment.py.
NAT_NATURAL = {"metagenomic", "uniref"}
GROUP_LABEL = {
    "model_positive": "Toxic",
    "tox_pass_nat_fail": "Non-toxic /\nBindCraft-like",
    "double_pass": "Non-toxic /\nNatural",
}
X_AXIS_TITLE = "Predicted group"
# All three bars use a single neutral gray fill with a darker gray edge.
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
NARROW_W_IN = 3  # physical width (in); narrower than one_col (3.425 in)
NARROW_H_IN = 3   # physical height (in); taller than wide


def assign_group(df):
    tox = df["pred_tox_bcmodel"].astype(int) == 1
    nat = df["pred_nat_str"].isin(NAT_NATURAL)
    g = np.where(tox, "model_positive",
                 np.where(nat, "double_pass", "tox_pass_nat_fail"))
    return pd.Series(g, index=df.index)


def team_clustered_ci(df, teamcol, n_boot=N_BOOT, seed=RNG_SEED):
    """95% CI on each group's recovery rate by resampling clusters (teams).

    Resamples whole TEAMS with replacement (keeping all their sequences),
    recomputes all group rates jointly per resample (preserving the correlation
    between groups that share teams), and returns 2.5/97.5 percentiles. Teams --
    not individual sequences -- are the independent replication unit. Rates are
    sequence-weighted. Returns {group: (lo, hi)} as absolute rates.
    """
    rng = np.random.default_rng(seed)
    stat = (df.assign(rec=(df["label"] == 0).astype(int))
              .groupby([teamcol, "group"])
              .agg(n=("rec", "size"), rec=("rec", "sum")))
    teams = df[teamcol].dropna().unique()
    lut = {t: {} for t in teams}
    for (t, g), row in stat.iterrows():
        if t in lut:
            lut[t][g] = (int(row["n"]), int(row["rec"]))
    boot = {g: [] for g in GROUP_ORDER}
    for _ in range(n_boot):
        sample = rng.choice(teams, size=len(teams), replace=True)
        agg = {g: [0, 0] for g in GROUP_ORDER}
        for t in sample:
            for g, (n, r) in lut[t].items():
                agg[g][0] += n
                agg[g][1] += r
        for g in GROUP_ORDER:
            n, r = agg[g]
            if n > 0:
                boot[g].append(r / n)
    return {g: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)
            for g, v in boot.items()}


def per_group_error(df, teamcol, mode):
    """Return {group: (lo, hi)} error-bar half-widths on each recovery rate.

    mode='sd': SD of per-team recovery rates (team-to-team spread; teams are the
               clustering unit, so this respects within-team non-independence).
    mode='se': binomial standard error of the pooled proportion, sqrt(p(1-p)/n).
    Lower half-width is clamped so the bar cannot dip below 0.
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

    # join team (needed for --errorbar sd; ignored by se)
    teams_ok = True
    try:
        teams = pd.read_csv(args.results_csv, usecols=[args.id_col, "team"])
        df = df.merge(teams, on=args.id_col, how="left")
        n_missing = int(df["team"].isna().sum())
        if n_missing:
            print(f"  WARNING: {n_missing} rows without a team; assigning them singleton teams.")
            df.loc[df["team"].isna(), "team"] = [f"_solo_{i}" for i in range(n_missing)]
        teamcol = "team"
    except Exception as e:  # noqa: BLE001
        print(f"  WARNING: team join failed ({e}); each sequence is its own team "
              f"(--errorbar sd degenerates -- use --errorbar se).")
        df["_seq"] = np.arange(len(df))
        teamcol = "_seq"
        teams_ok = False

    rates, counts = {}, {}
    for g in GROUP_ORDER:
        sub = df[df["group"] == g]
        n = len(sub)
        n_rec = int((sub["label"] == 0).sum())
        rates[g] = n_rec / n if n else np.nan
        counts[g] = (n, n_rec, n - n_rec)
    if args.errorbar == "cluster":
        ci = team_clustered_ci(df, teamcol)
        err = {g: (max(0.0, rates[g] - ci[g][0]), max(0.0, ci[g][1] - rates[g]))
               for g in GROUP_ORDER}
    else:
        err = per_group_error(df, teamcol, args.errorbar)
    base_rate = float((df["label"] == 0).mean())

    apply_style()
    # Narrow width, tall aspect (see NARROW_W_IN / NARROW_H_IN).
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
    # size ticks from FS: paper.mplstyle still carries the pre-bump xtick/ytick 7 pt
    ax.set_xticklabels([labels[g] for g in GROUP_ORDER], fontsize=FS["tick"])
    ax.tick_params(axis="y", labelsize=FS["tick"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recovery rate", fontsize=FS["title"])
    ax.set_xlabel(X_AXIS_TITLE, fontsize=FS["title"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(args.output_dir) / args.stem
    # Explicit narrow width (keeps height); overrides the one_col width_class sizing.
    size = save_figure(fig, str(out), target_w_in=NARROW_W_IN)
    plt.close(fig)

    print(f"[fig5e] input={ind.name}  errorbar={args.errorbar}  "
          f"teams={'joined' if teams_ok else 'MISSING'}")
    for g in GROUP_ORDER:
        n, n_rec, n_nr = counts[g]
        print(f"  {g:20s} recovery={rates[g]:.4f}  err=-{err[g][0]:.3f}/+{err[g][1]:.3f}  "
              f"n={n} ({n_rec} rec / {n_nr} not)")
    print(f"  base_rate={base_rate:.4f}")
    print(f"  saved {out}.png at {size} in")


if __name__ == "__main__":
    main()
