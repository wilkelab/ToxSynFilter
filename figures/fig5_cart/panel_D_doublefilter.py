"""
Fig 5 (CAR-T transfer) — Panel D (interim, Architecture C): naturalness filtering further
enriches recovered sequences among MPNN CAR-T designs.

Recovery rate for three nested groups, with error bars set by --errorbar:
  1. Model-positive          (BC ToxFilter predicts toxic)
  2. ToxFilter-pass / NatFilter-fail
  3. Double-pass             (ToxFilter-pass AND NatFilter-pass, strict)
A dashed reference line marks the overall MPNN recovery base rate.

Error bars (--errorbar, default 'cluster'):
  'cluster' = 95% CI from a TEAM-clustered bootstrap: resample whole teams (with all
              their sequences), recompute all three group rates jointly per resample,
              take 2.5/97.5 percentiles. Treats TEAMS (design methods), not sequences,
              as the independent replication unit -- the honest primary error bar given
              within-team correlation. On this data it is ~4-11x wider than binomial SE
              and the MARGINAL CIs overlap -- but that is not the test: because groups
              share teams, a paired team-clustered bootstrap of the DIFFERENCES still
              finds them significant (ToxFilter-pass vs model-positive and double vs
              model-positive p<1e-4; double vs ToxFilter-pass p~0.04). Judge separation
              from the difference bootstrap, not from marginal-CI overlap.
  'se'      = binomial standard error sqrt(p(1-p)/n). ASSUMES sequences are independent
              (they are not) -> underestimates the uncertainty here.
  'sd'      = SD of per-team recovery rates: a team-to-team HETEROGENEITY measure, not
              an uncertainty interval for the pooled rate.
Rates are sequence-weighted (total recovered / total sequences). The team column is
joined from --results-csv; 'cluster'/'sd' need it, 'se' does not.

Reads the existing 04b double-filter predictions (no re-inference). Embedding convention is
whatever --input-dir points at (default = m_conditional, matching Panel B).
When monoculture data are available this panel is replaced by panel_D_monoculture.py at the
same footprint.
"""
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from colors import NATURAL, GENERATED, TOXIC

DEF_IN = _REPO / "ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04b_LEAH_mpnn_DoubleFilter"
DEF_RESULTS = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"
DEF_OUT = _REPO / "figures/fig5_cart/panels"

GROUP_ORDER = ["model_positive", "tox_pass_nat_fail", "double_pass"]
GROUP_LABEL = {
    "model_positive": "Model-positive\n(pred. toxic)",
    "tox_pass_nat_fail": "ToxFilter-pass /\nNatFilter-fail",
    "double_pass": "Double-pass\n(Tox+Nat)",
}
# Bar fills carry the group's meaning: pred-toxic = toxic red, NatFilter-fail = BindCraft
# salmon, double-pass = metagenomic teal. Edges are darker shades of each fill.
GROUP_FILL = {
    "model_positive": TOXIC,        # pred. toxic
    "tox_pass_nat_fail": GENERATED,  # BindCraft / NatFilter-fail
    "double_pass": NATURAL,          # metagenomic
}
GROUP_EDGE = {
    "model_positive": "#c22e38",
    "tox_pass_nat_fail": "#c2564e",
    "double_pass": "#2a6f72",
}
N_BOOT = 5000
RNG_SEED = 0
NARROW_W_IN = 3  # physical width (in); narrower than one_col (3.425 in)
NARROW_H_IN = 3   # physical height (in); taller than wide


def assign_group(df):
    tox = df["pred_tox_bcmodel"].astype(int) == 1
    nat = df["natfilter_pass_strict"].astype(bool)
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
    ap.add_argument("--stem", default="panel_D_doublefilter")
    ap.add_argument("--id-col", default="global_id")
    ap.add_argument("--errorbar", choices=["cluster", "se", "sd"], default="cluster",
                    help="cluster = 95%% team-clustered bootstrap CI (default, primary); "
                         "se = binomial standard error (assumes sequence independence); "
                         "sd = SD of per-team rates (heterogeneity, not an uncertainty).")
    args = ap.parse_args()

    ind = Path(args.input_dir)
    df = pd.read_csv(ind / "predictions.csv")
    df["group"] = assign_group(df)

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
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUP_ORDER])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recovery rate")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(args.output_dir) / args.stem
    # Explicit narrow width (keeps height); overrides the one_col width_class sizing.
    size = save_figure(fig, str(out), target_w_in=NARROW_W_IN)
    plt.close(fig)

    print(f"[panel D] input={ind.name}  errorbar={args.errorbar}  "
          f"teams={'joined' if teams_ok else 'MISSING'}")
    for g in GROUP_ORDER:
        n, n_rec, n_nr = counts[g]
        print(f"  {g:20s} recovery={rates[g]:.4f}  err=-{err[g][0]:.3f}/+{err[g][1]:.3f}  "
              f"n={n} ({n_rec} rec / {n_nr} not)")
    print(f"  base_rate={base_rate:.4f}")
    print(f"  saved {out}.pdf/.png at {size} in")


if __name__ == "__main__":
    main()
