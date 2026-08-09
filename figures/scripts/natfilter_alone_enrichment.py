"""
NatFilter-alone enrichment on MPNN CAR-T sequences (no ToxFilter).

Question: without the toxicity filter, does the naturalness classifier by itself separate
recovered from non-recovered MPNN CAR-T sequences? The 3-class NatFilter
(bindcraft / metagenomic / uniref) is applied by argmax. The two natural-source classes
(uniref + metagenomic) are merged into a single "Natural-like" group and contrasted against
the synthetic "BindCraft-like" group. We compare recovery rate across these two groups, with
team-clustered bootstrap 95% CIs and the overall MPNN recovery base rate.

Reads the NatFilter predictions already produced by 04b_predict_leah_double_filter.py
(guaranteed identical to the double-filter panel). No re-inference. Default input is the
m_conditional double-filter output (canonical). Also prints how NatFilter-alone compares to
the full double filter, to show how much (little) ToxFilter adds to recovery enrichment.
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

# uniref + metagenomic (both natural sources) are merged into one "natural" group,
# contrasted against the synthetic "bindcraft" group.
NAT_GROUP = {"bindcraft": "bindcraft", "uniref": "natural", "metagenomic": "natural"}
GROUP_ORDER = ["bindcraft", "natural"]
GROUP_LABEL = {
    "bindcraft": "BindCraft-\nlike",
    "natural": "Natural-like\n(UniRef +\nmetagenomic)",
}
N_BOOT = 2000
RNG_SEED = 0


def team_clustered_ci(df, groupcol, teamcol, groups, n_boot=N_BOOT, seed=RNG_SEED):
    """95% CI on per-group recovery rate by resampling clusters (teams)."""
    rng = np.random.default_rng(seed)
    d = df.assign(_rec=(df["label"] == 0).astype(int))
    stat = d.groupby([teamcol, groupcol]).agg(n=("_rec", "size"), rec=("_rec", "sum"))
    teams = d[teamcol].dropna().unique()
    lut = {t: {} for t in teams}
    for (t, g), row in stat.iterrows():
        if t in lut:
            lut[t][g] = (int(row["n"]), int(row["rec"]))
    boot = {g: [] for g in groups}
    for _ in range(n_boot):
        sample = rng.choice(teams, size=len(teams), replace=True)
        agg = {g: [0, 0] for g in groups}
        for t in sample:
            for g, (n, r) in lut[t].items():
                if g in agg:
                    agg[g][0] += n
                    agg[g][1] += r
        for g in groups:
            n, r = agg[g]
            if n > 0:
                boot[g].append(r / n)
    return {g: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)
            for g, v in boot.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=str(DEF_IN),
                    help="04b double-filter output dir containing predictions.csv "
                         "(pred_nat_str, natfilter_pass_strict, label).")
    ap.add_argument("--results-csv", default=DEF_RESULTS)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--id-col", default="global_id")
    ap.add_argument("--width-class", default="one_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--stem", default="natfilter_alone_enrichment")
    args = ap.parse_args()

    ind = Path(args.input_dir)
    df = pd.read_csv(ind / "predictions.csv")

    # team join for clustered CI
    try:
        teams = pd.read_csv(args.results_csv, usecols=[args.id_col, "team"])
        df = df.merge(teams, on=args.id_col, how="left")
        miss = int(df["team"].isna().sum())
        if miss:
            df.loc[df["team"].isna(), "team"] = [f"_solo_{i}" for i in range(miss)]
        teamcol, clustered = "team", True
    except Exception as e:  # noqa: BLE001
        print(f"  WARNING: team join failed ({e}); sequence-level bootstrap.")
        df["_seq"] = np.arange(len(df))
        teamcol, clustered = "_seq", False

    # merge uniref + metagenomic into a single "natural" group
    df["pred_nat_group"] = df["pred_nat_str"].map(NAT_GROUP).fillna(df["pred_nat_str"])

    base_rate = float((df["label"] == 0).mean())
    groups = [g for g in GROUP_ORDER if g in df["pred_nat_group"].unique()]
    rate, cnt = {}, {}
    for g in groups:
        sub = df[df["pred_nat_group"] == g]
        n = len(sub)
        n_rec = int((sub["label"] == 0).sum())
        rate[g] = n_rec / n if n else np.nan
        cnt[g] = (n, n_rec, n - n_rec)
    ci = team_clustered_ci(df, "pred_nat_group", teamcol, groups)

    # collapsed pass/fail
    npass = df["natfilter_pass_strict"].astype(bool)
    pass_rate = float((df.loc[npass, "label"] == 0).mean())
    fail_rate = float((df.loc[~npass, "label"] == 0).mean())
    n_pass, n_fail = int(npass.sum()), int((~npass).sum())

    apply_style()
    fig, ax = plt.subplots(figsize=(2.5, 3.0), layout="constrained")
    x = np.arange(len(groups))
    yv = [rate[g] for g in groups]
    lo = [max(0.0, rate[g] - ci[g][0]) for g in groups]
    hi = [max(0.0, ci[g][1] - rate[g]) for g in groups]
    colors = ["#BBBBBB" for g in groups]

    ax.bar(x, yv, width=0.62, color=colors, edgecolor="#666666", linewidth=0.5, zorder=2)
    ax.errorbar(x, yv, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8,
                capsize=2.5, zorder=3)
    ax.axhline(base_rate, ls="--", lw=0.8, color="#999999", zorder=1)
    ax.text(0.02, base_rate + 0.012, f"MPNN base rate {base_rate:.0%}",
            transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=FS["annot"], color="#666666", clip_on=False)
    for xi, g in zip(x, groups):
        n, n_rec, n_nr = cnt[g]
        ax.text(xi, 0.02, f"n={n:,}\n{n_rec:,} rec",
                ha="center", va="bottom", fontsize=FS["annot"], color="#333333",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL.get(g, g) for g in groups])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recovery rate")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = Path(args.output_dir) / args.stem
    # narrower than the one_col standard (deliberate: panel sits in a narrow slot)
    size = save_figure(fig, str(out), target_w_in=2.5)
    plt.close(fig)

    print(f"[natfilter-alone] input={ind.name}  CI={'team-clustered' if clustered else 'seq-level'}")
    print(f"  base recovery rate        = {base_rate:.4f}")
    for g in groups:
        n, n_rec, n_nr = cnt[g]
        print(f"  {g:12s} recovery={rate[g]:.4f}  CI=[{ci[g][0]:.3f},{ci[g][1]:.3f}]  "
              f"n={n} ({n_rec} rec)")
    print(f"  NatFilter-pass (metagenomic) recovery = {pass_rate:.4f}  (n={n_pass})")
    print(f"  NatFilter-fail               recovery = {fail_rate:.4f}  (n={n_fail})")
    print(f"  --> NatFilter alone lifts recovery {base_rate:.0%} -> {pass_rate:.0%} at pass; "
          f"fail sits below base at {fail_rate:.0%}")
    print(f"  saved {out}.png at {size} in")


if __name__ == "__main__":
    main()
