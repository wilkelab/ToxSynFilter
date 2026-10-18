"""Compare CAR-T recovery between natural-like and BindCraft-like MPNN designs.

Reads saved stage-04b argmax predictions; natural combines metagenomic and UniRef.
Plots sequence-weighted recovery with team-clustered bootstrap 95% CIs and the
overall recovery rate. No ToxFilter column is read and no double-filter
comparison is computed.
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
from figures.figure_style import apply_style, FS, save_figure
from data_paths import LEAH_RESULTS  # noqa: E402

# Tracked slim copy (canonical rule, `team` folded in) so a clean clone can render this.
# Regenerate with tools/export_figure_tables.py --panel 5e; pass --input-dir to use a
# full stage-04b tree instead.
_TRACKED_IN = _REPO / "ToxNatFilterPipeline/outputs/figure_tables/leah_canonical"
_FULL_IN = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_04b_LEAH_canonical_natrelaxed"
DEF_IN = _TRACKED_IN if (_TRACKED_IN / "predictions.csv").exists() else _FULL_IN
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



class _TeamAlreadyPresent(Exception):
    """`team` came in with the predictions table; skip the external join."""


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
                         "(pred_nat_str, label).")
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
        if "team" in df.columns:
            # The tracked slim table already carries `team`, so a clean clone needs no access
            # to the external LEAH results file. Re-merging would collide into team_x/team_y
            # and drop every sequence to its own cluster, shrinking the CI ~13x.
            raise _TeamAlreadyPresent
        teams = pd.read_csv(args.results_csv, usecols=[args.id_col, "team"])
        df = df.merge(teams, on=args.id_col, how="left")
        miss = int(df["team"].isna().sum())
        if miss:
            df.loc[df["team"].isna(), "team"] = [f"_solo_{i}" for i in range(miss)]
        teamcol, clustered = "team", True
    except _TeamAlreadyPresent:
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
    nat_r = rate.get("natural", float("nan"))
    bc_r = rate.get("bindcraft", float("nan"))
    print(f"  --> PLOTTED cut (natural = metagenomic + uniref): NatFilter alone lifts "
          f"recovery {base_rate:.0%} -> {nat_r:.0%} for natural-like; BindCraft-like sits "
          f"below base at {bc_r:.0%}")
    print(f"  saved {out}.png at {size} in")


if __name__ == "__main__":
    main()
