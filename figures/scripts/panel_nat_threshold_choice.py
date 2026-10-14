#!/usr/bin/env python3
"""Why the NatFilter ratio override sits at t = 0.2 -- the P(bindcraft) evidence.

Two panels, from the five held-out test splits:
  (a) distribution of P(bindcraft) among BindCraft-source designs the model calls bindcraft.
      It is extremely saturated (median 1.000), so the override only ever touches a thin tail.
  (b) experimentally-toxic rate as a function of that tail, versus the cutoff. The canonical
      "natural" arm reduces to P(bindcraft) <= 1 - t, so the x axis IS the rule.

Run from the repo root:
    python figures/scripts/panel_nat_threshold_choice.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve()
repo = next(p for p in here.parents
            if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(repo))

import matplotlib.pyplot as plt  # noqa: E402
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402
from colors import GENERATED, NATURAL  # noqa: E402

SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
BC = 0
SWEEP = repo / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity/testsplits_per_seed.csv.gz"
PRED = repo / ("ToxNatFilterPipeline/outputs_model_training_0611/seed_{s}"
               "/outputs_03_DoubleFilter_inference_p75/test_combined_all_predictions.csv")
OUT = repo / "figures/_renders_natrelaxed/panel_nat_threshold_choice"
CHOSEN_T = 0.2
RELAXED_C = GENERATED   # purple -- the relaxed cut
STRINGENT_C = NATURAL   # green  -- the original stringent (plain per-seed) boundary


def load():
    sw = pd.read_csv(SWEEP)
    sw = sw[sw.dataset == "testsplits"]
    meta = pd.concat([
        pd.read_csv(str(PRED).format(s=s),
                    usecols=["ID", "source_class", "label"]).assign(seed=s)
        for s in SEEDS])
    j = sw.merge(meta, left_on=["id", "seed"], right_on=["ID", "seed"])
    bc = j[(j.source_class.astype(str).str.strip() == "bindcraft") & (j.pred_base == BC)].copy()
    bc = bc[bc.label.notna()]
    bc["label"] = bc.label.astype(int)
    allbc = j[j.source_class.astype(str).str.strip() == "bindcraft"].copy()
    return bc, allbc


def main():
    apply_style()
    bc, allbc = load()
    n_seeds = bc.seed.nunique()
    # empirical stringent boundary: where the two base calls coexist in P(bc)
    lo_bc = float(allbc.loc[allbc.pred_base == BC, "p_bc"].min())
    hi_nat = float(allbc.loc[allbc.pred_base != BC, "p_bc"].max())
    print(f"stringent (plain-rule) boundary band: P(bc) {lo_bc:.3f} - {hi_nat:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

    # ---- (a) how saturated P(bindcraft) is -------------------------------------------
    ax1.hist(bc.p_bc, bins=np.linspace(0, 1, 51), color="#9aa6b2", edgecolor="none")
    ax1.set_yscale("log")
    # The stringent (plain) rule is one-vs-one voting, NOT a P(bc) cutoff, so its boundary is
    # a BAND: the range where bindcraft and natural base calls coexist. Measured, not assumed.
    ax1.axvspan(lo_bc, hi_nat, color=STRINGENT_C, alpha=0.30, lw=0, zorder=2)
    ax1.axvline(lo_bc, color=STRINGENT_C, lw=1.1, zorder=5)
    ax1.axvline(hi_nat, color=STRINGENT_C, lw=1.1, zorder=5)
    ax1.axvline(1 - CHOSEN_T, color=RELAXED_C, lw=1.3, zorder=5)
    ax1.text(1 - CHOSEN_T - 0.03, ax1.get_ylim()[1] * 0.45,
             f"relaxed t = {CHOSEN_T}\n$P_{{bc}}\\leq${1 - CHOSEN_T:.1f}",
             ha="right", va="top", fontsize=FS["annot"], color=RELAXED_C)
    ax1.text(hi_nat + 0.03, ax1.get_ylim()[1] * 0.012,
             f"original\nstringent rule\n{lo_bc:.2f}-{hi_nat:.2f}",
             ha="left", va="bottom", fontsize=FS["annot"], color=STRINGENT_C)
    ax1.set_xlabel("P(bindcraft)", fontsize=FS["axis"])
    ax1.set_ylabel("designs (log)", fontsize=FS["axis"])
    ax1.set_title("Saturated: 98.9% sit above 0.8", fontsize=FS["title"])
    ax1.tick_params(labelsize=FS["tick"])

    # ---- (b) toxicity of the admitted tail vs the cutoff ------------------------------
    ts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
    # Per-seed rates then mean +/- SD. Pooling across seeds gives nearly the same centre
    # (14.9 vs 14.8 at t=0.2) but hides the seed-to-seed spread, which is what actually
    # limits how finely the threshold can be chosen.
    pct, sd, ns = [], [], []
    for t in ts:
        m = bc.p_bc <= (1 - t)
        per = [100 * bc[(bc.seed == s_) & m].label.mean()
               if ((bc.seed == s_) & m).sum() else np.nan for s_ in SEEDS]
        pct.append(np.nanmean(per) if np.any(~np.isnan(per)) else np.nan)
        sd.append(np.nanstd(per, ddof=1) if np.sum(~np.isnan(per)) > 1 else np.nan)
        ns.append(int(m.sum()) / n_seeds)
    base_rate = float(np.mean([100 * bc[bc.seed == s_].label.mean() for s_ in SEEDS]))

    # Past t = 1 - lo_bc the override admits nothing: the rule collapses to the stringent one.
    t_noop = 1 - lo_bc
    ax2.axvspan(t_noop, 0.78, color=STRINGENT_C, alpha=0.18, lw=0, zorder=0)
    ax2.axvline(t_noop, color=STRINGENT_C, lw=1.1, zorder=3)
    ax2.text(t_noop + 0.015, 26.5, "override is\na no-op =\nstringent\nrule",
             ha="left", va="top", fontsize=FS["annot"], color=STRINGENT_C)
    MIN_N = 5
    solid = [i for i, n in enumerate(ns) if n >= MIN_N]
    thin = [i for i, n in enumerate(ns) if 0 < n < MIN_N]
    ax2.errorbar([ts[i] for i in solid], [pct[i] for i in solid],
                 yerr=[sd[i] for i in solid], marker="o", ms=4, lw=1.4, capsize=2.5,
                 elinewidth=0.9, color=RELAXED_C, zorder=4)
    ax2.plot([ts[i] for i in thin], [pct[i] for i in thin], ls="none", marker="o", ms=4,
             mfc="white", mec=RELAXED_C, mew=1.1, zorder=4)
    ax2.plot([], [], ls="none", marker="o", ms=4, mfc="white", mec=RELAXED_C, mew=1.1,
             label=f"n < {MIN_N}/seed")
    ax2.legend(loc="lower left", fontsize=FS["legend"], frameon=False,
               handletextpad=0.4, borderpad=0.2)
    ax2.axhline(base_rate, ls="--", lw=1.0, color="#777777", zorder=2)
    ax2.text(0.06, base_rate + 0.8, f"no override ({base_rate:.1f}%)",
             ha="left", va="bottom", fontsize=FS["annot"], color="#777777")
    ax2.axvline(CHOSEN_T, color=RELAXED_C, lw=1.0, alpha=0.40, zorder=1)
    for t, y, n in zip(ts, pct, ns):
        ax2.annotate(f"{n:.0f}", (t, y), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=FS["annot"], color="#444444")
    ax2.set_xlabel("ratio threshold t   (admits $P_{bc}\\leq 1-t$)", fontsize=FS["axis"])
    ax2.set_ylabel("% experimentally toxic", fontsize=FS["axis"])
    ax2.set_title("Mean $\\pm$ SD over 5 seeds; labels = designs/seed",
                  fontsize=FS["title"])
    ax2.tick_params(labelsize=FS["tick"])
    ax2.set_ylim(0, max(base_rate, np.nanmax(np.array(pct) + np.nan_to_num(sd))) * 1.18)
    ax2.set_xlim(0.0, 0.78)

    fig.tight_layout()
    size = save_figure(fig, str(OUT), width_class="two_col")
    print(f"saved {OUT}.png at {size} in")
    print("\n  t      P_bc cut   designs/seed   % toxic (mean +/- SD over seeds)")
    for t, y, e, n in zip(ts, pct, sd, ns):
        print(f"  {t:<5}  {1 - t:<9.2f}  {n:<13.0f}  {y:.1f} +/- {e:.1f}")
    print(f"  no override                {len(bc) / n_seeds:<13.0f}  {base_rate:.1f}")


if __name__ == "__main__":
    main()
