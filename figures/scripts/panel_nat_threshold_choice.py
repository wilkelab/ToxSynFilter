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

SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
BC = 0
SWEEP = repo / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity/testsplits_per_seed.csv.gz"
PRED = repo / ("ToxNatFilterPipeline/outputs_model_training_0611/seed_{s}"
               "/outputs_03_DoubleFilter_inference_p75/test_combined_all_predictions.csv")
OUT = repo / "figures/_renders_natrelaxed/panel_nat_threshold_choice"
CHOSEN_T = 0.2


def load():
    sw = pd.read_csv(SWEEP)
    sw = sw[sw.dataset == "testsplits"]
    meta = pd.concat([
        pd.read_csv(str(PRED).format(s=s),
                    usecols=["ID", "source_class", "label", "pred_tox_bcmodel"]).assign(seed=s)
        for s in SEEDS])
    j = sw.merge(meta, left_on=["id", "seed"], right_on=["ID", "seed"])
    bc = j[(j.source_class.astype(str).str.strip() == "bindcraft") & (j.pred_base == BC)].copy()
    bc = bc[bc.label.notna()]
    bc["label"] = bc.label.astype(int)
    return bc


def main():
    apply_style()
    bc = load()
    n_seeds = bc.seed.nunique()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

    # ---- (a) how saturated P(bindcraft) is -------------------------------------------
    ax1.hist(bc.p_bc, bins=np.linspace(0, 1, 51), color="#9aa6b2", edgecolor="none")
    ax1.set_yscale("log")
    ax1.axvline(1 - CHOSEN_T, color="#9a4cb2", lw=1.3, zorder=5)
    ax1.text(1 - CHOSEN_T - 0.03, ax1.get_ylim()[1] * 0.45,
             f"t = {CHOSEN_T}\n$P_{{bc}}\\leq${1 - CHOSEN_T:.1f}",
             ha="right", va="top", fontsize=FS["annot"], color="#9a4cb2")
    ax1.set_xlabel("P(bindcraft)", fontsize=FS["axis"])
    ax1.set_ylabel("designs (log)", fontsize=FS["axis"])
    ax1.set_title("Saturated: 98.9% sit above 0.8", fontsize=FS["title"])
    ax1.tick_params(labelsize=FS["tick"])

    # ---- (b) toxicity of the admitted tail vs the cutoff ------------------------------
    ts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    pct, ns = [], []
    for t in ts:
        m = bc.p_bc <= (1 - t)
        pct.append(100 * bc.loc[m, "label"].mean() if m.sum() else np.nan)
        ns.append(int(m.sum()) / n_seeds)
    base_rate = 100 * bc.label.mean()

    ax2.plot(ts, pct, marker="o", ms=4, lw=1.4, color="#9a4cb2", zorder=4)
    ax2.axhline(base_rate, ls="--", lw=1.0, color="#777777", zorder=2)
    ax2.text(0.505, base_rate + 0.6, f"no override ({base_rate:.1f}%)",
             ha="right", va="bottom", fontsize=FS["annot"], color="#777777")
    ax2.axvline(CHOSEN_T, color="#9a4cb2", lw=1.0, alpha=0.35, zorder=1)
    for t, y, n in zip(ts, pct, ns):
        ax2.annotate(f"{n:.0f}", (t, y), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=FS["annot"], color="#444444")
    ax2.set_xlabel("ratio threshold t   (admits $P_{bc}\\leq 1-t$)", fontsize=FS["axis"])
    ax2.set_ylabel("% experimentally toxic", fontsize=FS["axis"])
    ax2.set_title("Elbow at t = 0.2; labels = designs/seed", fontsize=FS["title"])
    ax2.tick_params(labelsize=FS["tick"])
    ax2.set_ylim(0, max(base_rate, np.nanmax(pct)) * 1.25)
    ax2.margins(x=0.08)

    fig.tight_layout()
    size = save_figure(fig, str(OUT), width_class="two_col")
    print(f"saved {OUT}.png at {size} in")
    print("\n  t      P_bc cut   designs/seed   % toxic")
    for t, y, n in zip(ts, pct, ns):
        print(f"  {t:<5}  {1 - t:<9.2f}  {n:<13.0f}  {y:.1f}")
    print(f"  no override                {len(bc) / n_seeds:<13.0f}  {base_rate:.1f}")


if __name__ == "__main__":
    main()
