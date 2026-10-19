#!/usr/bin/env python3
"""Experimental toxicity of the NatFilter "natural" call vs the relaxation threshold.

For every GSAF BindCraft design, at each threshold t, the design counts as natural if
    the base (plain) call is already natural,  OR  the base call is bindcraft and P(bc) <= 1-t
and we plot the fraction of that natural set that is experimentally toxic (NGS depletion:
padj < 0.05 and log2FC < -1). Mean +/- SD over the five seed models.

Two populations are drawn, and the difference between them matters:
  * ALL  -- the full library (train + test, 6,751 designs). Large n, but each seed model was
            TRAINED on ~80% of it, so these are largely in-sample predictions.
  * HELD-OUT -- each seed's own test BindCraft (~1,365/seed). Honest out-of-sample, smaller n.
The horizontal band is the no-threshold reference: toxicity of the designs the plain rule
already calls natural, with no override at all.

Run from the repo root:
    python figures/scripts/panel_nat_threshold_sweep.py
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
from data_paths import DATA_ROOT  # noqa: E402

SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
BC = 0
DATA = DATA_ROOT   # honours $TOXFILTER_DATA_ROOT; was a hardcoded lab path
SWEEP = repo / "ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity"
PRED = repo / ("ToxNatFilterPipeline/outputs_model_training_0611/seed_{s}"
               "/outputs_03_DoubleFilter_inference_p75/test_combined_all_predictions.csv")
OUT = repo / "figures/_renders_natrelaxed/panel_nat_threshold_sweep"
TS = np.round(np.arange(0.025, 0.6001, 0.025), 4)
CHOSEN_T = 0.2
ALL_C, HELD_C, BAND_C = GENERATED, "#1E4888", NATURAL


def load_all():
    """Full GSAF BindCraft library (train+test), scored by all five seeds, with NGS labels."""
    g = pd.read_csv(SWEEP / "gsaf_bindcraft_per_seed.csv.gz")
    lab = pd.concat([
        pd.read_csv(DATA / f"splits_mfix0611_seed5132026/{part}_bindcraft.csv",
                    usecols=["ID", "label"])
        for part in ("Train", "Test")], ignore_index=True).drop_duplicates("ID")
    g = g.merge(lab, left_on="id", right_on="ID", how="inner")
    return g[g.label.notna()].assign(label=lambda d: d.label.astype(int))


def load_heldout():
    """Each seed's OWN held-out test BindCraft -- out-of-sample for that seed's model."""
    t = pd.read_csv(SWEEP / "testsplits_per_seed.csv.gz")
    t = t[t.dataset == "testsplits"]
    meta = pd.concat([
        pd.read_csv(str(PRED).format(s=s), usecols=["ID", "source_class", "label"]).assign(seed=s)
        for s in SEEDS])
    j = t.merge(meta, left_on=["id", "seed"], right_on=["ID", "seed"])
    j = j[(j.source_class.astype(str).str.strip() == "bindcraft") & (j.label.notna())]
    return j.assign(label=lambda d: d.label.astype(int))


def curve(df):
    """Per-seed % toxic among the natural call, at each t -> (mean, sd, n_per_seed)."""
    mean, sd, ns = [], [], []
    for t in TS:
        per, cnt = [], []
        for s in SEEDS:
            g = df[df.seed == s]
            nat = (g.pred_base != BC) | (g.p_bc <= 1 - t)
            cnt.append(int(nat.sum()))
            per.append(100 * g.loc[nat, "label"].mean() if nat.sum() else np.nan)
        mean.append(np.nanmean(per)); sd.append(np.nanstd(per, ddof=1)); ns.append(np.mean(cnt))
    return np.array(mean), np.array(sd), np.array(ns)


def baseline(df):
    """No override at all: % toxic among designs the plain rule already calls natural."""
    per = []
    for s in SEEDS:
        g = df[df.seed == s]
        nat = g.pred_base != BC
        per.append(100 * g.loc[nat, "label"].mean() if nat.sum() else np.nan)
    n = np.mean([int((df[df.seed == s].pred_base != BC).sum()) for s in SEEDS])
    return np.nanmean(per), np.nanstd(per, ddof=1), n


def main():
    apply_style()
    allg, held = load_all(), load_heldout()
    print(f"full library: {allg.id.nunique():,} labelled designs x {len(SEEDS)} seeds")
    print(f"held-out    : {held.groupby('seed').id.nunique().mean():.0f} labelled designs/seed")

    m_a, s_a, n_a = curve(allg)
    m_h, s_h, n_h = curve(held)
    b_a, bsd_a, bn_a = baseline(allg)
    b_h, bsd_h, bn_h = baseline(held)
    lib_rate = np.mean([100 * allg[allg.seed == s].label.mean() for s in SEEDS])

    fig, ax = plt.subplots(figsize=(5.6, 3.2))

    # no-threshold reference band (full library)
    ax.axhspan(b_a - bsd_a, b_a + bsd_a, color=BAND_C, alpha=0.22, lw=0, zorder=1)
    ax.axhline(b_a, color=BAND_C, lw=1.2, zorder=3)
    ax.text(TS[0], b_a - bsd_a - 0.5, f"no threshold (plain rule): {b_a:.1f}%, n={bn_a:.0f}/seed",
            ha="left", va="top", fontsize=FS["annot"], color=BAND_C)

    # whole-library toxicity rate, for scale
    ax.axhline(lib_rate, ls="--", lw=1.0, color="#777777", zorder=2)
    ax.text(TS[0], lib_rate + 0.4, f"all BindCraft designs ({lib_rate:.1f}%)",
            ha="left", va="bottom", fontsize=FS["annot"], color="#777777")

    ax.fill_between(TS, m_a - s_a, m_a + s_a, color=ALL_C, alpha=0.18, lw=0, zorder=4)
    ax.plot(TS, m_a, color=ALL_C, lw=1.6, zorder=6, label=f"train+test ({n_a[-1]:.0f}-{n_a[0]:.0f} natural/seed)")
    ax.fill_between(TS, m_h - s_h, m_h + s_h, color=HELD_C, alpha=0.15, lw=0, zorder=4)
    ax.plot(TS, m_h, color=HELD_C, lw=1.6, ls="--", zorder=6,
            label=f"held-out only ({n_h[-1]:.0f}-{n_h[0]:.0f} natural/seed)")

    ax.axvline(CHOSEN_T, color=ALL_C, lw=1.0, alpha=0.40, zorder=2)
    ax.text(CHOSEN_T + 0.008, ax.get_ylim()[1], f"t={CHOSEN_T}", ha="left", va="top",
            fontsize=FS["annot"], color=ALL_C)

    ax.set_xlabel("relaxation threshold t   (natural if $P_{bc}\\leq 1-t$)", fontsize=FS["axis"])
    ax.set_ylabel("% experimentally toxic\namong the natural call", fontsize=FS["axis"])
    ax.set_title("Toxicity of the natural set vs relaxation (mean $\\pm$ SD, 5 seeds)",
                 fontsize=FS["title"])
    ax.tick_params(labelsize=FS["tick"])
    ax.legend(fontsize=FS["legend"], frameon=False, loc="lower right",
              handlelength=1.6, borderpad=0.2)
    ax.set_xlim(0, TS[-1] + 0.01)

    fig.tight_layout()
    size = save_figure(fig, str(OUT), width_class="intermediate")
    print(f"saved {OUT}.png at {size} in\n")
    print(f"  no-threshold baseline: all={b_a:.1f}+/-{bsd_a:.1f} (n={bn_a:.0f}/seed)   "
          f"held-out={b_h:.1f}+/-{bsd_h:.1f} (n={bn_h:.0f}/seed)")
    print(f"  whole-library toxic rate: {lib_rate:.1f}%\n")
    print("     t   all %tox +/- SD  (n/seed)   held-out %tox +/- SD  (n/seed)")
    for i, t in enumerate(TS):
        if round(t * 1000) % 50 == 0:
            print(f"  {t:.3f}  {m_a[i]:6.1f} +/- {s_a[i]:4.1f}  ({n_a[i]:6.0f})   "
                  f"{m_h[i]:6.1f} +/- {s_h[i]:4.1f}  ({n_h[i]:5.0f})")


if __name__ == "__main__":
    main()
