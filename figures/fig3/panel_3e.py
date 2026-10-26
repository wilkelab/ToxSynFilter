"""Figure 3e as a GridSpec panel: labeled-BindCraft toxicity through the filter stages.

Same data and statistics as figures/scripts/panel_toxicity_funnel_5seed.py -- that module is
imported rather than copied -- but drawn into an axes supplied by the caller, so the composite
figure owns the layout. Nothing here resizes the axes it is given.
"""
import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np
from scipy import stats

from figures.figure_style import FS
from figures.ggplot_theme import ggplot_panel
from figures.scripts.panel_toxicity_funnel_5seed import (  # noqa: E402
    DEF_SEEDS, RNG_SEED, STAGE_EDGE, STAGE_FILL, STAGE_LABEL, STAGE_ORDER,
    draw_bracket, per_seed_pct_toxic, predictions_path, stars)

X_AXIS_TITLE = "% toxic\n(labeled BindCraft)"

# Bracket geometry in data units, measured right of the longest bar: inner bracket for
# all -> ToxFilter pass, outer for all -> double-pass, then room for the outer star.
BRACKET_INNER_PAD, BRACKET_OUTER_PAD, BRACKET_ARM, STAR_PAD = 2.5, 6.5, 0.8, 5.0
LABEL_PAD = 2.0


def _stats():
    """Per-stage mean % toxic, SD error offsets, the per-seed values, and the two p-values.

    One value per seed per stage; seeds whose prediction table is absent are skipped. The
    low error offset is capped at the mean so the left whisker stops at 0.
    """
    pct = {s: [] for s in STAGE_ORDER}
    for seed in DEF_SEEDS:
        if not predictions_path(seed).exists():
            print(f"  MISSING predictions for seed {seed}; skipping.", file=sys.stderr)
            continue
        res = per_seed_pct_toxic(seed)
        for s in STAGE_ORDER:
            pct[s].append(res[s][0])

    means = {s: float(np.mean(pct[s])) for s in STAGE_ORDER}
    sd = {s: float(np.std(pct[s], ddof=1)) for s in STAGE_ORDER}
    err = {s: (min(means[s], sd[s]), sd[s]) for s in STAGE_ORDER}
    # one-sided paired Wilcoxon, H1: the filtered group is less toxic than the unfiltered pool
    pvals = {s: float(stats.wilcoxon(pct[s], pct["all"], alternative="less",
                                     zero_method="wilcox").pvalue)
             for s in ("tox_pass", "double")}
    return means, err, pct, pvals


def draw(ax):
    means, err, pct, pvals = _stats()
    # Reverse the row positions so the funnel reads downward.
    ypos = np.arange(len(STAGE_ORDER))[::-1]
    vals = [means[s] for s in STAGE_ORDER]

    ax.barh(ypos, vals, height=0.62,
            color=[STAGE_FILL[s] for s in STAGE_ORDER],
            edgecolor=[STAGE_EDGE[s] for s in STAGE_ORDER],
            linewidth=0.6, zorder=2)
    ax.errorbar(vals, ypos, xerr=[[err[s][0] for s in STAGE_ORDER],
                                  [err[s][1] for s in STAGE_ORDER]],
                fmt="none", ecolor="black", elinewidth=0.8, capsize=2.5, zorder=4)

    # One open circle per seed, jittered vertically off a fixed RNG seed so renders repeat
    # and seeds with near-equal values stay distinguishable.
    rng = np.random.default_rng(RNG_SEED)
    for i, s in enumerate(STAGE_ORDER):
        ax.scatter(pct[s], ypos[i] + rng.uniform(-0.13, 0.13, size=len(pct[s])),
                   s=16, color="white", edgecolor="black", linewidth=0.6, zorder=5)

    base_rate = means["all"]
    ax.axvline(base_rate, ls="--", lw=0.8, color="#999999", zorder=1)
    ax.text(base_rate, len(STAGE_ORDER) - 0.5, f"base rate {base_rate:.0f}%",
            ha="center", va="bottom", fontsize=FS["annot"], color="#666666")

    x_data_max = max(max(pct[s]) for s in STAGE_ORDER)
    row = {s: ypos[i] for i, s in enumerate(STAGE_ORDER)}
    draw_bracket(ax, row["all"], row["tox_pass"], x_data_max + BRACKET_INNER_PAD,
                 BRACKET_ARM, stars(pvals["tox_pass"]))
    draw_bracket(ax, row["all"], row["double"], x_data_max + BRACKET_OUTER_PAD,
                 BRACKET_ARM, stars(pvals["double"]))

    ax.set_yticks(ypos)
    ax.set_ylim(-0.55, len(STAGE_ORDER) - 0.05)   # headroom for the base-rate label
    # margins(x=0) as well as the limit: a later autoscale re-pads the bar bases otherwise.
    ax.set_xlim(0, x_data_max + BRACKET_OUTER_PAD + STAR_PAD)
    ax.margins(x=0)
    # Gridlines only at the x breaks, as a plotnine horizontal bar chart draws them: a line
    # through each bar's own row would cut the bar in half.
    ggplot_panel(ax, grid="x")
    # Open the box on the two sides no bar or whisker reaches, so the significance brackets
    # drawn to the right of the longest bar are not boxed in by a line they overhang.
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # Size tick labels from FS; paper.mplstyle's own default is one point smaller.
    ax.set_yticklabels([STAGE_LABEL[s] for s in STAGE_ORDER], fontsize=FS["tick"])
    ax.set_xlabel(X_AXIS_TITLE, fontsize=FS["axis"], labelpad=LABEL_PAD)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style

    apply_style()
    fig = plt.figure(figsize=(3.5, 2.5))
    ax = fig.add_axes([0.28, 0.30, 0.40, 0.56])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    out = _repo / "outputs_std_explore/FIGS/panel_3e.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    assert np.allclose(before, after), f"draw() resized the axes it was given: {before} -> {after}"
    print(f"before {before}\nafter  {after}\nsaved  {out}")
    m, e, p, pv = _stats()
    for s in STAGE_ORDER:
        print(f"  {s:9s} mean%tox={m[s]:6.2f}  err=[-{e[s][0]:.2f},+{e[s][1]:.2f}]  "
              f"per-seed={[round(v, 1) for v in p[s]]}")
    print(f"  wilcoxon vs all: tox_pass p={pv['tox_pass']:.4g} ({stars(pv['tox_pass'])}); "
          f"double p={pv['double']:.4g} ({stars(pv['double'])})")
