"""Figure 5c: how many SolubleMPNN variants survive each rescue filter, by sampling temperature.

Draws into an axes supplied by the caller and never moves or resizes it, so the plot box
stays where the figure layout put it and lines up with the other panels.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import pandas as pd                                    # noqa: E402
from matplotlib.patches import Patch                   # noqa: E402
from matplotlib.ticker import PercentFormatter     # noqa: E402

from figures.figure_style import FS                    # noqa: E402
from figures.ggplot_theme import ggplot_legend, ggplot_panel  # noqa: E402

# Tracked survivor counts per rescue parent and sampling temperature. Read only -- no
# model is loaded and no variant is re-scored here.
FUNNEL = _repo / "ToxNatFilterPipeline/outputs/rescue_funnel/funnel_per_temperature_canonical.csv"

PARENTS = ["T01A1011", "T01A1470"]
# Stored temperature -> tick label, in plotting order. The funnel table also holds a
# T=100 run, which this panel leaves out.
TEMP_LABEL = {"0.3": "0.3", "0.5": "0.5", "0.7": "0.7",
              "1.0": "1.0", "10.0": "10"}
# Filter stage -> (survivor-count column, bar fill); list order is left to right in a group.
STAGES = [("ToxFilter", "n_toxfilter_pass", "#B7C9DE"),
          ("Tox+Nat", "n_doublefilter_pass", "#00BFC4"),
          ("Tox+Nat+AF2", "n_af2_pass", "#1F4E79")]

DODGE = 0.8 / len(STAGES)    # centre-to-centre spacing of the bars within one temperature
BAR_W = 0.72 / len(STAGES)   # leaves a hairline between neighbouring bars
# Half again the 100% the tallest bar can reach, so the bars fill the lower two thirds and
# the legend sits in the empty top third instead of beside the panel.
Y_MAX = 1.5
Y_TICKS = [0.0, 0.25, 0.5, 0.75, 1.0]   # nothing above 100% is a meaningful survival rate
EDGE_LW = 0.3


def _survival():
    """Per-parent survival fractions and their mean/SD, one row per temperature and stage.

    Each parent contributes one fraction per stage (survivors / variants generated), so the
    SD is the spread between the two rescue parents, not a within-parent estimate.
    """
    d = pd.read_csv(FUNNEL)
    d["temperature"] = d["temperature"].astype(str)
    d = d[d["parent_identifier"].isin(PARENTS) & d["temperature"].isin(TEMP_LABEL)]
    counts = [col for _, col, _ in STAGES]
    agg = d.groupby(["parent_identifier", "temperature"], as_index=False)[
        ["n_generated"] + counts].max()
    for stage, col, _ in STAGES:
        agg[stage] = agg[col] / agg["n_generated"]
    long = agg.melt(id_vars=["parent_identifier", "temperature"],
                    value_vars=[s for s, _, _ in STAGES],
                    var_name="stage", value_name="frac")
    summ = long.groupby(["temperature", "stage"], as_index=False)["frac"].agg(
        mean="mean", sd="std")
    return summ.fillna({"sd": 0.0}), long


def draw(ax):
    summ, long = _survival()
    temps = [t for t in TEMP_LABEL if t in set(summ["temperature"])]
    xs = range(len(temps))

    ggplot_panel(ax)

    for i, (stage, _, fill) in enumerate(STAGES):
        off = (i - (len(STAGES) - 1) / 2) * DODGE
        s = summ[summ["stage"] == stage].set_index("temperature").reindex(temps)
        bx = [x + off for x in xs]
        ax.bar(bx, s["mean"], width=BAR_W, color=fill, edgecolor="black",
               linewidth=EDGE_LW, label=stage)
        ax.errorbar(bx, s["mean"], yerr=s["sd"], fmt="none", ecolor="black",
                    elinewidth=0.5, capsize=1.5, capthick=0.5)

        # One open circle per parent, so a mean sitting between two very different parents
        # cannot be read as a shared value.
        p = long[long["stage"] == stage]
        px = [temps.index(t) + off for t in p["temperature"]]
        ax.plot(px, p["frac"], marker="o", linestyle="none", markersize=2.4,
                markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.4,
                zorder=5)

    ax.margins(y=0)                      # without this the next autoscale re-pads the base
    ax.set_ylim(0, Y_MAX)                # bars sit flush on the x axis
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks(Y_TICKS)

    ax.set_xticks(list(xs))
    ax.set_xticklabels([TEMP_LABEL[t] for t in temps])
    ax.set_xlim(-0.5, len(temps) - 0.5)
    ax.set_xlabel("MPNN sampling temperature", fontsize=FS["axis"])
    ax.set_ylabel("% of generated variants surviving", fontsize=FS["axis"])

    handles = [Patch(facecolor=fill, edgecolor="black", linewidth=EDGE_LW, label=stage)
               for stage, _, fill in STAGES]
    ggplot_legend(ax, handles=handles, title="Filter Stage", loc="upper left",
                  borderaxespad=0.5, handlelength=1.2, alignment="left")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style, save_figure, std_axes, std_size, std_stem

    apply_style()
    # std_axes puts the axes on FIG_STD_PANEL before anything draws, so a standalone render
    # lands on the same rectangle the Figure 5 layout hands this panel.
    fig = plt.figure(figsize=std_size() or (3.5, 2.5))
    ax = std_axes(fig, [0.28, 0.30, 0.40, 0.56])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    assert before == after, "draw() resized the axes it was given"
    out = _repo / "outputs_std_explore/FIGS/panel_5c"
    w, h = save_figure(fig, out, target_w_in=fig.get_size_inches()[0])
    print(f"wrote {std_stem(out)}.png  canvas {w} x {h} in")
