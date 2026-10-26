"""Figure 5d: monoculture growth of SolubleMPNN rescue variants and their toxic parents.

Draws into an axes supplied by the caller and never moves it: the parent axes is only a
rectangle, subdivided into one inset sub-axes per parent family.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

# The plotnine producer of this panel. Importing it keeps the family labels, the
# temperature colour ladder and the run-level averaging in one place instead of a copy.
RESCUE_DIR = _repo / "validation/monoculture/Plotting_monoculture/Rescue"
sys.path.insert(0, str(RESCUE_DIR))

import numpy as np                                     # noqa: E402
import pandas as pd                                    # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402

import plot_monoculture_rescue as R                    # noqa: E402
from figures.figure_style import FS                    # noqa: E402
from figures.ggplot_theme import GG, ggplot_legend, ggplot_panel, ggplot_strip  # noqa: E402

G = R.G     # control styling and the uninduced/induced labels, shared with the other panels

# Per-well OD600 readings of both rescue runs. Read only -- nothing is re-measured here.
TIDY = RESCUE_DIR / "pooled/rescue_pooled_tidy.csv"

# Parent design IDs, left sub-axes first; STRIP_LABEL turns each into a strip title.
FAMILIES = ["T01A1011", "T01A1470"]

ERRORBAR_EVERY = 4   # one error bar per hour at the 15-minute read interval
XTICKS = [0, 4, 8, 12]
DATA_LW = GG["data_line"]     # variant and parent curves
LW = GG["data_line"] * 0.6    # the two controls, kept subordinate to the data curves
# Without a gap the last tick of the left facet and the first of the right read as one
# number, so "12" beside "0" becomes "120".
GAP = 0.06           # space between the sub-axes, as a fraction of the parent width
# Each facet is about an inch wide here, where "Moderate NGS Depletor" on one line would
# run past its own strip, so both titles use the producer's two-line wording.
STRIP_LABEL = R.STD_FAMILY_LABEL
LEGEND_KW = dict(alignment="left", handletextpad=0.4, labelspacing=0.35, handlelength=1.4)
LEGEND_GAP = 0.056   # blank axes fraction between the control block and the temperature block,
                     # set so the rendered gap matches the one between panel B's two blocks


def strip_height_in() -> float:
    """Inches of facet strip this panel draws above the rectangle it is handed.

    A neighbouring panel asks for this to grow its own plot box to the full height this
    one occupies on the page, strip titles included.
    """
    return GG["strip_h_in"] * max(1 + lab.count("\n") for lab in STRIP_LABEL.values())


def _stack_legends(ax, upper, lower, top):
    """Centre the two legend blocks, as one stack, on the panel's visible height.

    ``top`` is where the panel ends in axes fraction, above 1.0 because the facet strips
    sit on top of the sub-axes. Measuring the two blocks is what keeps the long
    temperature list from dragging the pair down below the curves.
    """
    renderer = ax.get_figure().canvas.get_renderer()
    span = ax.get_window_extent().height
    h_up, h_low = (lg.get_window_extent(renderer).height / span for lg in (upper, lower))
    y = top / 2 + (LEGEND_GAP + h_low - h_up) / 2
    upper.set_bbox_to_anchor((1.02, y), transform=ax.transAxes)
    lower.set_bbox_to_anchor((1.02, y - LEGEND_GAP), transform=ax.transAxes)


def _induced() -> pd.DataFrame:
    """Induced wells to the 12 h cutoff, averaged within each run and then across runs.

    `err` is the SEM across the two run means, which at n=2 is half the gap between them.
    """
    tidy = pd.read_csv(TIDY)
    tidy = tidy[tidy["time_h"] <= R.TMAX_H].copy()
    tidy["condition"] = tidy["treatment"].map(G.CONDITION_LABEL)
    tidy = tidy[tidy["condition"] == G.CONDITION_LABEL["M2"]]
    return R.build_means_trial_unit(tidy, "OD600", "sem")


def _by_temperature(con: pd.DataFrame):
    """Key each construct by its sampling temperature; parents form their own category.

    Returns the constructs, a colour per category, and the categories in legend order.
    """
    rescued = con["construct_class"] == R.CLASS_RESCUED
    con = con[~(rescued & con["mpnn_temperature"].isna())].copy()
    rescued = con["construct_class"] == R.CLASS_RESCUED
    con["temp_key"] = np.where(
        rescued,
        con["mpnn_temperature"].map(lambda t: R.temp_label(t) if t == t else ""),
        R.CLASS_PARENT)

    present = [t for t in R.TEMP_LABELS if t in set(con.loc[rescued, "temp_key"])]
    ramp = R.temp_colors(R.settings())
    colors = {R.CLASS_PARENT: R.TEMP_PARENT_COLOR, **{t: ramp[t] for t in present}}
    return con, colors, [*reversed(present), R.CLASS_PARENT]


def _curve(sub, d, color, lw, dashed, keep) -> None:
    """One mean curve, with an error bar on each timepoint in `keep`."""
    d = d.sort_values("time_h")
    sub.plot(d["time_h"], d["od"], color=color, lw=lw, ls="--" if dashed else "-")
    e = d[d["time_h"].isin(keep)]
    sub.errorbar(e["time_h"], e["od"], yerr=e["err"], fmt="none", ecolor=color,
                 elinewidth=lw * 0.5, capsize=0.8, alpha=0.75)


def draw(ax):
    con, ctl = R.split_series(_induced())
    con, colors, legend_order = _by_temperature(con)
    keep = np.sort(con["time_h"].unique())[::ERRORBAR_EVERY]

    drawn = pd.concat([con, ctl], ignore_index=True)
    pad = 0.04 * float(drawn["ymax"].max() - drawn["ymin"].min())
    ylim = (float(drawn["ymin"].min()) - pad, float(drawn["ymax"].max()) + pad)

    ax.set_axis_off()                   # the parent is a rectangle, not a plot
    width = (1.0 - GAP) / len(FAMILIES)
    for i, family in enumerate(FAMILIES):
        sub = ax.inset_axes([i * (width + GAP), 0.0, width, 1.0])
        for _, c in con[con["family"] == family].groupby("construct_id"):
            _curve(sub, c, colors[c["temp_key"].iloc[0]], DATA_LW, False, keep)
        for name in G.CTRL_ORDER:
            _curve(sub, ctl[ctl["display"] == name], G.CTRL[name]["color"], LW, True, keep)

        ggplot_panel(sub)
        sub.set_ylim(*ylim)
        sub.set_xticks(XTICKS)
        sub.tick_params(labelleft=(i == 0))
        if i == 0:
            sub.set_ylabel("OD$_{600}$", fontsize=FS["axis"])
            sub.set_xlabel("Time (h)", fontsize=FS["axis"])
            # One x title for both facets: matplotlib keeps this x and still drops the
            # label below the tick labels by itself.
            sub.xaxis.label.set_x(0.5 / width)

        label = STRIP_LABEL[family]
        # One strip row per line of the title, so a two-line title is not clipped.
        sub_h_in = sub.get_position().height * ax.get_figure().get_size_inches()[1]
        ggplot_strip(sub, label,
                     h=GG["strip_h_in"] * (1 + label.count("\n")) / sub_h_in)

    # Two blocks that grow away from a shared split point, so neither can run into the
    # other at whatever height the layout gives this panel.
    controls = [Line2D([], [], color=G.CTRL[n]["color"], lw=LW, ls="--",
                       label=G.CTRL[n]["label"]) for n in G.CTRL_ORDER]
    ctrl_key = ggplot_legend(ax, handles=controls, loc="lower left",
                             bbox_to_anchor=(1.02, 0.5), **LEGEND_KW)
    ax.add_artist(ctrl_key)
    temps = [Line2D([], [], color=colors[key], lw=DATA_LW, label=lab)
             for key, lab in zip(legend_order,
                                 R.temperature_legend_labels(legend_order))]
    temp_key = ggplot_legend(ax, handles=temps, title=R.TEMP_LEGEND_TITLE, loc="upper left",
                             bbox_to_anchor=(1.02, 0.5), **LEGEND_KW)
    rect_h_in = ax.get_position().height * ax.get_figure().get_size_inches()[1]
    _stack_legends(ax, ctrl_key, temp_key, top=1.0 + strip_height_in() / rect_h_in)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures.figure_style import apply_style, save_figure, std_axes, std_size, std_stem

    apply_style()
    # std_axes puts the axes on FIG_STD_PANEL before anything draws. This panel measures its
    # own box twice -- for the facet strips and for the legend stack -- so a rectangle pinned
    # after the draw would leave both sized for a box that no longer exists.
    fig = plt.figure(figsize=std_size() or (6.5, 2.6))
    ax = std_axes(fig, [0.10, 0.22, 0.55, 0.62])
    before = ax.get_position().bounds
    draw(ax)
    fig.canvas.draw()
    after = ax.get_position().bounds
    assert np.allclose(before, after), "draw() resized the axes it was given"
    out = _repo / "outputs_std_explore/FIGS/panel_5d"
    w, h = save_figure(fig, out, target_w_in=fig.get_size_inches()[0])
    print(f"wrote {std_stem(out)}.png  canvas {w} x {h} in")
