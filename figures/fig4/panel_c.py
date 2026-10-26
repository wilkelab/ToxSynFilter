"""Figure 4c: monoculture OD600 growth curves for BindCraft, RFdiffusion3 and BoltzGen.

Draws into an axes supplied by the caller and never moves it: the parent axes is only a
rectangle, subdivided into one inset sub-axes per design method.
"""
from __future__ import annotations

import sys
from pathlib import Path

_repo = next(p for p in Path(__file__).resolve().parents
             if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(_repo))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from colors import ENRICHED, TOXIC
from figures.figure_style import FS
from figures.ggplot_theme import GG, ggplot_legend, ggplot_panel, ggplot_strip

TIDY_DIR = _repo / "validation/monoculture/Plotting_monoculture"

# (tidy subdirectory, strip label); list order is left-to-right.
DATASETS = [("BC", "BindCraft"), ("RFD3", "RFdiffusion3"), ("BoltzGen", "BoltzGen")]

# One colony (trial 1) of the induced arm (treatment M2), the arm where an
# induction-dependent growth burden can appear.
TRIAL, TREATMENT = 1, "M2"
TMAX_H = 12.0
TMAX_TOL_H = 1.0 / 60.0   # keeps the nominal 12 h read, whose timestamp drifts past 12.0
ERRORBAR_EVERY = 4        # one error bar per hour at the 15-minute read interval
XTICKS = [0, 4, 8, 12]

# Model prediction for each construct, as stored in construct_class.
CLASS_COLORS = {"Nontoxic and natural": ENRICHED, "Toxic": TOXIC}
# sample_type -> (legend label, colour); both controls are drawn dashed.
CONTROLS = {"GFP": ("Positive control", "#000000"),
            "blank": ("Blank (media)", "#7F7F7F")}

# The construct curves carry the result; the two controls sit behind them, so they stay a
# fixed fraction of the shared weight instead of becoming a second constant.
LW = GG["data_line"]
CTRL_LW = GG["data_line"] * 0.6


def _means() -> pd.DataFrame:
    """Mean OD600 and SD over each construct's technical wells, per dataset and timepoint."""
    frames = []
    for sub, label in DATASETS:
        hits = sorted((TIDY_DIR / sub).glob("*_od_tidy.csv"))
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one *_od_tidy.csv in {TIDY_DIR / sub}, "
                                    f"found {len(hits)}")
        d = pd.read_csv(hits[0], usecols=["trial", "treatment", "time_h", "OD600",
                                          "construct_id", "construct_class", "sample_type"])
        d = d[(d["trial"] == TRIAL) & (d["treatment"] == TREATMENT)
              & (d["time_h"] <= TMAX_H + TMAX_TOL_H)]
        frames.append(d.assign(dataset=label))
    keys = ["dataset", "construct_id", "construct_class", "sample_type", "time_h"]
    g = (pd.concat(frames, ignore_index=True).groupby(keys, observed=True)
         .agg(od=("OD600", "mean"), sd=("OD600", "std")).reset_index())
    return g.fillna({"sd": 0.0})


def _series(sub, d: pd.DataFrame, color: str, dashed: bool, keep) -> None:
    d = d.sort_values("time_h")
    lw = CTRL_LW if dashed else LW
    sub.plot(d["time_h"], d["od"], color=color, lw=lw, ls="--" if dashed else "-")
    e = d[d["time_h"].isin(keep)]
    sub.errorbar(e["time_h"], e["od"], yerr=e["sd"], fmt="none", ecolor=color,
                 elinewidth=lw * 0.5, capsize=0.8, alpha=0.75)


def draw(ax):
    g = _means()
    keep = np.sort(g["time_h"].unique())[::ERRORBAR_EVERY]
    pad = 0.04 * float((g["od"] + g["sd"]).max() - (g["od"] - g["sd"]).min())
    ylim = (float((g["od"] - g["sd"]).min()) - pad, float((g["od"] + g["sd"]).max()) + pad)

    ax.set_axis_off()                       # the parent is a rectangle, not a plot
    # Sub-axes fill the parent, so the facet gap and the strip height are asked for as
    # fractions of it; both are converted from the inch-valued theme constants.
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    gap = GG["panel_gap"] * fig_w / (pos.width * fig_w)
    strip_h = GG["strip_h_in"] / (pos.height * fig_h)
    width = (1.0 - 2 * gap) / 3
    for i, (_, label) in enumerate(DATASETS):
        sub = ax.inset_axes([i * (width + gap), 0.0, width, 1.0])
        d = g[g["dataset"] == label]
        for _, c in d[d["sample_type"] == "construct"].groupby("construct_id"):
            _series(sub, c, CLASS_COLORS[c["construct_class"].iloc[0]], False, keep)
        for stype, (_, color) in CONTROLS.items():
            _series(sub, d[d["sample_type"] == stype], color, True, keep)

        sub.set_ylim(*ylim)
        sub.set_xticks(XTICKS)
        sub.set_yticks([0.0, 0.5, 1.0])
        ggplot_panel(sub)
        sub.tick_params(labelleft=(i == 0))
        if i == 0:
            sub.set_ylabel("OD$_{600}$", fontsize=FS["axis"], labelpad=2)
        if i == 1:
            sub.set_xlabel("Time (h)", fontsize=FS["axis"])

        ggplot_strip(sub, label, h=strip_h)

    handles = [Line2D([], [], color=CLASS_COLORS[c], lw=LW, label=c)
               for c in ("Nontoxic and natural", "Toxic")]
    handles += [Line2D([], [], color=col, lw=CTRL_LW, ls="--", label=lab)
                for lab, col in CONTROLS.values()]
    ggplot_legend(ax, handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  handlelength=1.4)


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
    out = _repo / "outputs_std_explore/F4/panel_c.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)
    after = ax.get_position().bounds
    print("before", before, "\nafter ", after)
    assert before == after, "draw() resized the axes it was given"
    print("wrote", out)
