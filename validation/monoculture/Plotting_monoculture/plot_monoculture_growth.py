#!/usr/bin/env python3
"""Shared plotting code for replicate-averaged monoculture OD600 panels coloured
by NGS depletion class.

Library only -- there is no CLI here. The callers are plot_monoculture_combined.py
(Figure 1c), plot_monoculture_subset.py, plot_monoculture_three_datasets.py,
RFD3/plot_monoculture_rfd3.py and Rescue/plot_monoculture_rescue.py; they parse
their own arguments and pass the resulting namespace to the functions below.
Inputs are tidy_monoculture_od.py / .R output. GFP and blanks get separate
control colours; `args.value` selects raw or blank-corrected OD.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as p9

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                   # .../ToxicityFilter_mfix
sys.path.insert(0, str(REPO))
from figures.plotnine_style import paper_theme  # noqa: E402
from colors import TOXIC, NONTOXIC, ENRICHED  # noqa: E402

DEFAULT_TIDY = HERE / "monoculture_odtrial2_tidy.csv"

# ---------------------------------------------------------------------------
# ASSUMPTION: M2 is the induced arm. Evidence, not documentation: M2 has lower
# median growth (mu_max 0.87 vs 1.38 /h, max OD 1.25 vs 1.59) and the DESeq2
# contrast scores depletion in M2. Flip these two strings if that is backwards.
CONDITION_LABEL = {"M1": "Uninduced", "M2": "Induced"}
CONDITION_ORDER = ["Uninduced", "Induced"]

# Constructs dropped from the figure only -- they stay in the tidy table. Override with
# --exclude ID [ID ...], or pass a bare --exclude to plot everything.
#EXCLUDE_CONSTRUCTS = ["T08A0122", "T04A0949"]
EXCLUDE_CONSTRUCTS = []

# Control colours, deliberately outside the 3-class palette
CTRL = {
    "GFP":           {"color": "#000000", "linetype": "dashed",  "label": "Positive control"},
    "Blank (media)": {"color": "#7F7F7F", "linetype": "dashed", "label": "Blank (media)"},
}
CTRL_ORDER = ["GFP", "Blank (media)"]

# Binary NGS toxicity call (padj < 0.05 & log2FC < -1), palette from the repo colors.py.
# No figure here uses it any more -- it survives because split_series still carries the
# `tox` column and plot_monoculture_subset.py's family panels colour by it.
TOX_ORDER = ["Toxic", "Nontoxic"]

# NGS classes: padj < 0.05 with log2FC < -1 is Depleted, > +1 is Enriched;
# all other rows are Not significant. Legend labels describe read-count changes.
TOX3_ORDER = ["Depleted", "Not significant", "Enriched"]
TOX3_COLORS = {"Depleted": TOXIC, "Not significant": NONTOXIC, "Enriched": ENRICHED}
TOX3_LEGEND_TITLE = "NGS read change"
ENRICH_LFC_THRESHOLD = 1.0
PADJ_THRESHOLD = 0.05

# Strip text for the by-trial figures. Fixed, and deliberately NOT a CLI option: every
# plate in this directory has two series that are replicates of each other, and making the
# wording configurable is how the same quantity came to be labelled "Trial" on one figure
# and "Colony" on another.
TRIAL_STRIP = "Replicate {trial}"


def build_means(tidy: pd.DataFrame, value: str, error: str,
                by_trial: bool = False) -> pd.DataFrame:
    """Average wells per construct, condition, and timepoint.

    by_trial adds trial grouping and trial_panel labels. Its errors describe
    within-trial spread; pooled errors also include between-trial variation.
    """
    keys = ["condition", "construct_id", "sample_type", "time_h"]
    if by_trial:
        keys.insert(0, "trial")
    g = (
        tidy.groupby(keys, observed=True)
        .agg(od=(value, "mean"), sd=(value, "std"), n=(value, "size"),
             NGS_lfc=("NGS_lfc", "first"), NGS_padj=("NGS_padj", "first"),
             NGS_toxic_label=("NGS_toxic_label", "first"))
        .reset_index()
    )
    g["err"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])
    g["ymin"] = g["od"] - g["err"]
    g["ymax"] = g["od"] + g["err"]
    if by_trial:
        trials = sorted(g["trial"].unique())
        labels = [TRIAL_STRIP.format(trial=int(t)) for t in trials]
        g["trial_panel"] = pd.Categorical(
            g["trial"].map(dict(zip(trials, labels))), labels, ordered=True)
    return g


def split_series(g: pd.DataFrame):
    """Split into constructs vs the two controls, and give controls display names."""
    g = g.assign(
        display=np.where(g["sample_type"] == "blank", "Blank (media)",
                         np.where(g["sample_type"] == "GFP", "GFP", g["construct_id"]))
    )
    constructs = g[g["sample_type"] == "construct"].copy()
    controls = g[g["sample_type"] != "construct"].copy()
    controls["display"] = pd.Categorical(controls["display"], CTRL_ORDER, ordered=True)
    constructs["tox"] = pd.Categorical(
        constructs["NGS_toxic_label"].map({1.0: "Toxic", 0.0: "Nontoxic"}),
        TOX_ORDER, ordered=True)
    constructs["tox3"] = pd.Categorical(
        classify_three(constructs), TOX3_ORDER, ordered=True)
    return constructs, controls


def classify_three(df: pd.DataFrame) -> np.ndarray:
    """Depleted / Enriched / Not significant from the DESeq2 columns.

    Depleted reuses NGS_toxic_label so this panel can never disagree with the labels the
    models are trained on. Enriched is computed here as the mirror rule; it needs
    NGS_padj, which is why build_means carries it through.
    """
    if "NGS_padj" not in df.columns:
        raise KeyError(
            "classify_three needs NGS_padj; the groupby that built this frame dropped it")
    enriched = ((df["NGS_padj"] < PADJ_THRESHOLD)
                & (df["NGS_lfc"] > ENRICH_LFC_THRESHOLD))
    return np.where(df["NGS_toxic_label"] == 1.0, "Depleted",
                    np.where(enriched, "Enriched", "Not significant"))


def add_controls(p, controls, args, ew, legend: bool, yvar="od", group_col="display"):
    """Add GFP and blank curves, with legend keys only for controls present.

    group_col distinguishes curves sharing a display label, such as separate trials.
    """
    present = [k for k in CTRL_ORDER if not controls[controls["display"] == k].empty]
    for name in present:
        d = controls[controls["display"] == name]
        spec = CTRL[name]
        p = add_uncertainty(p, d, args, ew, fixed=spec["color"], group=group_col)
        p += p9.geom_line(
            d, p9.aes("time_h", yvar, linetype="display", group=group_col),
            color=spec["color"], size=args.line_size, show_legend=legend,
        )
    if legend and present:
        p += p9.scale_linetype_manual(
            values={k: CTRL[k]["linetype"] for k in present},
            limits=present,             # pins legend key order -> override_aes order
            labels=[CTRL[k]["label"] for k in present],   # display only; keys match data
            name="Control",
        )
        # legend keys are drawn in the scale's colour, not the layer's, so restate them
        p += p9.guides(linetype=p9.guide_legend(
            override_aes={"color": [CTRL[k]["color"] for k in present]}))
    else:
        p += p9.scale_linetype_manual(
            values={k: CTRL[k]["linetype"] for k in CTRL_ORDER}, guide=None)
    return p


def thin(d, args):
    """Subsample timepoints so 56 x N error bars stay legible."""
    keep = sorted(d["time_h"].unique())[:: args.errorbar_every]
    return d[d["time_h"].isin(keep)]


def add_uncertainty(p, d, args, ew, ymin="ymin", ymax="ymax",
                    map_to=None, fixed=None, group=None):
    """Draw thinned error bars before lines, using series colors or fixed control colors.

    Reads optional width/alpha settings with defaults for the subset-script caller.
    """
    if not args.errorbars:
        return p
    eb_size = args.line_size * getattr(args, "errorbar_width_frac", 0.45)

    aes_kw = {"x": "time_h", "ymin": ymin, "ymax": ymax}
    if group:
        aes_kw["group"] = group
    if map_to:
        aes_kw["color"] = map_to

    kw = {"width": ew, "size": eb_size, "show_legend": False,
          "alpha": getattr(args, "errorbar_alpha", 0.75)}
    if fixed:
        kw["color"] = fixed
    p += p9.geom_errorbar(thin(d, args), p9.aes(**aes_kw), **kw)
    return p


def base_theme(args, ylim, ylab):
    return [
        p9.coord_cartesian(ylim=ylim),          # shared y across the two figures
        p9.labs(x="Time (h)", y=ylab),
        p9.theme_bw(), paper_theme(),
        p9.theme(panel_grid_minor=p9.element_blank(),
                 legend_key=p9.element_blank(),
                 legend_box_spacing=0.012),
    ]


def panel_toxicity(constructs, controls, args, ew, ylim, ylab,
                   both_conditions: bool = False,
                   by_trial: bool = False) -> p9.ggplot:
    """Plot growth by NGS read-change class, optionally including the uninduced control arm."""
    if both_conditions:
        con, ctl = constructs, controls
    else:
        induced = CONDITION_LABEL["M2"]
        con = constructs[constructs["condition"] == induced]
        ctl = controls[controls["condition"] == induced]

    p = p9.ggplot()
    p = add_uncertainty(p, con, args, ew, map_to="tox3", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="tox3", group="construct_id"),
        size=args.line_size,
    )
    p = add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(values=TOX3_COLORS, limits=TOX3_ORDER,
                               name=TOX3_LEGEND_TITLE, guide=p9.guide_legend(reverse=True))
    if args.logy:
        p += p9.scale_y_log10()
    # Facet by induction only when both arms are present. Trial facets require
    # the trial_panel column generated by build_means(by_trial=True).
    if by_trial and both_conditions:
        p += p9.facet_grid("trial_panel ~ condition")
    elif by_trial:
        p += p9.facet_wrap("~trial_panel", nrow=1)
    elif both_conditions:
        p += p9.facet_wrap("~condition", nrow=1)
    for layer in base_theme(args, ylim, ylab):
        p += layer
    return p


def make_plots(g: pd.DataFrame, args):
    """Write induced-only and both-arm figures at explicit sizes with shared y limits."""
    constructs, controls = split_series(g)
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012  # error-bar cap width
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    n3 = {k: constructs.query("tox3 == @k")["construct_id"].nunique() for k in TOX3_ORDER}
    print(f"toxicity3 figures: {n3['Depleted']} depleted / {n3['Enriched']} enriched / "
          f"{n3['Not significant']} not significant (|log2FC|>1 & padj<0.05)")

    return (panel_toxicity(constructs, controls, args, ew, ylim, ylab),
            panel_toxicity(constructs, controls, args, ew, ylim, ylab,
                           both_conditions=True))
