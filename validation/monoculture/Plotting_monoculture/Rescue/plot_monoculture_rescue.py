#!/usr/bin/env python3
"""
Rescue-plate growth figures: OD600 vs time, with each SolubleMPNN RESCUED variant coloured
by the MPNN temperature it came from and its toxic PARENT drawn in its own off-ramp colour.

Rescue counterpart of ../plot_monoculture_combined.py, and it shares that script's layer /
theme / error-bar machinery through ../plot_monoculture_growth.py. What differs is the
colour scale:

  * ../plot_monoculture_combined.py colours by the 3-class NGS read-change call
    (Depleted / Not significant / Enriched) from the DESeq2 tables.
  * This script cannot: the Rescue_* variants were never in the NGS pool and have no
    log2FoldChange. The question this plate answers is whether the rescued variants grow
    differently from the parents they came from, so the MPNN temperature IS the contrast.
    The temperature ramp is viridis; see TEMP_CMAP for its relation to Figure 6b.

GFP (positive control) and the media Blank keep their fixed control colours and dashed
linetypes, imported unchanged from ../plot_monoculture_growth.py, so this figure and the
metagenomic-plate figures stay visually consistent.

Reads pooled/rescue_pooled_tidy.csv, written by tidy_monoculture_od.py in this directory.
That table holds BOTH surviving plates (the contaminated second run was retired
2026-09-07; see that script's docstring), and `trial` in it is the REPLICATE index.

NO ARGUMENTS. Every setting is in the block below TRIAL_STRIP. It writes exactly the three
canonical figures and nothing else -- the five pooled panels, the variant-labelled panel
and the family-grid panel this script used to emit were removed on 2026-09-07 along with
the CLI that selected between them, because a figure nobody publishes is a figure nobody
re-checks:

  rescue_pooled_to12h_rescue_temperature_bytrial_T01A1011_errorbar.png   SUPPLEMENTAL
  rescue_pooled_to12h_rescue_temperature_bytrial_T01A1470_errorbar.png   SUPPLEMENTAL
        2x2, replicate (rows) x induction (columns), ONE FAMILY PER FILE. Family is fixed
        rather than faceted because replicate x induction already spends both axes.
        Error bars are WITHIN-replicate well spread (sd, n=3): they say how well the three
        wells of one plate agreed, NOT how well the two plates agreed. Read the
        plate-to-plate term as the gap between the two rows.

  rescue_pooled_to12h_big_rescue_temperature_trialunit_sem_errorbar.png  MAIN FIG 6d
        Induced arm only, one panel per family, on the two-stage mean: wells -> per-
        replicate mean -> mean ACROSS replicates. Error bars are the spread across the two
        replicates (sem, n=2), which is the honest "do the two runs agree" term and,
        at 1 d.f., is exactly half the gap between them -- see build_means_trial_unit.
        `sem` is in the filename because at n=2 sd and sem differ by exactly sqrt(2) and
        nothing else, so a name that omits it is unreadable in a deck.

The two kinds are NOT axis-comparable: different error terms, and each takes its y limits
from its own frame (see geometry()).

Usage:
    python plot_monoculture_rescue.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotnine as p9

HERE = Path(__file__).resolve().parent
PARENT_DIR = HERE.parent                 # .../Plotting_monoculture
REPO = HERE.parents[3]                   # .../ToxicityFilter_mfix  (depth-4 script)
sys.path.insert(0, str(PARENT_DIR))
sys.path.insert(0, str(REPO))

import plot_monoculture_growth as G  # noqa: E402
from figures.plotnine_style import save_plotnine  # noqa: E402
from figures.figure_style import FS  # noqa: E402

# The two construct classes on this plate. They are the values of `construct_class` in the
# tidy table, and CLASS_PARENT doubles as the parent's key on the temperature scale.
# The parent/rescued COLOUR pair (#9a4cb2 / #A0D6AD) went with the pooled panels that were
# removed 2026-09-07 -- both surviving figures colour by MPNN temperature instead, so the
# only colour a construct still needs off the ramp is TEMP_PARENT_COLOR below.
CLASS_PARENT = "Parent (toxic)"
CLASS_RESCUED = "Rescued variant"
# Not a colour scale any more, but split_series still validates against it: a
# construct_class value absent from this list is a plate-map or tidy-script change that
# would otherwise drop those wells silently.
CLASS_ORDER = [CLASS_PARENT, CLASS_RESCUED]

# MPNN temperature ladder. The colour comes from a matplotlib colormap sampled at 6 even
# points -- one slot per rung -- so a temperature's colour does not shift when a plate
# happens to test only some of the rungs. Only rungs actually present get a legend key.
#
# The ramp is `viridis`. Its four low slots -- #440154 / #414487 / #2a788e / #22a884 --
# are distinct from the parent red, black GFP dash and grey blank dash. Current Figure 6b
# uses 07d's viridis-damped palette: the same four low slots, with T=10/T=100 darkened.
# This growth plot retains the unmodified viridis ramp. The uncollected
# plot_rescue_tested_umap.py still uses the older plasma palette; its warm slots would
# resemble the parent line here, so do not infer palette identity from the shared cache.
TEMP_BINS = [0.3, 0.5, 0.7, 1.0, 10.0, 100.0]
TEMP_LABELS = ["T=0.3", "T=0.5", "T=0.7", "T=1.0", "T=10", "T=100"]
TEMP_CMAP = "viridis"
TEMP_LEGEND_TITLE = "MPNN Temperature"
# Display high-to-low temperature, then the parent, without changing colour assignments
# or the categorical order used to draw the curves.
# The parent gets its OWN colour, off the viridis ramp: the ramp already occupies that end
# of the scale, so the parent retains its separate colour at its original 0.1 temperature.
TEMP_PARENT_COLOR = "#FC434F"

# Per-family panel: strip label for facet_wrap. Family values are the parent IDs, written
# by Rescue/tidy_monoculture_od.py.
FAMILY_STRIP = "{family} family"

# Row strip for the by-trial temperature grid. Fixed text, not a CLI option --
# see the note on TRIAL_STRIP in ../RFD3/plot_monoculture_rfd3.py.
TRIAL_STRIP = "Replicate {trial}"

# --- the canonical figures, and the settings that produce them -----------------
# This script takes NO arguments. Everything below used to be a CLI flag, and the flags
# are gone on purpose: the numbers here are the ones behind the panels in the manuscript,
# and a default that can be overridden at the prompt is a panel whose provenance is a
# shell-history entry. Change a value here and every rebuild changes with it.
#
# Three files, all canonical:
#   rescue_pooled_to12h_rescue_temperature_bytrial_T01A1011_errorbar.png   supplemental
#   rescue_pooled_to12h_rescue_temperature_bytrial_T01A1470_errorbar.png   supplemental
#   rescue_pooled_to12h_big_rescue_temperature_trialunit_sem_errorbar.png  MAIN FIG 6d
TIDY = HERE / "pooled" / "rescue_pooled_tidy.csv"
OUTDIR = HERE / "pooled"
TMAX_H = 12.0

# Panel strip / title text per family. DISPLAY ONLY -- `family` in the tidy table stays the
# parent design ID. Nothing checks that the words match the NGS result, so if these are
# ever re-cut by severity, confirm the log2FoldChange ordering in
# data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv first: at the time of writing T01A1011 is -5.34
# and T01A1470 is -1.87, which is what "Severe" and "Moderate" are asserting.
FAMILY_LABEL = {
    "T01A1011": "Severe NGS Depletor",
    "T01A1470": "Moderate NGS Depletor",
}

# Settings shared by both figures. The per-figure differences live in FIGURES.
_BASE = dict(
    value="OD600", error="sd",
    errorbars=True, errorbar_every=4, errorbar_width_frac=0.45, errorbar_alpha=0.75,
    line_size=1.0, data_line_size=1.0, logy=False,
    temp_cmap=TEMP_CMAP, temp_cmap_lo=0.0, temp_cmap_hi=1.0,
    temp_parent_color=TEMP_PARENT_COLOR,
    xbreaks=None, x_expand_right=0.05, label_room_frac=0.62,
    font_scale=1.0, panel_spacing=None,
    width_class="two_col", aspect=0.45,
)

# kind: which panel function runs. `bytrial` emits ONE FILE PER FAMILY (both canonical);
# `trialunit` emits one file covering both families.
#   bytrial   -- replicate (rows) x induction (columns), one family per file. Error bars
#                are WITHIN-replicate well spread (n=3), sd.
#   trialunit -- induced arm only, one panel per family, on the two-stage mean (wells ->
#                per-replicate mean -> mean across replicates). Error bars are the spread
#                ACROSS replicates, sem, n=2. The two are NOT axis-comparable: different
#                error term, different y limits.
# xbreaks are named rather than left to plotnine because an automatic break lands on the
# facet border and its label spills across the panel seam -- worse at font_scale 1.5,
# which is why the two figures name different breaks.
FIGURES = (
    dict(kind="bytrial", stem="rescue_pooled_to12h",
         over=dict(error="sd", xbreaks=[0, 3, 6, 9, 12],
                   font_scale=1.0, aspect=0.75)),
    # Figure 6d: thicker parent/variant curves; controls and error bars use line_size.
    dict(kind="trialunit", stem="rescue_pooled_to12h_big",
         over=dict(error="sem", data_line_size=1.5, xbreaks=[0, 4, 8, 12],
                   font_scale=1.5, aspect=0.675)),
)


def settings(**over) -> SimpleNamespace:
    """The frozen settings, with this figure's overrides applied."""
    return SimpleNamespace(**{**_BASE, **over})


def family_labels(families) -> list[str]:
    """Strip label per family, in panel order (families arrive sorted).

    Reads FAMILY_LABEL, which is display text only -- see the note there. A family with no
    entry falls back to FAMILY_STRIP, so a third parent can be added to the plate without
    touching this. The unknown-key check is what catches a typo in FAMILY_LABEL: without
    it a mistyped ID would silently leave the design ID on the panel.
    """
    unknown = sorted(set(FAMILY_LABEL) - set(families))
    if unknown:
        sys.exit(f"FAMILY_LABEL names {unknown}, which is not on the plate; families are "
                 f"{sorted(families)}")
    return [FAMILY_LABEL.get(f, FAMILY_STRIP.format(family=f)) for f in families]


def x_scale(args, label_room: bool):
    """The x scale, or None if nothing needs overriding.

    `breaks` exists to keep tick labels off the facet seam. The right panel's leftmost
    label is centred ON its own border, so half of it always sits in the inter-panel gap
    no matter how small the type is; the collision is with whatever the LEFT panel puts
    near its right border. Naming breaks that stop short of the data end empties that
    zone. The 07c renderer driven by 07d for Figure 6b uses the same tick-spacing approach.
    """
    kw = {}
    if args.xbreaks:
        kw["breaks"] = list(args.xbreaks)
    if label_room:
        # left margin 0.06 rather than plotnine's 0.05: the first break (0) is otherwise
        # centred on the right panel's left border and clips across the facet seam.
        kw["expand"] = (0.06, 0, args.label_room_frac, 0)
    elif args.x_expand_right != 0.05:
        # Headroom past the last data point. A break that lands at ~100% of the panel --
        # e.g. 10 on a run truncated at 9.75 h -- has its label centred ON the border, so
        # half of it hangs over the facet seam whatever the font size. Pushing the axis
        # out moves the tick inboard instead of deleting it.
        kw["expand"] = (0.05, 0, args.x_expand_right, 0)
    return p9.scale_x_continuous(**kw) if kw else None


def font_override(scale: float) -> p9.theme:
    """Scale every text element off the shared FS sizes, rounded to whole points.

    paper_theme() bakes in the manuscript hierarchy (body 8 / title 9). Multiplying it
    here keeps the SAME hierarchy and the same >=6pt floor rather than nudging elements
    independently: at 1.2x it lands on 10 / 11, both integers, still inside the 6-12 pt
    band the repo requires and still within the 2 pt spread.
    """
    r = lambda key: round(FS[key] * scale)
    return p9.theme(
        text=p9.element_text(size=r("tick")),
        plot_title=p9.element_text(size=r("subtitle")),
        axis_title=p9.element_text(size=r("axis")),
        axis_text=p9.element_text(size=r("tick")),
        legend_title=p9.element_text(size=r("legend")),
        legend_text=p9.element_text(size=r("legend")),
        strip_text=p9.element_text(size=r("tick")),
    )


def build_means(tidy: pd.DataFrame, value: str, error: str,
                by_trial: bool = False) -> pd.DataFrame:
    """Average replicates per construct x condition x timepoint.

    G.build_means cannot be reused: it aggregates NGS_lfc / NGS_padj / NGS_toxic_label,
    none of which exist on the rescue plate. `construct_class` rides along in the groupby
    key instead -- it is constant within a construct, so it adds no groups.

    by_trial=True keeps the trials apart, halving the wells behind each mean, so its error
    bars are WITHIN-trial spread. by_trial=False (the default, and what every pre-existing
    figure uses) pools them, and those error bars additionally carry between-trial
    variance. The two frames are therefore not interchangeable -- build whichever the
    figure needs rather than filtering one into the other.
    """
    keys = ["condition", "construct_id", "construct_class", "family",
            "sample_type", "time_h"]
    if by_trial:
        keys.insert(0, "trial")
    g = (
        tidy.groupby(keys, observed=True, dropna=False)
        .agg(od=(value, "mean"), sd=(value, "std"), n=(value, "size"),
             mpnn_temperature=("mpnn_temperature", "first"),
             mpnn_variant_id=("mpnn_variant_id", "first"))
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


def build_means_trial_unit(tidy: pd.DataFrame, value: str, error: str) -> pd.DataFrame:
    """Two-stage mean: wells -> per-trial mean -> mean across TRIALS.

    Makes the TRIAL the unit of replication instead of the well. Stage 1 collapses each
    trial's wells to one number (so within-trial well spread stops counting as
    replication); stage 2 averages those per-trial numbers and takes the spread ACROSS
    them. That is the honest error term for "does this construct behave the same way in an
    independent run", and it is what the one-stage build_means cannot express: pooling
    wells to n=6 mixes within-trial and between-trial variance into one number.

    READ THE ERROR BARS WITH CARE AT n=2. With two trials there is ONE degree of freedom,
    so the interval is a redrawing of the gap between two numbers, not an estimate of
    precision with any power behind it:
        sd  = |t1 - t2| / sqrt(2)  ~= 0.71 * gap   -> the +/-sd span is ~1.41x the gap
        sem = |t1 - t2| / 2        =  0.50 * gap   -> the +/-sem span IS exactly the gap
    So a narrow bar here means "the two runs happened to land close", not "well
    determined", and SEM is guaranteed to look tighter than SD by a factor of sqrt(2)
    without adding one bit of information. Neither supports a p-value at n=2.
    """
    keys = ["condition", "construct_id", "construct_class", "family",
            "sample_type", "time_h"]
    per_trial = (
        tidy.groupby(keys + ["trial"], observed=True, dropna=False)
        .agg(od_trial=(value, "mean"), n_wells=(value, "size"),
             mpnn_temperature=("mpnn_temperature", "first"),
             mpnn_variant_id=("mpnn_variant_id", "first"))
        .reset_index()
    )
    g = (
        per_trial.groupby(keys, observed=True, dropna=False)
        .agg(od=("od_trial", "mean"), sd=("od_trial", "std"), n=("od_trial", "size"),
             n_wells=("n_wells", "sum"),
             mpnn_temperature=("mpnn_temperature", "first"),
             mpnn_variant_id=("mpnn_variant_id", "first"))
        .reset_index()
    )
    g["err"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])
    g["ymin"] = g["od"] - g["err"]
    g["ymax"] = g["od"] + g["err"]
    return g


def split_series(g: pd.DataFrame):
    """Split into constructs vs the two controls, and give controls display names."""
    g = g.assign(
        display=np.where(g["sample_type"] == "blank", "Blank (media)",
                         np.where(g["sample_type"] == "GFP", "GFP", g["construct_id"]))
    )
    constructs = g[g["sample_type"] == "construct"].copy()
    controls = g[g["sample_type"] != "construct"].copy()
    controls["display"] = pd.Categorical(controls["display"], G.CTRL_ORDER, ordered=True)

    constructs["cls"] = pd.Categorical(
        constructs["construct_class"], CLASS_ORDER, ordered=True)
    unmapped = sorted(set(constructs.loc[constructs["cls"].isna(), "construct_class"]))
    if unmapped:
        sys.exit(f"construct_class value(s) {unmapped} are not in CLASS_ORDER "
                 f"{CLASS_ORDER}; they would be dropped from the colour scale")
    return constructs, controls


def temp_colors(args) -> dict[str, str]:
    """One colour per rung of TEMP_BINS, sampled evenly from the chosen colormap."""
    cmap = plt.get_cmap(args.temp_cmap)
    xs = np.linspace(args.temp_cmap_lo, args.temp_cmap_hi, len(TEMP_BINS))
    return {lab: mc.to_hex(cmap(x)) for lab, x in zip(TEMP_LABELS, xs)}


def temp_label(t: float) -> str:
    """0.7 -> 'T=0.7'. Raises on a temperature outside the canonical ladder."""
    for bin_t, lab in zip(TEMP_BINS, TEMP_LABELS):
        if abs(t - bin_t) < 1e-9:
            return lab
    raise ValueError(f"MPNN temperature {t} is not on the ladder {TEMP_BINS}")


def temperature_legend_labels(levels) -> list[str]:
    """Display numeric temperatures and the parent's original 0.1 temperature."""
    return ["0.1 (Parent)" if key == CLASS_PARENT else key.removeprefix("T=")
            for key in levels]


def panel_temperature(constructs, controls, args, ew, ylim, ylab):
    """Induced arm only, per family, rescued variants coloured by MPNN temperature.

    The MPNN Temperature legend lists numeric temperatures in descending order, then
    0.1 (Parent). These are display labels; the parent keeps its separate data key and
    TEMP_PARENT_COLOR. Returns None if no rescued variant has
    a temperature (RESCUE_VARIANT empty in the tidy script), so the other figures
    still render.
    """
    induced = G.CONDITION_LABEL["M2"]
    con = constructs[constructs["condition"] == induced].copy()
    ctl = controls[controls["condition"] == induced]

    resc = con["construct_class"] == CLASS_RESCUED
    unmapped = sorted(con.loc[resc & con["mpnn_temperature"].isna(),
                              "construct_id"].unique())
    if unmapped:
        print(f"  temperature figure: no MPNN temperature for {unmapped} -- left out",
              file=sys.stderr)
        con = con[~(resc & con["mpnn_temperature"].isna())]
        resc = con["construct_class"] == CLASS_RESCUED
    if not resc.any():
        print("  temperature figure SKIPPED: no rescued variant has an MPNN temperature "
              "(fill in RESCUE_VARIANT in tidy_monoculture_od.py)", file=sys.stderr)
        return None

    con["temp_key"] = np.where(
        resc, con["mpnn_temperature"].map(lambda t: temp_label(t) if t == t else ""),
        CLASS_PARENT)
    present = [l for l in TEMP_LABELS if l in set(con.loc[resc, "temp_key"])]
    levels = [CLASS_PARENT] + present
    ramp = temp_colors(args)
    values = {CLASS_PARENT: args.temp_parent_color, **{l: ramp[l] for l in present}}
    con["temp_key"] = pd.Categorical(con["temp_key"], levels, ordered=True)

    families = sorted(con["family"].unique())
    labels = family_labels(families)
    con["family_panel"] = pd.Categorical(
        con["family"].map(dict(zip(families, labels))), labels, ordered=True)
    ctl = pd.concat([ctl.assign(family_panel=lab) for lab in labels], ignore_index=True)
    ctl["family_panel"] = pd.Categorical(ctl["family_panel"], labels, ordered=True)

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="temp_key", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="temp_key", group="construct_id"),
        size=args.data_line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(
        values=values, limits=levels, name=TEMP_LEGEND_TITLE,
        labels=temperature_legend_labels(levels),
        guide=p9.guide_legend(reverse=True),
    )
    if args.logy:
        p += p9.scale_y_log10()
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    p += p9.facet_wrap("~family_panel", nrow=1)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def panel_temperature_bytrial(constructs, controls, args, ew, ylim, ylab, family,
                              family_label):
    """ONE family, trial (rows) x induction (columns), temperature palette.

    The companion to panel_temperature for plates that carry more than one trial. Two
    things differ from that function, and both are the point of this view:

      * BOTH induction arms are drawn, not just the induced one. On the induced-only
        figure a flat curve is ambiguous -- it could be induction-dependent burden or a
        variant that simply never grew. The uninduced column is the control that separates
        those, and it belongs beside the induced one rather than in a separate file.
      * The facet is trial x condition, so `family` is fixed. That is why this returns one
        figure PER FAMILY instead of faceting families side by side: adding family as a
        third dimension would need a 2x4 grid, and at two_col width the panels get too
        narrow to read a temperature ramp in.

    Error bars here are WITHIN-trial (see build_means): each mean is backed by half the
    wells of the pooled figures. Do not read a narrower bar here as better agreement --
    it is a different quantity.

    The legend matches panel_temperature: numeric temperatures descend to 0.1 (Parent)
    under MPNN Temperature. Returns None if the family has no rescued variant carrying
    an MPNN temperature.
    """
    con = constructs[constructs["family"] == family].copy()
    ctl = controls.copy()

    resc = con["construct_class"] == CLASS_RESCUED
    unmapped = sorted(con.loc[resc & con["mpnn_temperature"].isna(),
                              "construct_id"].unique())
    if unmapped:
        print(f"  {family} by-trial temperature figure: no MPNN temperature for "
              f"{unmapped} -- left out", file=sys.stderr)
        con = con[~(resc & con["mpnn_temperature"].isna())]
        resc = con["construct_class"] == CLASS_RESCUED
    if not resc.any():
        print(f"  {family} by-trial temperature figure SKIPPED: no rescued variant has "
              f"an MPNN temperature", file=sys.stderr)
        return None

    con["temp_key"] = np.where(
        resc, con["mpnn_temperature"].map(lambda t: temp_label(t) if t == t else ""),
        CLASS_PARENT)
    present = [l for l in TEMP_LABELS if l in set(con.loc[resc, "temp_key"])]
    levels = [CLASS_PARENT] + present
    ramp = temp_colors(args)
    values = {CLASS_PARENT: args.temp_parent_color, **{l: ramp[l] for l in present}}
    con["temp_key"] = pd.Categorical(con["temp_key"], levels, ordered=True)

    # Controls carry their own trial and condition, so unlike panel_temperature (which
    # facets on `family`, a column controls do not have) they need no replication here.
    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="temp_key", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="temp_key", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(
        values=values, limits=levels, name=TEMP_LEGEND_TITLE,
        labels=temperature_legend_labels(levels),
        guide=p9.guide_legend(reverse=True),
    )
    if args.logy:
        p += p9.scale_y_log10()
    # label_room=False: this grid draws no end-of-curve variant labels, so it needs no
    # extra right-hand margin (that is the labelled temperature figure's concern).
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    p += p9.facet_grid("trial_panel ~ condition")
    # Family is FIXED here, not faceted, so without a title nothing on the figure says
    # which family it is -- only the filename does, and a panel gets separated from its
    # filename the moment it lands in a deck. The label is resolved by the caller against
    # the FULL family list, so --family-label applies to this figure too (it otherwise
    # would not, there being no family strip to carry it).
    p += p9.ggtitle(family_label)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def geometry(g: pd.DataFrame, args):
    """Error-bar cap width, y limits and y label for one means frame.

    Each figure takes these from ITS OWN frame. That is why the by-replicate and the
    trial-unit figures do not share a y axis: their error terms are different quantities,
    so a shared limit would put a n=3 well spread and a n=2 replicate spread on one scale
    and invite reading one against the other.
    """
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")
    return ew, ylim, ylab


def make_bytrial_plots(g: pd.DataFrame, args):
    """One replicate x induction temperature figure per family, from a BY-TRIAL frame.

    Returns [(family, plot)], one entry per family, both of them canonical supplementals.
    """
    constructs, controls = split_series(g)
    ew, ylim, ylab = geometry(g, args)

    families = sorted(constructs["family"].unique())
    # Resolve strip text against the FULL family list, so a FAMILY_LABEL typo is caught
    # once here rather than per panel; each figure then takes its own entry by position.
    labels = family_labels(families)
    trials = sorted(int(t) for t in g["trial"].unique())
    print(f"  by-replicate figures: families {families} x replicates {trials}; "
          f"error bars are WITHIN-replicate ({args.error})")
    return [(fam, panel_temperature_bytrial(constructs, controls, args, ew, ylim,
                                            ylab, fam, lab))
            for fam, lab in zip(families, labels)]


def report_depth(tidy: pd.DataFrame) -> None:
    """Print replicate depth per construct so reduced-n series are never implicit."""
    key = "well_uid" if "well_uid" in tidy.columns else "well"
    con = tidy[tidy["sample_type"] == "construct"]
    depth = (con.groupby(["construct_id", "treatment"])[key].nunique()
             .groupby("construct_id").min())
    nmax = int(depth.max())
    low = depth[depth < nmax]

    print(f"trials pooled: {sorted(int(t) for t in tidy['trial'].unique())}  |  "
          f"{int((depth == nmax).sum())} constructs @ n={nmax}")
    for cid, n in low.items():
        print(f"  REDUCED n: {cid} @ n={int(n)} -- plotted, but its mean rests on fewer "
              f"wells than the rest of the figure, so its error bars are not comparable")


def main() -> None:
    if not TIDY.exists():
        sys.exit(f"missing {TIDY} -- run tidy_monoculture_od.py in this directory first")
    OUTDIR.mkdir(parents=True, exist_ok=True)

    tidy = pd.read_csv(TIDY)
    n0, t_end = len(tidy), tidy["time_h"].max()
    tidy = tidy[tidy["time_h"] <= TMAX_H]
    if tidy.empty:
        sys.exit(f"TMAX_H = {TMAX_H} is before the first timepoint")
    print(f"{TIDY.name}: truncated at {TMAX_H:g} h -- {tidy['time_h'].nunique()} "
          f"timepoints kept (run went to {t_end:.2f} h), {n0 - len(tidy):,} rows dropped")

    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)
    if tidy["condition"].isna().any():
        bad = sorted(tidy.loc[tidy["condition"].isna(), "treatment"].unique())
        sys.exit(f"unmapped treatment(s) {bad}; expected {sorted(G.CONDITION_LABEL)}")
    report_depth(tidy)

    # Both canonical figures are replicate-resolved: one facets on the replicate, the
    # other takes the replicate as its unit of replication. Neither means anything on a
    # one-plate table, so fail loudly rather than emit a figure whose error bars are not
    # the quantity its caption claims.
    n_trials = tidy["trial"].nunique()
    if n_trials < 2:
        sys.exit(f"{TIDY.name} holds {n_trials} replicate -- both canonical figures need "
                 f"at least 2. Check PLATES in tidy_monoculture_od.py.")

    print(f"palette: temperature ladder = {_BASE['temp_cmap']}, "
          f"parent = {_BASE['temp_parent_color']}")

    for spec in FIGURES:
        args = settings(**spec["over"])
        stem = spec["stem"]
        print(f"[{spec['kind']}] {stem}  (error = {args.error}, "
              f"font x{args.font_scale:g}, aspect {args.aspect:g})")

        if spec["kind"] == "bytrial":
            g = build_means(tidy, args.value, args.error, by_trial=True)
            plots = [(f"{stem}_rescue_temperature_bytrial_{fam}_errorbar", p)
                     for fam, p in make_bytrial_plots(g, args)]
        elif spec["kind"] == "trialunit":
            gu = build_means_trial_unit(tidy, args.value, args.error)
            con, ctl = split_series(gu)
            n_u = sorted(gu.query("sample_type == 'construct'")["n"].unique())
            print(f"  n = {[int(x) for x in n_u]} REPLICATES per mean, error = "
                  f"{args.error} ACROSS replicates (1 d.f. at n=2)")
            plots = [(f"{stem}_rescue_temperature_trialunit_{args.error}_errorbar",
                      panel_temperature(con, ctl, args, *geometry(gu, args)))]
        else:
            sys.exit(f"unknown figure kind {spec['kind']!r}")

        for name, p in plots:
            if p is None:      # no rescued variant carries an MPNN temperature
                continue
            if args.font_scale != 1.0:
                p = p + font_override(args.font_scale)
            w, h = save_plotnine(p, OUTDIR / name,
                                 width_class=args.width_class, aspect=args.aspect)
            print(f"  wrote {OUTDIR / name}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
