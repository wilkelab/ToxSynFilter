#!/usr/bin/env python3
"""
Rescue-plate growth figures: replicate-averaged OD600 vs time, coloured by whether the
construct is a toxic PARENT or one of its SolubleMPNN RESCUED variants.

Rescue counterpart of ../plot_monoculture_combined.py. Same CLI, same two output figures,
same widths / aspects / error-bar treatment / control layers / paper theme. One thing
changes: the colour scale.

  * ../plot_monoculture_combined.py colours by the 3-class NGS read-change call
    (Depleted / Not significant / Enriched) from the DESeq2 tables.
  * This script colours by `construct_class` from Rescue/tidy_monoculture_od.py, because
    the Rescue_* variants were never in the NGS pool and have no log2FoldChange. The
    question this plate answers is whether the rescued variants grow differently from the
    parents they were derived from, so parent-vs-rescued IS the contrast.

    Parent (toxic)   T01A1011, T01A1470            #9a4cb2  (--parent-color)
    Rescued variant  Rescue_1011_*, Rescue_1470_*  #A0D6AD  (--rescued-color)

GFP (positive control) and the media Blank keep their fixed control colours and dashed
linetypes, imported unchanged from ../plot_monoculture_growth.py, so this figure and the
metagenomic-plate figures stay visually consistent.

Reads rescue_monoculture_od_tidy.csv (from tidy_monoculture_od.py in this directory).
That table has no NGS_* columns, so the plotting machinery it can share with the parent
scripts is the layer/theme machinery only -- means, series split and the coloured panel
are defined here.

Writes five figures:
  <stem>_rescue_errorbar.png         induced arm only, single panel, both families pooled
  <stem>_rescue_both_errorbar.png    uninduced | induced, two panels
  <stem>_rescue_temperature_errorbar.png  induced arm only, split by family, rescued
                                     variants coloured by MPNN temperature (viridis --
                                     deliberately NOT Fig 6b's plasma, see the note at
                                     TEMP_CMAP); the parent has its own off-ramp colour.
  <stem>_rescue_temperature_labelled_errorbar.png  the same figure with each curve
                                     labelled by its MPNN variant at its right-hand end,
                                     for identifying individual variants.
  <stem>_rescue_family_errorbar.png  induced arm only, split by family:
                                     T01A1011 + its rescues | T01A1470 + its rescues.
                                     GFP and the Blank are drawn in BOTH panels (the same
                                     control wells, repeated), so each family reads
                                     against the same baseline.

Plus, only when the tidy table holds more than one trial, ONE MORE FIGURE PER FAMILY:
  <stem>_rescue_temperature_bytrial_<family>_errorbar.png
                                     2x2 grid, trial (rows) x induction (columns), for a
                                     single family, temperature palette. Family is fixed
                                     rather than faceted because trial x induction already
                                     spends both axes -- see panel_temperature_bytrial.
                                     Its error bars are WITHIN-trial and its y limits are
                                     computed from the by-trial frame, so it is NOT
                                     axis-comparable with the five pooled figures above.

and ONE more figure covering both families at once:
  <stem>_rescue_temperature_familygrid_errorbar.png
                                     2x2 grid, family (rows) x induction (columns), with
                                     the TRIALS DRAWN rather than averaged: every
                                     construct contributes one curve per trial, so a
                                     reproducible temperature shows as two curves lying
                                     together and an irreproducible one as a visible fork.
                                     Two curves of the same colour are one construct in
                                     two colonies, NOT two variants. Controls are drawn
                                     per trial for the same reason.

Usage:
    python plot_monoculture_rescue.py
    python plot_monoculture_rescue.py --value OD600_corr --error sem --outdir results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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

DEFAULT_TIDY = HERE / "rescue_monoculture_od_tidy.csv"

# Parent / rescued palette. These two hexes are the only colour difference between this
# figure and the metagenomic-plate figures; everything else is inherited from G.
CLASS_PARENT = "Parent (toxic)"
CLASS_RESCUED = "Rescued variant"
CLASS_ORDER = [CLASS_PARENT, CLASS_RESCUED]
# Default palette. #9a4cb2 is colors.GENERATED (BindCraft / synthetic); #A0D6AD is the
# natural green from colors.DATASET_COLORS["Metagenomically mined"] /
# colors.UMAP_GROUP_NATURAL. Written as literals rather than imported because the
# parent/rescued split is not the designed/natural split those constants name -- it only
# borrows their palette. Override per run with --parent-color / --rescued-color, and give
# the variant its own --stem so it does not overwrite the default-palette PNGs.
PARENT_COLOR = "#9a4cb2"
RESCUED_COLOR = "#A0D6AD"
CLASS_LEGEND_TITLE = "Design"

# MPNN temperature ladder. The colour comes from a matplotlib colormap sampled at 6 even
# points -- one slot per rung -- so a temperature's colour does not shift when a plate
# happens to test only some of the rungs. Only rungs actually present get a legend key.
#
# The ramp is `viridis`, NOT the `plasma` that 07c_plot_temp_panels_umap_grouped.py uses
# for Fig 6b and that plot_rescue_tested_umap.py inherits. Plasma's warm end (#e16462 at
# T=1.0, #fca636 at T=10) is the same red-orange as the parent line, and on this figure the
# parent is drawn IN the panel rather than as a star, so the two were indistinguishable.
# Viridis's four low slots -- #440154 / #414487 / #2a788e / #22a884 -- are dark, mutually
# distinct, and clear of the parent red, the black GFP dash and the grey blank dash.
# TRADEOFF, on purpose: a temperature no longer has the same colour here as on the rescue
# UMAP. The two figures are read separately; legibility inside this one wins.
TEMP_BINS = [0.3, 0.5, 0.7, 1.0, 10.0, 100.0]
TEMP_LABELS = ["T=0.3", "T=0.5", "T=0.7", "T=1.0", "T=10", "T=100"]
TEMP_CMAP = "viridis"
TEMP_LEGEND_TITLE = "Design"
# The temperature figure gives the parent its OWN colour, separate from --parent-color:
# the plasma ramp already occupies the purple end, so the parent needs to sit off-ramp to
# stay readable as "not a temperature". Override with --temp-parent-color.
TEMP_PARENT_COLOR = "#FC434F"

# Per-family panel: strip label for facet_wrap. Family values are the parent IDs, written
# by Rescue/tidy_monoculture_od.py.
FAMILY_STRIP = "{family} family"

# Row strip for the by-trial temperature grid. Fixed text, not a CLI option --
# see the note on TRIAL_STRIP in ../RFD3/plot_monoculture_rfd3.py.
TRIAL_STRIP = "Replicate {trial}"


def family_labels(args, families) -> list[str]:
    """Strip label per family, in panel order (families arrive sorted).

    --family-label ID=TEXT swaps one family's strip for arbitrary text. It is a DISPLAY
    override only: `family` in the tidy table stays the parent design ID, so the figure
    can say "Severe NGS depletor" while the data still records which design that was.
    Nothing checks that the text matches the NGS result -- if you relabel by severity,
    confirm the log2FoldChange ordering in data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv first,
    because a swapped pair here is invisible in the figure and wrong in the caption.
    """
    override = {}
    for kv in args.family_label:
        if "=" not in kv:
            sys.exit(f"--family-label expects ID=TEXT, got {kv!r}")
        fam, text = kv.split("=", 1)
        override[fam.strip()] = text
    unknown = sorted(set(override) - set(families))
    if unknown:
        sys.exit(f"--family-label {unknown} not present; families are {sorted(families)}")
    return [override.get(f, FAMILY_STRIP.format(family=f)) for f in families]


def x_scale(args, label_room: bool):
    """The x scale, or None if nothing needs overriding.

    `breaks` exists to keep tick labels off the facet seam. The right panel's leftmost
    label is centred ON its own border, so half of it always sits in the inter-panel gap
    no matter how small the type is; the collision is with whatever the LEFT panel puts
    near its right border. Naming breaks that stop short of the data end empties that
    zone. Same trick 07c_plot_temp_panels_umap_grouped.py uses for Fig 6b.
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


def class_colors(args) -> dict[str, str]:
    """The parent/rescued colour map for this run."""
    return {CLASS_PARENT: args.parent_color, CLASS_RESCUED: args.rescued_color}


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


def _spread(ys, lo, hi, min_gap):
    """Push overlapping label positions apart along y, keeping their original order.

    End-of-curve labels collide wherever several variants plateau together (four of the
    T01A1470 curves land within 0.2 OD of each other). One forward pass enforces the gap
    from the bottom; if that overflows the panel, a second pass packs down from the top.
    """
    ys = np.asarray(ys, float)
    order = np.argsort(ys)
    out = ys.copy()
    cur = lo
    for i in order:
        out[i] = max(out[i], cur)
        cur = out[i] + min_gap
    if out.max() > hi:
        cur = hi
        for i in order[::-1]:
            out[i] = min(out[i], cur)
            cur = out[i] - min_gap
    return out


def variant_labels(con, ylim, args):
    """One end-of-curve label per construct, de-overlapped within each panel.

    The label is the construct_id -- the well ID from the LEFT_BLOCK / RIGHT_BLOCK plate
    map in tidy_monoculture_od.py (`Rescue_1011_1`, `T01A1470`). That is the name the
    plate is keyed on, and RESCUE_VARIANT in the same file maps it to the MPNN variant
    (`Rescue_1011_1` -> `T01A1011_t0p3_n000808`) when the full ID is wanted.

    This is a reference figure for telling curves apart, not the manuscript panel -- that
    is <stem>_rescue_temperature_errorbar.png, which carries no labels and is unchanged.
    It is rendered taller than its unlabelled twin (--label-aspect) to give the labels
    vertical room.
    """
    last_t = con["time_h"].max()
    end = (con[con["time_h"] == last_t]
           .loc[:, ["family_panel", "construct_id", "construct_class", "od", "temp_key",
                    "mpnn_variant_id"]]
           .copy())
    end["label"] = end["construct_id"]
    end["x"] = last_t + (last_t * args.label_pad_frac)

    # Assign by INDEX, not by concatenating group results: groupby yields groups in group
    # order, which matches row order only if the frame happens to be sorted by panel. It
    # is not, and concatenating silently pairs each label with another panel's y.
    gap = (ylim[1] - ylim[0]) * args.label_min_gap_frac
    end["y"] = np.nan
    for _, g in end.groupby("family_panel", observed=True, sort=False):
        end.loc[g.index, "y"] = _spread(g["od"].to_numpy(), ylim[0], ylim[1], gap)
    return end


def panel_temperature(constructs, controls, args, ew, ylim, ylab, label_variants=False):
    """Induced arm only, per family, rescued variants coloured by MPNN temperature.

    The parent keeps --parent-color and gets its own key at the head of the same discrete
    scale, so one legend covers both. Returns None if no rescued variant has a temperature
    (RESCUE_VARIANT empty in the tidy script), so the other figures still render.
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
    labels = family_labels(args, families)
    con["family_panel"] = pd.Categorical(
        con["family"].map(dict(zip(families, labels))), labels, ordered=True)
    ctl = pd.concat([ctl.assign(family_panel=lab) for lab in labels], ignore_index=True)
    ctl["family_panel"] = pd.Categorical(ctl["family_panel"], labels, ordered=True)

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="temp_key", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="temp_key", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(values=values, limits=levels, name=TEMP_LEGEND_TITLE)
    if args.logy:
        p += p9.scale_y_log10()
    if label_variants:
        lab = variant_labels(con, ylim, args)
        p += p9.geom_text(lab, p9.aes("x", "y", label="label", color="temp_key"),
                          size=round(args.label_size * args.font_scale),
                          ha="left", show_legend=False)
    xs = x_scale(args, label_room=label_variants)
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

    Returns None if the family has no rescued variant carrying an MPNN temperature.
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
    p += p9.scale_color_manual(values=values, limits=levels, name=TEMP_LEGEND_TITLE)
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


def panel_temperature_family_grid(constructs, controls, args, ew, ylim, ylab,
                                  families, labels, draw_trials=True):
    """2x2: family (rows) x induction (columns), with the TRIALS DRAWN, not averaged.

    The other by-trial figure spends a facet axis on the trial. This one spends it on the
    family and puts both trials in the same panel as separate curves, so a temperature
    that reproduces shows up as two curves lying on top of each other and one that does
    not shows up as a visible fork. That comparison is the whole point of the figure --
    pooling the trials into one mean would hide exactly the thing being looked at.

    Consequences worth stating, because they are easy to misread:
      * Every construct contributes TWO curves per panel, so a panel has twice the lines
        of the pooled figures. Two curves of the same colour are the same construct in two
        colonies, NOT two different variants.
      * Error bars are within-trial replicate spread (n=3), NOT trial-to-trial agreement.
        The trial-to-trial term is the GAP BETWEEN the paired curves; read it there.
      * Controls are drawn per trial too, for the same reason.
    """
    con = constructs.copy()
    ctl = controls.copy()

    resc = con["construct_class"] == CLASS_RESCUED
    unmapped = sorted(con.loc[resc & con["mpnn_temperature"].isna(),
                              "construct_id"].unique())
    if unmapped:
        print(f"  family-grid figure: no MPNN temperature for {unmapped} -- left out",
              file=sys.stderr)
        con = con[~(resc & con["mpnn_temperature"].isna())]
        resc = con["construct_class"] == CLASS_RESCUED
    if not resc.any():
        print("  family-grid figure SKIPPED: no rescued variant has an MPNN temperature",
              file=sys.stderr)
        return None

    con["temp_key"] = np.where(
        resc, con["mpnn_temperature"].map(lambda t: temp_label(t) if t == t else ""),
        CLASS_PARENT)
    present = [l for l in TEMP_LABELS if l in set(con.loc[resc, "temp_key"])]
    levels = [CLASS_PARENT] + present
    ramp = temp_colors(args)
    values = {CLASS_PARENT: args.temp_parent_color, **{l: ramp[l] for l in present}}
    con["temp_key"] = pd.Categorical(con["temp_key"], levels, ordered=True)

    # One drawn curve per (construct, trial) when the trials are shown separately;
    # without the trial in the key the two runs would be joined into a zigzag line.
    # draw_trials=False means the frame is already one row per construct x timepoint
    # (build_means_trial_unit collapsed it), so the construct alone is the series.
    if draw_trials:
        con["series"] = con["construct_id"].astype(str) + "|" + con["trial"].astype(str)
    else:
        con["series"] = con["construct_id"].astype(str)

    fam_map = dict(zip(families, labels))
    con["family_panel"] = pd.Categorical(
        con["family"].map(fam_map), labels, ordered=True)
    # Controls carry no family, so they are repeated into every family row -- the SAME
    # GFP and Blank wells drawn twice, not independent controls per family.
    ctl = pd.concat([ctl.assign(family_panel=lab) for lab in labels], ignore_index=True)
    ctl["family_panel"] = pd.Categorical(ctl["family_panel"], labels, ordered=True)
    ctl["ctrl_series"] = ctl["display"].astype(str) + "|" + ctl["family_panel"].astype(str)
    if draw_trials:
        ctl["ctrl_series"] = ctl["ctrl_series"] + "|" + ctl["trial"].astype(str)

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="temp_key", group="series")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="temp_key", group="series"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True, group_col="ctrl_series")
    p += p9.scale_color_manual(values=values, limits=levels, name=TEMP_LEGEND_TITLE)
    if args.logy:
        p += p9.scale_y_log10()
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    p += p9.facet_grid("family_panel ~ condition")
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def panel_family(constructs, controls, args, ew, ylim, ylab) -> p9.ggplot:
    """Induced arm only, one panel per rescue family, ordered T01A1011 | T01A1470.

    Each panel holds one parent and the variants derived from it, so a rescue is read as a
    within-family comparison rather than against the other family's curves. The controls
    carry no family of their own, so they are replicated into every panel -- these are the
    SAME GFP and Blank wells drawn twice, not independent controls per family.
    """
    induced = G.CONDITION_LABEL["M2"]
    con = constructs[constructs["condition"] == induced].copy()
    ctl = controls[controls["condition"] == induced]

    families = sorted(con["family"].unique())
    labels = family_labels(args, families)
    con["family_panel"] = pd.Categorical(
        con["family"].map(dict(zip(families, labels))), labels, ordered=True)
    ctl = pd.concat([ctl.assign(family_panel=lab) for lab in labels], ignore_index=True)
    ctl["family_panel"] = pd.Categorical(ctl["family_panel"], labels, ordered=True)

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="cls", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="cls", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(values=class_colors(args), limits=CLASS_ORDER,
                               name=CLASS_LEGEND_TITLE)
    if args.logy:
        p += p9.scale_y_log10()
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    p += p9.facet_wrap("~family_panel", nrow=1)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def panel_rescue(constructs, controls, args, ew, ylim, ylab,
                 both_conditions: bool = False) -> p9.ggplot:
    """Growth curves coloured by parent vs rescued variant.

    Default is the induced arm alone -- induction is what reveals the parents' fitness
    burden, so it is where a rescue would show. both_conditions=True keeps the uninduced
    arm as the control panel: a rescued variant that already differs from its parent
    WITHOUT induction is not showing rescue of an induction-dependent burden.
    """
    if both_conditions:
        con, ctl = constructs, controls
    else:
        induced = G.CONDITION_LABEL["M2"]
        con = constructs[constructs["condition"] == induced]
        ctl = controls[controls["condition"] == induced]

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="cls", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="cls", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(values=class_colors(args), limits=CLASS_ORDER,
                               name=CLASS_LEGEND_TITLE)
    if args.logy:
        p += p9.scale_y_log10()
    # Facet only when there are two arms to tell apart; on the single (induced) panel the
    # strip labels the one facet it contains, so it carries no information.
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    if both_conditions:
        p += p9.facet_wrap("~condition", nrow=1)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def make_plots(g: pd.DataFrame, args):
    """The two canonical figures: induced-only single panel, and both arms side by side.

    Shared y limits keep the two files directly comparable (they are separate files, not a
    composition -- see the note in G.make_plots for why)."""
    constructs, controls = split_series(g)
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012  # error-bar cap width
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    n = {k: constructs.query("cls == @k")["construct_id"].nunique() for k in CLASS_ORDER}
    fam = constructs.groupby("family")["construct_id"].nunique()
    print(f"rescue figures: {n[CLASS_PARENT]} parent / {n[CLASS_RESCUED]} rescued "
          f"constructs; families "
          + ", ".join(f"{k} = {int(v)}" for k, v in fam.items()))

    return (panel_rescue(constructs, controls, args, ew, ylim, ylab),
            panel_rescue(constructs, controls, args, ew, ylim, ylab,
                         both_conditions=True),
            panel_family(constructs, controls, args, ew, ylim, ylab),
            panel_temperature(constructs, controls, args, ew, ylim, ylab),
            panel_temperature(constructs, controls, args, ew, ylim, ylab,
                              label_variants=True))


def make_bytrial_plots(g: pd.DataFrame, args):
    """One trial x induction temperature figure per family, from a BY-TRIAL means frame.

    Takes its own y limits from `g`, so these figures are comparable with each other but
    NOT with the pooled figures make_plots returns -- the error bars are a different
    quantity and the limits are set from different numbers.
    """
    constructs, controls = split_series(g)
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    families = sorted(constructs["family"].unique())
    # Resolve strip text against the FULL family list so --family-label validates the way
    # it does for the faceted figures; each panel then takes its own entry by position.
    labels = family_labels(args, families)
    trials = sorted(int(t) for t in g["trial"].unique())
    print(f"by-trial temperature figures: {len(families)} famil"
          f"{'y' if len(families) == 1 else 'ies'} {families} x trials {trials}; "
          f"error bars are WITHIN-trial")
    per_family = [(fam, panel_temperature_bytrial(constructs, controls, args, ew, ylim,
                                                  ylab, fam, lab))
                  for fam, lab in zip(families, labels)]
    grid = panel_temperature_family_grid(constructs, controls, args, ew, ylim, ylab,
                                         families, labels)
    return per_family, grid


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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="rescue_monoculture")
    ap.add_argument("--trials", nargs="+", type=int, default=None, metavar="N",
                    help="restrict to these trial numbers; only meaningful once more than "
                         "one rescue plate has been combined")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"],
                    help="OD600 keeps the Blank at its real baseline; "
                         "OD600_corr flattens it to ~0")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="ID",
                    help="construct IDs to leave out of the figures (default: none)")
    ap.add_argument("--tmax", type=float, default=None, metavar="HOURS",
                    help="truncate every series at this timepoint. On trial 2 the "
                         "contaminated blanks only lift off after ~h9, so --tmax 10 keeps "
                         "the window where the media baseline is still flat")
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw an error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--errorbar-frac", dest="errorbar_width_frac", type=float, default=0.45,
                    help="error-bar stroke width as a fraction of --line-size; 0.45 is "
                         "tuned for 8 pt figures, 1.0 matches the line exactly")
    ap.add_argument("--errorbar-alpha", type=float, default=0.75,
                    help="error-bar opacity")
    ap.add_argument("--parent-color", default=PARENT_COLOR, metavar="HEX",
                    help=f"colour for the toxic parents (default {PARENT_COLOR})")
    ap.add_argument("--rescued-color", default=RESCUED_COLOR, metavar="HEX",
                    help=f"colour for the rescued variants (default {RESCUED_COLOR})")
    ap.add_argument("--temp-cmap", default=TEMP_CMAP, metavar="NAME",
                    help=f"matplotlib colormap for the temperature ladder "
                         f"(default {TEMP_CMAP}); must stay clear of --temp-parent-color")
    ap.add_argument("--temp-cmap-lo", type=float, default=0.0)
    ap.add_argument("--temp-cmap-hi", type=float, default=1.0)
    ap.add_argument("--temp-parent-color", default=TEMP_PARENT_COLOR, metavar="HEX",
                    help=f"parent colour on the TEMPERATURE figure only, kept separate "
                         f"from --parent-color (default {TEMP_PARENT_COLOR})")
    ap.add_argument("--blank-label", default=None, metavar="TEXT",
                    help="override the Blank legend key, e.g. "
                         "'Blank (media, contaminated)'. Use it whenever the blank wells "
                         "on the plate are not clean media, so the key does not claim "
                         "more than the wells support")
    ap.add_argument("--xbreaks", nargs="*", type=float, default=None, metavar="H",
                    help="explicit x-axis tick positions, e.g. --xbreaks 0 5 10. Use it "
                         "on faceted figures at large font sizes: auto breaks put a "
                         "label hard against each panel border and the two panels' "
                         "labels then collide across the seam")
    ap.add_argument("--x-expand-right", type=float, default=0.05, metavar="FRAC",
                    help="multiplicative headroom past the last timepoint (plotnine's "
                         "default is 0.05). Raise it so the final tick label sits inside "
                         "the panel instead of centred on its border")
    ap.add_argument("--panel-spacing", type=float, default=None, metavar="IN",
                    help="horizontal gap between facet panels, in inches")
    ap.add_argument("--only", nargs="+", default=None, metavar="FIG",
                    choices=["single", "both", "family", "temperature",
                             "temperature_labelled", "temperature_bytrial",
                             "temperature_familygrid",
                             "temperature_familygrid_trialunit"],
                    help="write only these figures (default: all five). Use it to give "
                         "one figure its own --line-size or aspect without re-writing the "
                         "others from the same run")
    ap.add_argument("--family-label", nargs="*", default=[], metavar="ID=TEXT",
                    help="replace a family's panel strip, e.g. --family-label "
                         "T01A1011='Severe NGS depletor'. Display only; the tidy table "
                         "keeps the design ID")
    ap.add_argument("--font-scale", type=float, default=1.0, metavar="X",
                    help="multiply every text size by X, rounded to whole points "
                         "(1.2 turns the 8/9 pt manuscript pair into 10/11)")
    ap.add_argument("--label-size", type=float, default=6.0,
                    help="point size of the end-of-curve variant labels")
    ap.add_argument("--label-pad-frac", type=float, default=0.015,
                    help="gap between a curve's last point and its label, as a fraction "
                         "of the time axis")
    ap.add_argument("--label-aspect", type=float, default=0.55,
                    help="height/width of the LABELLED figure; taller than --aspect so "
                         "the end labels have vertical room")
    ap.add_argument("--label-min-gap-frac", type=float, default=0.055,
                    help="minimum vertical gap between two labels, as a fraction of the "
                         "y range; raise it if labels still touch")
    ap.add_argument("--label-room-frac", type=float, default=0.62,
                    help="extra width added to the right of each panel for the end "
                         "labels, as a fraction of the time axis. The labels are drawn "
                         "in POINTS but this room is in DATA units, so a wider legend "
                         "key shrinks the panel and can clip them -- raise this, or "
                         "shorten --blank-label, if that happens")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the 2-panel (both arms) figure")
    ap.add_argument("--single-width-class", default="intermediate",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the single-panel (induced only) figure")
    ap.add_argument("--aspect", type=float, default=0.45)
    ap.add_argument("--bytrial-aspect", type=float, default=0.75, metavar="R",
                    help="height/width of the 2x2 trial x induction temperature grid. "
                         "0.75 matches the RFD3/LEAH _bytrial_both_ panels, so the two "
                         "sit at the same panel size in a deck (default: 0.75)")
    ap.add_argument("--single-aspect", type=float, default=0.70)
    args = ap.parse_args()

    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run tidy_monoculture_od.py in this directory first")

    if args.blank_label:
        # G.CTRL is the single source of the control legend text; overriding the entry
        # here keeps this script's figures honest without touching the shared module.
        G.CTRL["Blank (media)"]["label"] = args.blank_label
        print(f"blank legend key: {args.blank_label!r}")

    tidy = pd.read_csv(args.tidy)
    for col in ("construct_class", "family"):
        if col not in tidy.columns:
            sys.exit(f"{args.tidy.name} has no `{col}` column -- it was written by the "
                     f"metagenomic tidy script, not Rescue/tidy_monoculture_od.py")

    # A single-plate tidy table has no `trial` column. Synthesise one so report_depth has
    # something to count and --trials still works once plates are combined.
    if "trial" not in tidy.columns:
        tidy["trial"] = 1
        print(f"note: {args.tidy.name} has no `trial` column -- treating it as a single "
              f"trial. Error bars carry within-trial variance only.")

    if args.tmax is not None:
        n0, t0 = len(tidy), tidy["time_h"].max()
        tidy = tidy[tidy["time_h"] <= args.tmax]
        if tidy.empty:
            sys.exit(f"--tmax {args.tmax} is before the first timepoint")
        print(f"truncated at {args.tmax} h: {tidy['time_h'].nunique()} timepoints kept "
              f"(run went to {t0:.2f} h), {n0 - len(tidy):,} rows dropped")

    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)

    if args.trials:
        keep = [int(t) for t in args.trials]
        absent = sorted(set(keep) - set(tidy["trial"].astype(int)))
        if absent:
            sys.exit(f"--trials {absent} not present; available: "
                     f"{sorted(set(tidy['trial'].astype(int)))}")
        tidy = tidy[tidy["trial"].astype(int).isin(keep)]
        print(f"restricted to trial(s) {keep}: {len(tidy):,} rows")
    if tidy["condition"].isna().any():
        sys.exit("unmapped treatment(s): "
                 f"{sorted(tidy.loc[tidy['condition'].isna(), 'treatment'].unique())}")

    if args.exclude:
        absent = sorted(set(args.exclude) - set(tidy["construct_id"]))
        if absent:
            print(f"  WARNING: --exclude ID(s) not in the data: {absent}", file=sys.stderr)
        dropped = sorted(set(args.exclude) & set(tidy["construct_id"]))
        tidy = tidy[~tidy["construct_id"].isin(args.exclude)]
        print(f"excluded from figures: {dropped}")

    report_depth(tidy)

    g = build_means(tidy, args.value, args.error)
    n_con = g.query("sample_type == 'construct'")["construct_id"].nunique()
    n_ctl = g.query("sample_type != 'construct'")["construct_id"].nunique()
    obs = sorted(g.query("sample_type == 'construct'")["n"].unique())
    print(f"{n_con} constructs + {n_ctl} controls, {g['time_h'].nunique()} timepoints, "
          f"error = {args.error}, replicates per mean = {[int(x) for x in obs]}")

    print(f"palette: {CLASS_PARENT} = {args.parent_color}, "
          f"{CLASS_RESCUED} = {args.rescued_color}; "
          f"temperature figure parent = {args.temp_parent_color}, "
          f"ladder = {args.temp_cmap}")
    p_rescue, p_rescue_both, p_family, p_temp, p_temp_lab = make_plots(g, args)

    # By-trial temperature grids. Only meaningful on a table holding more than one trial;
    # on a single-plate table the grid would be a one-row facet of the pooled figure.
    bytrial, family_grid, family_grid_unit = [], None, None
    n_trials = tidy["trial"].nunique()
    if n_trials > 1:
        g_trial = build_means(tidy, args.value, args.error, by_trial=True)
        bytrial, family_grid = make_bytrial_plots(g_trial, args)

        # Trial as the unit of replication: wells -> per-trial mean -> mean across trials,
        # with the spread taken ACROSS trials. Its own y limits, since the error term is a
        # different quantity from every other figure here.
        gu = build_means_trial_unit(tidy, args.value, args.error)
        con_u, ctl_u = split_series(gu)
        ew_u = (gu["time_h"].max() - gu["time_h"].min()) * 0.012
        pad_u = 0.04 * (gu["ymax"].max() - gu["ymin"].min())
        ylim_u = (float(gu["ymin"].min() - pad_u), float(gu["ymax"].max() + pad_u))
        ylab_u = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr")
                                 else "")
        fams_u = sorted(con_u["family"].unique())
        labs_u = family_labels(args, fams_u)
        n_u = sorted(gu.query("sample_type == 'construct'")["n"].unique())
        print(f"trial-unit figure: n = {[int(x) for x in n_u]} TRIALS per mean, "
              f"error = {args.error} ACROSS trials (1 d.f. at n=2)")
        family_grid_unit = panel_temperature_family_grid(
            con_u, ctl_u, args, ew_u, ylim_u, ylab_u, fams_u, labs_u, draw_trials=False)
    else:
        print(f"by-trial temperature figures SKIPPED: {args.tidy.name} holds "
              f"{n_trials} trial")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for key, p, stem, wc, asp in (
        ("single", p_rescue, f"{args.stem}_rescue_errorbar",
         args.single_width_class, args.single_aspect),
        ("both", p_rescue_both, f"{args.stem}_rescue_both_errorbar",
         args.width_class, args.aspect),
        ("family", p_family, f"{args.stem}_rescue_family_errorbar",
         args.width_class, args.aspect),
        ("temperature", p_temp, f"{args.stem}_rescue_temperature_errorbar",
         args.width_class, args.aspect),
        ("temperature_labelled", p_temp_lab,
         f"{args.stem}_rescue_temperature_labelled_errorbar",
         args.width_class, args.label_aspect),
        *[("temperature_bytrial", p_bt,
           f"{args.stem}_rescue_temperature_bytrial_{fam}_errorbar",
           args.width_class, args.bytrial_aspect)
          for fam, p_bt in bytrial],
        ("temperature_familygrid", family_grid,
         f"{args.stem}_rescue_temperature_familygrid_errorbar",
         args.width_class, args.bytrial_aspect),
        ("temperature_familygrid_trialunit", family_grid_unit,
         f"{args.stem}_rescue_temperature_familygrid_trialunit_{args.error}_errorbar",
         args.width_class, args.bytrial_aspect),
    ):
        if args.only and key not in args.only:
            continue
        if p is None:          # temperature figure with no mapping to plot
            continue
        if args.font_scale != 1.0:
            p = p + font_override(args.font_scale)
        if args.panel_spacing is not None:
            p = p + p9.theme(panel_spacing_x=args.panel_spacing)
        w, h = save_plotnine(p, args.outdir / stem, width_class=wc, aspect=asp)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
