#!/usr/bin/env python3
"""Plot rescue-variant and parent growth from pooled/rescue_pooled_tidy.csv.

Takes no arguments; _BASE and FIGURES below hold every setting. Writes one supplemental
panel per parent family (replicate rows x induction columns, error bars = SD of the three
wells in one run) and Figure 5d (induced only, mean of the two run means, error bars =
SEM across those means -- at n=2, half the gap between them).
"""

from __future__ import annotations

import os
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
REPO = HERE.parents[3]                   # repo root, 4 levels up; moving this file breaks it
sys.path.insert(0, str(PARENT_DIR))
sys.path.insert(0, str(REPO))

import plot_monoculture_growth as G  # noqa: E402
from figures.plotnine_style import save_plotnine  # noqa: E402
from figures.figure_style import FS  # noqa: E402

# Both labels must match construct_class in the tidy table. CLASS_PARENT doubles as a
# level of the temperature colour scale, because parent rows have no mpnn_temperature.
CLASS_PARENT = "Parent (toxic)"
CLASS_RESCUED = "Rescued variant"
# Order of the construct-class category. A construct_class missing from this list stops
# the run instead of quietly vanishing from the plot.
CLASS_ORDER = [CLASS_PARENT, CLASS_RESCUED]

TEMP_BINS = [0.3, 0.5, 0.7, 1.0, 10.0, 100.0]
TEMP_LABELS = ["T=0.3", "T=0.5", "T=0.7", "T=1.0", "T=10", "T=100"]
TEMP_CMAP = "viridis"
TEMP_LEGEND_TITLE = "MPNN Temperature"
# Display high-to-low temperature, then the parent.
TEMP_PARENT_COLOR = "#FC434F"

# Family values are the parent IDs, written by Rescue/tidy_monoculture_od.py.
FAMILY_STRIP = "{family} family"

# Facet strip for each run. The two runs are replicates of the same plate layout.
TRIAL_STRIP = "Replicate {trial}"

# Fixed settings for the two supplemental family panels and main Figure 5d.
TIDY = HERE / "pooled" / "rescue_pooled_tidy.csv"
OUTDIR = HERE / "pooled"
TMAX_H = 12.0

# Panel strip / title text per family. DISPLAY ONLY -- `family` in the tidy table stays the
# parent design ID.
FAMILY_LABEL = {
    "T01A1011": "Severe NGS Depletor",
    "T01A1470": "Moderate NGS Depletor",
}

# True while the standardization exploration pins every text element to one point size.
STD = bool(os.environ.get("FIG_STD_FONT_PT"))

# Strip titles used only under that override: the shipped wording needs more width than one
# facet gets on a 3-inch canvas, so it wraps onto a second line instead of colliding.
STD_FAMILY_LABEL = {
    "T01A1011": "Severe\nNGS Depletor",
    "T01A1470": "Moderate\nNGS Depletor",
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

# bytrial: one file per family, error bars = SD of the three wells in one run.
# trialunit: one file, both families side by side, error bars = SEM of the two run means.
FIGURES = (
    dict(kind="bytrial", stem="rescue_pooled_to12h",
         over=dict(error="sd", xbreaks=[0, 3, 6, 9, 12],
                   font_scale=1.0, aspect=0.75)),
    # Figure 5d.
    dict(kind="trialunit", stem="rescue_pooled_to12h_big",
         over=dict(error="sem", data_line_size=1.5, xbreaks=[0, 4, 8, 12],
                   font_scale=1.5, aspect=0.675)),
)


def settings(**over) -> SimpleNamespace:
    """The frozen settings, with this figure's overrides applied."""
    return SimpleNamespace(**{**_BASE, **over})


def family_labels(families) -> list[str]:
    """Display labels in family order, one per family.

    A family missing from FAMILY_LABEL falls back to FAMILY_STRIP. A FAMILY_LABEL key that
    names no family on the plate exits instead.
    """
    labels = STD_FAMILY_LABEL if STD else FAMILY_LABEL
    unknown = sorted(set(labels) - set(families))
    if unknown:
        sys.exit(f"FAMILY_LABEL names {unknown}, which is not on the plate; families are "
                 f"{sorted(families)}")
    return [labels.get(f, FAMILY_STRIP.format(family=f)) for f in families]


def x_scale(args, label_room: bool):
    """Build the x scale from args.xbreaks and expand settings; None if neither is set."""
    kw = {}
    if args.xbreaks:
        kw["breaks"] = list(args.xbreaks)
    if label_room:
        kw["expand"] = (0.06, 0, args.label_room_frac, 0)
    elif args.x_expand_right != 0.05:
        kw["expand"] = (0.05, 0, args.x_expand_right, 0)
    return p9.scale_x_continuous(**kw) if kw else None


def font_override(scale: float) -> p9.theme:
    """Multiply every shared FS size by `scale` and round to whole points.

    One factor for every key, so the title-over-body hierarchy survives. Nothing clamps
    the result: a small enough scale can push text below the project's 6 pt minimum.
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


def std_compact() -> p9.theme:
    """Legend beside the panels with tightened keys, for the standardization override.

    The keys are squeezed hard because a right-hand legend costs the same width whatever
    the canvas is, and the two facets have to share whatever is left of three inches.
    """
    return p9.theme(
        legend_position="right", legend_box="vertical",
        legend_direction="vertical", legend_title_position="top",
        legend_key_width=10, legend_key_height=7,
        legend_key_spacing_y=1, legend_spacing=3,
        legend_box_spacing=0.02, legend_margin=0,
        # Without a gap the last tick of one facet and the first of the next read as one
        # number, so "12" beside "0" becomes "120".
        panel_spacing_x=0.07,
    )


def build_means(tidy: pd.DataFrame, value: str, error: str,
                by_trial: bool = False) -> pd.DataFrame:
    """Average the wells for each construct at each condition and timepoint.

    With by_trial=True each run is grouped on its own, so `sd` spans the wells inside one
    run. Without it, wells from both runs pool and `sd` also absorbs run-to-run variation.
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
    """Average wells within runs, then compute mean and error across run means.

    With two runs, SD = abs(t1-t2)/sqrt(2) and SEM = abs(t1-t2)/2 (one degree of freedom).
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
    """One panel per parent family, induced wells only, variants colored by temperature.

    Parents form their own color category instead of a temperature; only the legend text
    gives them a number. Returns None if no variant carries an MPNN temperature.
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
    """Plot one family with run rows, induction columns, and temperature colors.

    Errors are within-run well spread. Returns None when no variant has a temperature.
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

    # Controls already carry trial and condition, so facet_grid places them as-is; unlike
    # the family panels, no control row is duplicated here.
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
    xs = x_scale(args, label_room=False)
    if xs is not None:
        p += xs
    p += p9.facet_grid("trial_panel ~ condition")
    # Family is fixed here, not faceted, so only the title names it.
    p += p9.ggtitle(family_label)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def geometry(g: pd.DataFrame, args):
    """Derive cap width, y limits, and axis label from this panel's means and errors."""
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")
    return ew, ylim, ylab


def make_bytrial_plots(g: pd.DataFrame, args):
    """One figure per parent family: replicate rows x induction columns.

    Takes a frame from build_means(..., by_trial=True) and returns [(family, plot)] in
    family order. A plot is None when that family has no temperature-carrying variant.
    """
    constructs, controls = split_series(g)
    ew, ylim, ylab = geometry(g, args)

    families = sorted(constructs["family"].unique())
    # Pass the whole family list at once: checking one family at a time would reject the
    # other family's label as a name that is not on the plate.
    labels = family_labels(families)
    trials = sorted(int(t) for t in g["trial"].unique())
    print(f"  by-replicate figures: families {families} x replicates {trials}; "
          f"error bars are WITHIN-replicate ({args.error})")
    return [(fam, panel_temperature_bytrial(constructs, controls, args, ew, ylim,
                                            ylab, fam, lab))
            for fam, lab in zip(families, labels)]


def report_depth(tidy: pd.DataFrame) -> None:
    """Print the well count behind each construct (both runs pooled) and flag short ones."""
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

    # Both canonical figures are replicate-resolved and mean nothing on a one-plate
    # table, so fail loudly rather than emit misdescribed error bars.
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
            if STD:
                # One size for every element, so the per-figure font_scale is dropped here.
                p = p + std_compact()
            elif args.font_scale != 1.0:
                p = p + font_override(args.font_scale)
            w, h = save_plotnine(p, OUTDIR / name,
                                 width_class=args.width_class, aspect=args.aspect)
            print(f"  wrote {OUTDIR / name}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
