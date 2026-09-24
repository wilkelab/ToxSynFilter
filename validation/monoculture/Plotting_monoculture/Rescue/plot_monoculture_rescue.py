#!/usr/bin/env python3
"""Plot rescue-variant and parent growth from pooled/rescue_pooled_tidy.csv.

Uses the fixed settings below; takes no arguments. Writes two supplemental
family panels (replicate x induction, within-replicate SD, three wells) and
Figure 6d (induced, means across two runs, SEM of run means).
At n=2, SEM is half the difference between run means. Panel types use separate
y limits and error terms. Variants use viridis temperatures; parents and
controls have separate colors.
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

# Construct classes match the tidy table; CLASS_PARENT also keys the temperature scale.
CLASS_PARENT = "Parent (toxic)"
CLASS_RESCUED = "Rescued variant"
# Validate construct classes so plate-map changes cannot drop wells unnoticed.
CLASS_ORDER = [CLASS_PARENT, CLASS_RESCUED]

# Sample six fixed viridis slots so colors are stable across tested subsets.
# Figure 6b darkens the top two slots; this growth plot uses unmodified viridis.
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

# Fixed settings for the two supplemental family panels and main Figure 6d.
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

# bytrial: one file per family, within-run SD (three wells).
# trialunit: both families, SEM across two run means. Each view sets its y limits.
# Explicit x breaks keep tick labels clear of facet boundaries.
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
    """Resolve display labels in family order, rejecting unknown keys in FAMILY_LABEL."""
    unknown = sorted(set(FAMILY_LABEL) - set(families))
    if unknown:
        sys.exit(f"FAMILY_LABEL names {unknown}, which is not on the plate; families are "
                 f"{sorted(families)}")
    return [FAMILY_LABEL.get(f, FAMILY_STRIP.format(family=f)) for f in families]


def x_scale(args, label_room: bool):
    """Return an optional x scale with explicit breaks to avoid facet-edge label overlap."""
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
    """Scale shared font sizes to whole points, preserving hierarchy and a 6-point floor."""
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
    """Average wells by construct, condition, and timepoint, retaining construct_class.

    by_trial separates runs and their within-run errors; pooling includes run variation.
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
    """Plot induced growth by family, coloring variants by MPNN temperature.

    Parent temperature text is a display label; parents retain a separate data key.
    Returns None when no variant has a temperature.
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
    """Derive cap width, y limits, and axis label from this panel's means and errors."""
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
