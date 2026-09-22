#!/usr/bin/env python3
"""
Monoculture growth curves (plotnine): replicate-averaged OD600 vs time, coloured by the
3-class NGS read-change call, with error bars.

Reads the tidy table from tidy_monoculture_od.py.

Design choices baked in:
  * replicates (n=3) averaged per construct x condition x timepoint; error bars = SD
    (or SEM via --error sem), drawn every --errorbar-every timepoints to stay readable
  * lines only -- no point markers
  * colour = the 3-class DESeq2 call (Depleted / Not significant / Enriched) from
    colors.py. Named after what the NGS assay measures, not after the inference.
  * NO per-construct legend. Legend is the 3-class key plus two control keys.
  * GFP and the media Blank are drawn in their own fixed colours.

Writes two figures -- the only two monoculture curves this project keeps:
  <stem>_toxicity3_errorbar.png       induced arm only, single panel
  <stem>_toxicity3_both_errorbar.png  uninduced | induced, two panels

Everything else this script used to emit (the continuous log2FC colourbar, the diverging /
symmetric / dead-zone ramps, the slide variants, the 2-class Toxic/Nontoxic panels, the
induced/uninduced ratio plots) was colour-scheme and layout exploration and was removed
2026-08-09: the 3-class error-bar pair is canonical. Recover from git if ever needed.

Usage:
    python plot_monoculture_growth.py
    python plot_monoculture_growth.py --logy --error sem --value OD600_corr
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as p9

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                   # .../ToxicityFilter_mfix
sys.path.insert(0, str(REPO))
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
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

# Three-class call, the canonical colouring. Same depletion rule as the binary call, plus
# its mirror on the enrichment side:
#   Depleted         padj < 0.05 AND log2FC < -1     (depleted after induction)
#   Enriched         padj < 0.05 AND log2FC > +1     (enriched after induction)
#   Not significant  everything else -- NOT evidence of good behaviour, just no detected
#                    induction-dependent change (see the assay note in CLAUDE.md)
# A 2-class panel folds Enriched into the grey; on the trial-2 set that hid 3 of 13
# constructs, which is why that variant is gone.
# Category order remains negative -> neutral -> positive; the display legend is reversed
# to Enriched / Not significant / Depleted. Named after the NGS read-count change after
# induction, not after an interpretation: "Depleted" is the observation, "toxic" is the
# inference drawn from it.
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
    """Average replicates per construct x condition x timepoint.

    by_trial=True adds `trial` to the groupby key and a `trial_panel` strip column, so the
    trials stay apart instead of being pooled. Its error bars are therefore WITHIN-trial;
    the pooled default's additionally carry between-trial variance. Build whichever frame
    the figure needs -- one cannot be filtered into the other.

    by_trial=False is the default and is byte-for-byte the pre-2026-09-03 behaviour, so
    Fig 1c and the metagenomic-plate figures are unaffected.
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
    """GFP + Blank layers. `legend` controls which panel carries the Control key.

    Only controls actually present in `controls` get a legend key.

    group_col is the column that separates one drawn control CURVE from another; the
    legend still keys off `display`. It only ever needs overriding on a frame that holds
    more than one row per (display, timepoint) inside a single panel -- a by-trial frame
    whose trials are drawn together, where the default would connect trial 1's GFP to
    trial 2's and zigzag. Default "display" is the pre-existing behaviour.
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
    """Draw the uncertainty on a series as error bars, thinned by --errorbar-every.

    Bars map to `color`, so they inherit each series' own class colour; controls pass
    `fixed` instead and keep their CTRL colour. Call this before the matching geom_line so
    the line is drawn on top of its own bars.

    Stroke width is line_size * args.errorbar_width_frac (default 0.45, tuned for the 8 pt
    manuscript figures); args.errorbar_alpha (default 0.75) sets opacity independently, so
    a bar at equal stroke width still reads as fainter than its own fully-opaque line.
    Both are read with getattr because plot_monoculture_subset.py's CLI does not define
    them.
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
    """Growth curves coloured by the 3-class NGS read-change call.

    Default is the induced arm alone, since that is where the depletion phenotype shows.
    both_conditions=True keeps the uninduced arm too and lets facet_wrap lay them out
    side by side -- the uninduced panel is the control, because a construct that already
    differs from GFP WITHOUT induction is not showing an induction-dependent burden.
    """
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
    # Facet only when there are two arms to tell apart. On the single (induced) panel
    # the strip labels the one facet it contains, so it carries no information -- it
    # just puts a grey "Induced" bar across the top of the figure.
    #
    # by_trial adds the trial dimension: with both arms that is a trial x condition grid,
    # without them a single row of trial panels. `trial_panel` is required on the frame --
    # build_means(by_trial=True) is what puts it there.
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
    """The two canonical figures: induced-only single panel, and both arms side by side.

    They are NOT composed: plotnine's Beside forces equal grid cells and Compose.save()
    ignores width/height, so a 1-panel + 2-panel composition cannot be given matching
    panel widths or an exact physical size. Shared y limits keep the two files directly
    comparable."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="monoculture_growth_curves")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"],
                    help="OD600 keeps the Blank at its real baseline; "
                         "OD600_corr flattens it to ~0")
    ap.add_argument("--exclude", nargs="*", default=EXCLUDE_CONSTRUCTS,
                    metavar="ID", help="construct IDs to leave out of the figure; "
                                       "bare --exclude plots everything")
    ap.add_argument("--tmax", type=float, default=None, metavar="HOURS",
                    help="truncate every series at this timepoint. The last read AT OR "
                         "BEFORE it is kept, so a 15-min read interval lands the final "
                         "point up to 15 min short of the value you pass. The y range is "
                         "recomputed from the truncated data, so a truncated figure is "
                         "NOT axis-comparable with an untruncated one")
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw an error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--errorbar-frac", dest="errorbar_width_frac", type=float, default=0.45,
                    help="error-bar stroke width as a fraction of --line-size; 0.45 is "
                         "tuned for 8 pt figures, 1.0 matches the line exactly")
    ap.add_argument("--errorbar-alpha", type=float, default=0.75,
                    help="error-bar opacity")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the 2-panel (both arms) figure")
    ap.add_argument("--single-width-class", default="intermediate",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the single-panel (induced only) figure")
    ap.add_argument("--aspect", type=float, default=0.45,
                    help="height/width of the 2-panel figure")
    ap.add_argument("--single-aspect", type=float, default=0.70,
                    help="height/width of the single-panel figure; the default makes both "
                         "the same physical height, and is tall enough that the 3-class "
                         "key plus Control legend do not overflow")
    args = ap.parse_args()

    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run tidy_monoculture_od.py first")

    tidy = pd.read_csv(args.tidy)

    if args.tmax is not None:
        n0, t0 = len(tidy), tidy["time_h"].max()
        tidy = tidy[tidy["time_h"] <= args.tmax]
        if tidy.empty:
            sys.exit(f"--tmax {args.tmax} is before the first timepoint")
        print(f"truncated at {args.tmax} h: {tidy['time_h'].nunique()} timepoints kept "
              f"(run went to {t0:.2f} h), {n0 - len(tidy):,} rows dropped")

    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(CONDITION_LABEL), CONDITION_ORDER, ordered=True)
    if tidy["condition"].isna().any():
        sys.exit(f"unmapped treatment(s): {sorted(tidy.loc[tidy['condition'].isna(), 'treatment'].unique())}")

    if args.exclude:
        absent = sorted(set(args.exclude) - set(tidy["construct_id"]))
        if absent:
            print(f"  WARNING: --exclude ID(s) not in the data: {absent}", file=sys.stderr)
        dropped = sorted(set(args.exclude) & set(tidy["construct_id"]))
        tidy = tidy[~tidy["construct_id"].isin(args.exclude)]
        print(f"excluded from figure: {dropped}")

    g = build_means(tidy, args.value, args.error)
    n_con = g.query("sample_type == 'construct'")["construct_id"].nunique()
    print(f"{n_con} constructs + {g.query('sample_type != \"construct\"')['construct_id'].nunique()} controls, "
          f"{g['time_h'].nunique()} timepoints, error = {args.error}")

    p_tox3, p_tox3_both = make_plots(g, args)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for p, stem, wc, asp in (
        (p_tox3, f"{args.stem}_toxicity3_errorbar",
         args.single_width_class, args.single_aspect),
        (p_tox3_both, f"{args.stem}_toxicity3_both_errorbar",
         args.width_class, args.aspect),
    ):
        w, h = save_plotnine(p, args.outdir / stem, width_class=wc, aspect=asp)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
