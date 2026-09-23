#!/usr/bin/env python3
"""Plot growth by predicted group for the RFD3-style monoculture plates.

Reads tidy tables with construct_class; classes are model predictions, while
growth is the measured outcome. Each trial is a colony on the same plate.
Writes pooled, by-colony, and colony-mean panels; --only selects a view.
Pooled/by-colony panels share limits. Colony-mean panels use their own limits
and quantify between-colony variation, not between-run variation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
from colors import TOXIC, ENRICHED  # noqa: E402

DEFAULT_TIDY = HERE / "rfd3_monoculture_od_tidy.csv"

# Colors label model predictions here, not measured NGS classes.
# LEAH overrides: --safe-color "#ADADAD" --safe-label Nontoxic.
# Alternative LEAH palette: --toxic-color "#650762" --safe-color "#92A3CD";
# use --toxic-label/--safe-label for its TP/TN legend text.
CLASS_TOXIC = "Toxic"
CLASS_SAFE = "Nontoxic and natural"
CLASS_ORDER = [CLASS_TOXIC, CLASS_SAFE]
CLASS_LEGEND_TITLE = "Predicted groups"

# Facet strip for the by-trial figures. Fixed text, deliberately not a CLI option: on
# every plate in this directory the two series are replicates of one another, and letting
# each figure name them differently is how the same quantity ended up called "Trial" on
# one panel and "Colony" on another.
TRIAL_STRIP = "Replicate {trial}"


def build_means(tidy: pd.DataFrame, value: str, error: str,
                by_trial: bool) -> pd.DataFrame:
    """Average wells by construct, condition, and timepoint, retaining predicted class.

    by_trial=True separates colonies (two wells each); otherwise pools four wells.
    """
    keys = ["condition", "construct_id", "construct_class", "sample_type", "time_h"]
    if by_trial:
        keys.insert(0, "trial")
    g = (tidy.groupby(keys, observed=True, dropna=False)
         .agg(od=(value, "mean"), sd=(value, "std"), n=(value, "size"))
         .reset_index())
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
    """Average wells within colonies, then compute mean and error across colony means.

    Both colonies share a plate run, so this estimates colony variation only.
    With two colonies, SD = abs(t1-t2)/sqrt(2) and SEM = abs(t1-t2)/2.
    """
    keys = ["condition", "construct_id", "construct_class", "sample_type", "time_h"]
    per_trial = (
        tidy.groupby(keys + ["trial"], observed=True, dropna=False)
        .agg(od_trial=(value, "mean"), n_wells=(value, "size"))
        .reset_index()
    )
    g = (
        per_trial.groupby(keys, observed=True, dropna=False)
        .agg(od=("od_trial", "mean"), sd=("od_trial", "std"), n=("od_trial", "size"),
             n_wells=("n_wells", "sum"))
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


def class_colors(args) -> dict[str, str]:
    return {CLASS_TOXIC: args.toxic_color, CLASS_SAFE: args.safe_color}


def panel(g, args, ew, ylim, ylab, both_conditions: bool, by_trial: bool,
          by_class: bool = False) -> p9.ggplot:
    """Plot predicted-group growth with optional induction and colony facets.

    Controls retain their actual colony assignments.
    """
    constructs, controls = split_series(g)
    if not both_conditions:
        induced = G.CONDITION_LABEL["M2"]
        constructs = constructs[constructs["condition"] == induced]
        controls = controls[controls["condition"] == induced]

    p = p9.ggplot()
    p = G.add_uncertainty(p, constructs, args, ew, map_to="cls", group="construct_id")
    p += p9.geom_line(
        constructs, p9.aes("time_h", "od", color="cls", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, controls, args, ew, legend=True)
    p += p9.scale_color_manual(values=class_colors(args), limits=CLASS_ORDER,
                               labels=[args.toxic_label, args.safe_label],
                               name=CLASS_LEGEND_TITLE)
    # Put the safe group first in the legend without changing class/facet order.
    p += p9.guides(color=p9.guide_legend(reverse=True))
    if args.logy:
        p += p9.scale_y_log10()
    if args.xbreaks:
        p += p9.scale_x_continuous(breaks=list(args.xbreaks))

    # Facet only on what there is more than one of. A strip that labels the single facet
    # it contains carries no information -- it just puts a grey bar across the figure.
    # by_class replaces the trial rows with the predicted-group rows. It is what a 2x2
    # becomes once the trials have been collapsed into the error term: the trial axis is
    # gone, so the row dimension is spent on the contrast the figure is actually about.
    if by_class and both_conditions:
        p += p9.facet_grid(rows="cls", cols="condition")
    elif by_class:
        p += p9.facet_wrap("~cls", nrow=1)
    elif by_trial and both_conditions:
        p += p9.facet_grid(rows="trial_panel", cols="condition")
    elif by_trial:
        p += p9.facet_wrap("~trial_panel", nrow=1)
    elif both_conditions:
        p += p9.facet_wrap("~condition", nrow=1)

    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


def report_depth(tidy: pd.DataFrame) -> None:
    """Print replicate depth per construct so reduced-n series are never implicit."""
    con = tidy[tidy["sample_type"] == "construct"]
    per_trial = (con.groupby(["construct_id", "trial", "treatment"])["well_uid"].nunique()
                 .groupby("construct_id").min())
    pooled = (con.groupby(["construct_id", "treatment"])["well_uid"].nunique()
              .groupby("construct_id").min())
    nmax = int(pooled.max())

    trials = sorted(int(t) for t in tidy["trial"].unique())
    print(f"trials (colonies) present: {trials}  |  "
          f"{int((pooled == nmax).sum())}/{len(pooled)} constructs @ n={nmax} pooled, "
          f"n={int(per_trial.max())} per trial")
    for cid, n in pooled[pooled < nmax].items():
        print(f"  REDUCED n: {cid} @ n={int(n)} -- plotted, but its mean rests on fewer "
              f"wells than the rest of the figure, so its error bars are not comparable")
    print("  CAVEAT: the two trials are two COLONIES on the same plate in the same run, "
          "so pooled error\n          bars carry between-colony variance only -- not "
          "between-run or between-day.")


def report_endpoint(tidy: pd.DataFrame, value: str) -> None:
    """Per-construct endpoint OD in each arm -- the number behind each curve's right end.

    Printed because the induced-arm figure is the whole claim: it makes the per-construct
    outcome auditable without reading the PNG, and shows any construct whose two colonies
    disagree.
    """
    last = tidy["time_h"].max()
    end = tidy[tidy["time_h"] == last]
    tab = (end.pivot_table(index=["construct_class", "construct_id"], columns="treatment",
                           values=value, aggfunc="mean")
           .rename(columns=G.CONDITION_LABEL).round(3))
    spread = (end[end["treatment"] == "M2"]
              .groupby(["construct_class", "construct_id", "trial"])[value].mean()
              .groupby(["construct_class", "construct_id"]).agg(lambda s: s.max() - s.min()))
    tab["Induced trial1-vs-2 gap"] = spread.round(3)
    print(f"\nendpoint {value} at t = {last:.2f} h (mean of all wells):")
    print(tab.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="rfd3_monoculture")
    ap.add_argument("--trials", nargs="+", type=int, default=None, metavar="N",
                    help="restrict to these trial (colony) numbers")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"],
                    help="OD600 keeps the Blank at its real baseline; "
                         "OD600_corr flattens it to ~0")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="ID",
                    help="construct IDs to leave out of the figures (default: none)")
    ap.add_argument("--tmax", type=float, default=None, metavar="HOURS",
                    help="truncate every series at this timepoint")
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw an error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--errorbar-frac", dest="errorbar_width_frac", type=float, default=0.45,
                    help="error-bar stroke width as a fraction of --line-size; 0.45 is "
                         "tuned for 8 pt figures, 1.0 matches the line exactly")
    ap.add_argument("--errorbar-alpha", type=float, default=0.75)
    ap.add_argument("--toxic-color", default=TOXIC, metavar="HEX",
                    help=f"colour for the predicted-toxic group (default {TOXIC})")
    ap.add_argument("--safe-color", default=ENRICHED, metavar="HEX",
                    help=f"colour for the predicted nontoxic-and-natural group (default "
                         f"{ENRICHED}, matching ../results_trial2/"
                         f"trial2_toxicity3_errorbar.png)")
    ap.add_argument("--toxic-label", default=CLASS_TOXIC, metavar="TEXT",
                    help=f"LEGEND TEXT for the toxic group (default \"{CLASS_TOXIC}\"). "
                         f"Display only, like --safe-label. NOTE: relabelling these as "
                         f"outcomes (\"TP\"/\"TN\") makes the legend TITLE "
                         f"\"{CLASS_LEGEND_TITLE}\" read oddly -- a prediction and a "
                         f"scored prediction are different things. Nothing enforces "
                         f"agreement between the two; check the pairing by eye")
    ap.add_argument("--safe-label", default=CLASS_SAFE, metavar="TEXT",
                    help=f"LEGEND TEXT for the nontoxic group (default \"{CLASS_SAFE}\"). "
                         f"Display only -- it does not touch `construct_class` in the "
                         f"tidy table, so the data still records which filters the group "
                         f"passed. Shortening it to \"Nontoxic\" drops the naturalness "
                         f"half of the claim from the legend; the group is still the "
                         f"double-filter pass either way")
    ap.add_argument("--xbreaks", nargs="*", type=float, default=None, metavar="H",
                    help="explicit x-axis tick positions, e.g. --xbreaks 0 5 10. Use it "
                         "on the faceted figures: auto breaks put a label hard against "
                         "each panel border and the two panels' labels then collide")
    ap.add_argument("--panel-spacing", type=float, default=None, metavar="IN",
                    help="horizontal gap between facet panels, in inches")
    ap.add_argument("--only", nargs="+", default=None, metavar="FIG",
                    choices=["single", "both", "bytrial", "bytrial_both",
                             "trialunit_classgrid", "trialunit_both"],
                    help="write only these figures (default: all six)")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the 2-panel figures")
    ap.add_argument("--single-width-class", default="intermediate",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the single-panel (induced only) figure")
    ap.add_argument("--aspect", type=float, default=0.45)
    ap.add_argument("--single-aspect", type=float, default=0.70)
    ap.add_argument("--grid-aspect", type=float, default=0.75,
                    help="height/width of the 2x2 trial x induction grid")
    args = ap.parse_args()


    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run tidy_monoculture_od.py in this directory "
                 f"first")

    tidy = pd.read_csv(args.tidy)
    for col in ("construct_class", "trial"):
        if col not in tidy.columns:
            sys.exit(f"{args.tidy.name} has no `{col}` column -- it was written by "
                     f"another plate's tidy script, not RFD3/tidy_monoculture_od.py")

    if args.tmax is not None:
        n0, t0 = len(tidy), tidy["time_h"].max()
        tidy = tidy[tidy["time_h"] <= args.tmax]
        if tidy.empty:
            sys.exit(f"--tmax {args.tmax} is before the first timepoint")
        print(f"truncated at {args.tmax} h: {tidy['time_h'].nunique()} timepoints kept "
              f"(run went to {t0:.2f} h), {n0 - len(tidy):,} rows dropped")

    tidy["condition"] = pd.Categorical(
        tidy["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)
    if tidy["condition"].isna().any():
        sys.exit("unmapped treatment(s): "
                 f"{sorted(tidy.loc[tidy['condition'].isna(), 'treatment'].unique())}")

    if args.trials:
        keep = [int(t) for t in args.trials]
        absent = sorted(set(keep) - set(tidy["trial"].astype(int)))
        if absent:
            sys.exit(f"--trials {absent} not present; available: "
                     f"{sorted(set(tidy['trial'].astype(int)))}")
        tidy = tidy[tidy["trial"].astype(int).isin(keep)]
        print(f"restricted to trial(s) {keep}: {len(tidy):,} rows")

    if args.exclude:
        absent = sorted(set(args.exclude) - set(tidy["construct_id"]))
        if absent:
            print(f"  WARNING: --exclude ID(s) not in the data: {absent}", file=sys.stderr)
        dropped = sorted(set(args.exclude) & set(tidy["construct_id"]))
        tidy = tidy[~tidy["construct_id"].isin(args.exclude)]
        print(f"excluded from figures: {dropped}")

    report_depth(tidy)

    pooled = build_means(tidy, args.value, args.error, by_trial=False)
    per_trial = build_means(tidy, args.value, args.error, by_trial=True)

    n_con = pooled.query("sample_type == 'construct'")["construct_id"].nunique()
    n_ctl = pooled.query("sample_type != 'construct'")["construct_id"].nunique()
    print(f"{n_con} constructs + {n_ctl} controls, {pooled['time_h'].nunique()} "
          f"timepoints, error = {args.error}, wells per pooled mean = "
          f"{sorted(int(x) for x in pooled.query('sample_type == \"construct\"')['n'].unique())}")
    n_cls = (pooled.query("sample_type == 'construct'")
             .groupby("construct_class")["construct_id"].nunique())
    print("predicted groups: "
          + ", ".join(f"{k} = {int(v)}" for k, v in n_cls.items())
          + f"  |  palette: {CLASS_TOXIC} = {args.toxic_color}, "
            f"{CLASS_SAFE} = {args.safe_color}"
          + (f"  |  legend labels: \"{args.toxic_label}\" / \"{args.safe_label}\""
             if (args.toxic_label, args.safe_label) != (CLASS_TOXIC, CLASS_SAFE) else ""))

    report_endpoint(tidy, args.value)

    # Trial as the unit of replication: wells -> per-trial mean -> mean ACROSS trials.
    # Its own y range, because the error term is a different quantity from the other four.
    unit = build_means_trial_unit(tidy, args.value, args.error)
    n_u = sorted(int(x) for x in unit.query("sample_type == 'construct'")['n'].unique())
    print(f"trial-unit figure: n = {n_u} TRIALS per mean, error = {args.error} ACROSS "
          f"trials (1 d.f. at n=2; on this plate family both trials are COLONIES in one "
          f"run, so this is colony-to-colony, NOT run-to-run)")

    # One y range across all four files so they can be read against each other. The
    # per-trial frame drives it: n=2 means give wider error bars than the pooled n=4.
    ew = (pooled["time_h"].max() - pooled["time_h"].min()) * 0.012  # error-bar cap width
    lo = float(min(pooled["ymin"].min(), per_trial["ymin"].min()))
    hi = float(max(pooled["ymax"].max(), per_trial["ymax"].max()))
    pad = 0.04 * (hi - lo)
    ylim = (lo - pad, hi + pad)
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    u_pad = 0.04 * (unit["ymax"].max() - unit["ymin"].min())
    ylim_u = (float(unit["ymin"].min() - u_pad), float(unit["ymax"].max() + u_pad))

    figs = {
        "trialunit_classgrid": (
            panel(unit, args, ew, ylim_u, ylab, both_conditions=True, by_trial=False,
                  by_class=True),
            f"{args.stem}_trialunit_{args.error}_classgrid_errorbar",
            args.width_class, args.grid_aspect),
        # Same trial-unit frame, both predicted groups in one panel per arm. Reads as
        # "do the two groups separate", where the classgrid reads as "what does each
        # group do"; the classgrid cannot answer the first because the groups never
        # share a panel.
        "trialunit_both": (
            panel(unit, args, ew, ylim_u, ylab, both_conditions=True, by_trial=False,
                  by_class=False),
            f"{args.stem}_trialunit_{args.error}_both_errorbar",
            args.width_class, args.aspect),
        "single": (panel(pooled, args, ew, ylim, ylab, both_conditions=False,
                         by_trial=False),
                   f"{args.stem}_class_errorbar",
                   args.single_width_class, args.single_aspect),
        "both": (panel(pooled, args, ew, ylim, ylab, both_conditions=True,
                       by_trial=False),
                 f"{args.stem}_class_both_errorbar",
                 args.width_class, args.aspect),
        "bytrial": (panel(per_trial, args, ew, ylim, ylab, both_conditions=False,
                          by_trial=True),
                    f"{args.stem}_bytrial_errorbar",
                    args.width_class, args.aspect),
        "bytrial_both": (panel(per_trial, args, ew, ylim, ylab, both_conditions=True,
                               by_trial=True),
                         f"{args.stem}_bytrial_both_errorbar",
                         args.width_class, args.grid_aspect),
    }

    args.outdir.mkdir(parents=True, exist_ok=True)
    for key, (p, stem, wc, asp) in figs.items():
        if args.only and key not in args.only:
            continue
        if args.panel_spacing is not None:
            p = p + p9.theme(panel_spacing_x=args.panel_spacing)
        w, h = save_plotnine(p, args.outdir / stem, width_class=wc, aspect=asp)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
