#!/usr/bin/env python3
"""
Combined-trial growth figures: the same four plots as plot_monoculture_growth.py, but
averaging all 6 replicates (3 per trial x 2 trials) instead of 3 from a single trial.

Reads monoculture_od_combined_tidy.csv from combine_trials.py.

What changes versus the single-trial script:
  * every mean pools 6 wells across both trials, so SD/SEM now include between-trial
    variance as well as within-trial variance. Error bars are legitimately wider; that is
    reproducibility being measured, not noise being added.
  * T08A0122 and T04A0949 rest on 3 replicates (trial 2 only) because their trial-1 wells
    held the wrong samples. They are plotted alongside everything else, and the reduced n
    is reported on stdout at every run. Nothing on the figure marks them.
  * no trial-offset correction is applied: means are the raw pooled values.

Plotting machinery (panels, palette, control layers, ratio + error propagation, paper
theme) is imported from plot_monoculture_growth rather than copied, so the single-trial
and combined figures cannot drift apart. Only the input table and the reporting differ.

Writes four figures, same layout as the single-trial script:
  <stem>.png            uninduced | induced, continuous NGS log2FC colourbar
  <stem>_toxicity.png   induced only, binary NGS toxicity call
  <stem>_ratio.png      induced/uninduced OD ratio, error propagated
  <stem>_ratio_gfpnorm...   the same ratio divided by the GFP ratio at each timepoint

Usage:
    python plot_monoculture_combined.py
    python plot_monoculture_combined.py --error sem --logy
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                   # .../ToxicityFilter_mfix
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import plotnine as p9  # noqa: E402

import plot_monoculture_growth as G  # noqa: E402
from figures.plotnine_style import save_plotnine  # noqa: E402
from figures.figure_style import FS  # noqa: E402

DEFAULT_TIDY = HERE / "monoculture_od_combined_tidy.csv"

# Stops for the diverging figure, evenly spaced so the middle one lands on the ramp
# midpoint, which two_slope_rescaler pins to --diverging-center (default 0 = no change in
# abundance; -1 would put it on the DESeq2 toxicity threshold instead).
# All three come from the repo colors.py: TOXIC (red) -> NONTOXIC (grey) ->
# NATURAL (teal), so depleted and enriched read as opposite hues rather than two greys.
# The midpoint is NONTOXIC "#ADADADAB" with its alpha byte stripped -- an 8-digit RGBA
# stop would make alpha interpolate along the ramp (1.00 -> 0.67 -> 1.00), varying line
# opacity with log2FC for no reason. #ADADAD is that colour opaque; #C8C8C8 would instead
# be its apparent shade once composited over a white panel.
DIVERGING_STOPS = ("#FC434F", "#ADADAD", "#349470")


def build_ratio_bytrial(tidy: pd.DataFrame, error: str, min_od: float) -> pd.DataFrame:
    """Induced/uninduced ratio computed WITHIN each trial, then combined across trials.

    Why this exists instead of calling G.build_ratio on the pooled table:

    G.build_ratio pools all 6 wells first, then divides. Its propagation assumes the
    induced and uninduced means are independent, which held on one plate. Across trials
    it is false in the worst possible way -- both arms of a given trial share that
    trial's inoculum density, so the offset is COMMON MODE. It cancels exactly inside a
    per-trial ratio, but pooling first turns it into two large, supposedly independent
    dispersions that get added in quadrature.

    Measured on this data: T02A0195 at t=0.25 h came out as 0.950 +/- 0.657 (error bar
    spanning 0.29 to 1.61) when the two trials' own ratios were 0.9542 and 0.9384 -- an
    error bar ~40x the real between-trial spread. 38 of 745 plotted points exceeded
    ratio_err 0.2 and 12 of those crossed the 1.0 reference line, which reads as
    "induction may be free" for constructs that are in fact confidently below 1.

    This version instead:
      1. computes m_i, m_u and their dispersions per (construct, trial, timepoint),
      2. forms R_t = m_i,t / m_u,t per trial with the same absolute-form propagation,
      3. reports mean_t(R_t), with dispersion combining the within-trial measurement
         term and the between-trial reproducibility term:
             sigma = sqrt( mean_t(sigma_t^2) + var_t(R_t) )
         For a construct present in only one trial the between term is undefined and
         drops to 0 -- so its bar carries within-trial noise ONLY and is not comparable
         to the others. That asymmetry is reported by report_depth().
    """
    d = tidy[tidy["sample_type"] != "blank"]
    g = (
        d.groupby(["construct_id", "sample_type", "treatment", "trial", "time_h"],
                  observed=True)
        .agg(m=("OD600_corr", "mean"), sd=("OD600_corr", "std"), n=("OD600_corr", "size"),
             NGS_lfc=("NGS_lfc", "first"), NGS_padj=("NGS_padj", "first"),
             NGS_toxic_label=("NGS_toxic_label", "first"))
        .reset_index()
    )
    g["e"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])

    ind = g[g["treatment"] == "M2"].rename(columns={"m": "m_i", "e": "e_i"})
    unind = g[g["treatment"] == "M1"][["construct_id", "trial", "time_h", "m", "e"]].rename(
        columns={"m": "m_u", "e": "e_u"})
    pt = ind.merge(unind, on=["construct_id", "trial", "time_h"], how="inner")

    n_before = len(pt)
    pt = pt[pt["m_u"] >= min_od].copy()
    if n_before - len(pt):
        print(f"  ratio: dropped {n_before - len(pt)} of {n_before} per-trial points with "
              f"uninduced OD_corr < {min_od}")

    # per-trial ratio; the trial's inoculum offset cancels here, before any pooling
    pt["R"] = pt["m_i"] / pt["m_u"]
    pt["Rvar"] = ((pt["e_i"] / pt["m_u"]) ** 2
                  + (pt["m_i"] * pt["e_u"] / pt["m_u"] ** 2) ** 2)

    agg = (pt.groupby(["construct_id", "sample_type", "time_h"], observed=True)
           .agg(ratio=("R", "mean"), within_var=("Rvar", "mean"),
                between_var=("R", lambda s: s.var(ddof=1) if len(s) > 1 else 0.0),
                n_trials=("R", "size"), NGS_lfc=("NGS_lfc", "first"),
                NGS_padj=("NGS_padj", "first"),
                NGS_toxic_label=("NGS_toxic_label", "first"))
           .reset_index())
    agg["ratio_err"] = np.sqrt(agg["within_var"] + agg["between_var"])
    agg["ymin"] = agg["ratio"] - agg["ratio_err"]
    agg["ymax"] = agg["ratio"] + agg["ratio_err"]
    agg["display"] = np.where(agg["sample_type"] == "GFP", "GFP", agg["construct_id"])
    agg["panel"] = "Induced / Uninduced"

    # GFP normalisation, same two-level treatment
    gfp = agg.loc[agg["sample_type"] == "GFP",
                  ["time_h", "ratio", "ratio_err"]].rename(
        columns={"ratio": "ratio_g", "ratio_err": "err_g"})
    if gfp.empty:
        sys.exit("no GFP control -- cannot build the GFP-normalised ratio")
    agg = agg.merge(gfp, on="time_h", how="left")
    agg["ratio_norm"] = agg["ratio"] / agg["ratio_g"]
    agg["norm_err"] = np.sqrt((agg["ratio_err"] / agg["ratio_g"]) ** 2
                              + (agg["ratio"] * agg["err_g"] / agg["ratio_g"] ** 2) ** 2)
    agg["nymin"] = agg["ratio_norm"] - agg["norm_err"]
    agg["nymax"] = agg["ratio_norm"] + agg["norm_err"]
    return agg


def panel_induced_slide(g: pd.DataFrame, args, ylim, ylab) -> p9.ggplot:
    """Induced arm only, single panel, no facet strip, enlarged text -- for slides.

    Deliberately OUTSIDE the manuscript typography convention: --slide-scale multiplies
    every text element past the 6-12 pt band the manuscript figures keep to. main()
    therefore suppresses the FIG_AUDIT sidecar for this one file (see there), so the
    slide variants are not mistaken for convention-compliant panels.
    (The automated --strict gate that used to enforce this was retired 2026-08-04;
    the suppression is kept because the intent still holds.)
    Do not use this variant for the paper; use <stem>.png.
    """
    constructs, controls = G.split_series(g)
    induced = G.CONDITION_LABEL["M2"]
    con = constructs[constructs["condition"] == induced]
    ctl = controls[controls["condition"] == induced]
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012

    p = p9.ggplot()
    p = G.add_uncertainty(p, con, args, ew, map_to="NGS_lfc", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color="NGS_lfc", group="construct_id"),
        size=args.line_size,
    )
    p = G.add_controls(p, ctl, args, ew, legend=True)
    lfc_lim = (float(np.nanmin(con["NGS_lfc"])), float(np.nanmax(con["NGS_lfc"])))
    for scale in G.color_scales(args, lfc_lim, want_fill=getattr(args, "band", False)):
        p += scale

    s = args.slide_scale
    p += p9.coord_cartesian(ylim=ylim)
    p += p9.labs(x="Time (h)", y=ylab)          # no facet -> no panel strip at all
    p += p9.theme_bw() + p9.theme(
        text=p9.element_text(family="DejaVu Sans", size=FS["tick"] * s),
        axis_title=p9.element_text(size=FS["axis"] * s),
        axis_text=p9.element_text(size=FS["tick"] * s),
        legend_title=p9.element_text(size=FS["legend"] * s),
        legend_text=p9.element_text(size=FS["legend"] * s),
        panel_grid_minor=p9.element_blank(),
        legend_key=p9.element_blank(),
        legend_box_spacing=0.012,
        # black axis box at --slide-border-size pt. theme_bw's default renders at
        # ~0.96 pt (8 px at 600 dpi) in #333333, so the 1.0 default here is that same
        # weight but in true black rather than dark grey.
        panel_border=p9.element_rect(color="black", fill="none",
                                     size=args.slide_border_size),
        # Ticks inside the panel, matched to the box so they do not read as a different
        # element. Direction comes from the SIGN of axis_ticks_length (negative = inward);
        # the older axis_ticks_direction themeable is deprecated in plotnine 0.15 and,
        # worse, only ever reached MAJOR ticks -- minor ticks kept matplotlib's outward
        # default and still rendered even though panel_grid_minor is blank, which blanks
        # only the minor GRIDLINES. That produced a frame with ticks pointing both ways.
        # Signed length fixes the direction; the minor ticks are blanked outright.
        axis_ticks_major=p9.element_line(color="black", size=args.slide_border_size),
        axis_ticks_minor=p9.element_blank(),
        axis_ticks_length_major=-abs(args.slide_tick_length),
        axis_ticks_length_minor=0,
    )
    if args.slide_square:
        # square PANEL, not square figure: aspect_ratio is panel height/width. coord_fixed
        # would instead fix the data-unit ratio, which is meaningless here because x is
        # hours and y is OD -- it would just make the box some arbitrary shape.
        # The panel is fitted inside the canvas, so the canvas has to be tall enough or
        # the square shrinks; --slide-aspect sizes the canvas to suit.
        p += p9.theme(aspect_ratio=1)
    return p


def report_depth(tidy: pd.DataFrame) -> None:
    """Print replicate depth per construct so reduced-n series are never implicit."""
    key = "well_uid" if "well_uid" in tidy.columns else "well"
    if key == "well":
        print("  NOTE: no well_uid column; well IDs repeat across trials, so replicate "
              "counts below may be understated", file=sys.stderr)

    con = tidy[tidy["sample_type"] == "construct"]
    depth = (con.groupby(["construct_id", "treatment"])[key].nunique()
             .groupby("construct_id").min())
    nmax = int(depth.max())
    low = depth[depth < nmax]

    print(f"trials pooled: {sorted(int(t) for t in tidy['trial'].unique())}  |  "
          f"{int((depth == nmax).sum())} constructs @ n={nmax}")
    for cid, n in low.items():
        trials = sorted(int(t) for t in con.loc[con["construct_id"] == cid, "trial"].unique())
        print(f"  REDUCED n: {cid} @ n={int(n)} (trial {', '.join(map(str, trials))} only)"
              f" -- plotted, but its mean rests on half the data")
    if len(low):
        print("  CAUTION: single-trial constructs carry NO between-trial variance, so their "
              "error bars are\n           systematically the TIGHTEST in the figure "
              "(~5-7x narrower here). That reads as\n           better reproducibility when "
              "it is the opposite -- they were never reproduced.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", type=Path, default=DEFAULT_TIDY)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--stem", default="monoculture_combined")
    ap.add_argument("--trials", nargs="+", type=int, default=None, metavar="N",
                    help="restrict to these trial numbers, e.g. --trials 2 for a "
                         "trial-2-only version rendered through the identical code path")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"],
                    help="OD600 keeps the Blank at its real baseline; "
                         "OD600_corr flattens it to ~0")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="ID",
                    help="construct IDs to leave out of the figures (default: none -- "
                         "the trial-1-only exclusions were already applied by "
                         "combine_trials.py)")
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw an error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--no-band", dest="band", action="store_false",
                    help="use error bars instead of the default shaded ribbons")
    ap.add_argument("--band-alpha", type=float, default=0.18,
                    help="ribbon opacity; lower it when many series overlap")
    ap.add_argument("--diverging-colors", nargs="+", default=list(DIVERGING_STOPS),
                    metavar="HEX",
                    help="hex stops for the <stem>_diverging ramp, evenly spaced, so the "
                         "middle of 3 lands on --diverging-center. Takes precedence over "
                         "--diverging-cmap. Use 6-digit hex: an 8-digit RGBA stop makes "
                         "alpha interpolate along the ramp, which varies line opacity")
    ap.add_argument("--diverging-cmap", default="icefire_r",
                    help="named colormap for <stem>_diverging, used only when "
                         "--diverging-colors is empty; seaborn palettes (icefire_r, vlag, "
                         "mako, rocket, crest, flare) work via sampling to hex")
    ap.add_argument("--diverging-deadzone", type=float, default=1.0, metavar="N",
                    help="half-width of a flat neutral band around --diverging-center "
                         "for the <stem>_diverging_deadzone figures; |log2FC| < N is "
                         "uniformly grey and the red/green gradients start at +/-N")
    ap.add_argument("--diverging-center", type=float, default=0.0,
                    help="log2FC pinned to the neutral midpoint of the diverging ramp. "
                         "0 = no change in abundance; -1 would instead put the neutral "
                         "colour on the DESeq2 toxicity threshold (padj<0.05 & lfc<-1)")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--single-width-class", default="intermediate",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--ratio-min-od", type=float, default=0.05,
                    help="hide ratio points whose uninduced blank-corrected OD is below "
                         "this, where dividing by near-background is meaningless")
    ap.add_argument("--aspect", type=float, default=0.45)
    ap.add_argument("--single-aspect", type=float, default=0.70)
    ap.add_argument("--single-base-size", type=float, default=G.VOLCANO_BASE_SIZE,
                    help="Font size for the toxicity panels, matched to the Fig 1b "
                         "volcano's theme_minimal(base_size=18).")
    ap.add_argument("--no-match-volcano", dest="match_volcano", action="store_false",
                    help="Render the toxicity panels at the shared width class and FS "
                         "fonts instead of matching the volcano's height and font.")
    ap.add_argument("--slide-scale", type=float, default=1.75,
                    help="text size multiplier for the induced-only slide figures; "
                         "these deliberately exceed the manuscript 6-12 pt band and are "
                         "therefore not audit-gated")
    ap.add_argument("--slide-width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--slide-aspect", type=float, default=0.80,
                    help="canvas height/width for the slide figures; with --slide-square "
                         "this must leave room for a square panel plus the legend and "
                         "axis labels, or the panel shrinks to fit")
    ap.add_argument("--slide-border-size", type=float, default=1.0,
                    help="axis-box and tick line width in pt for the slide figures; "
                         "theme_bw's default renders at ~0.96 pt, so 1.0 matches it")
    ap.add_argument("--panel-errorbar-frac", type=float, default=0.45,
                    help="error-bar stroke width as a fraction of --line-size on the "
                         "manuscript-size <stem>_errorbar figures; 0.45 is the value "
                         "tuned for 8 pt figures, 1.0 matches the line exactly")
    ap.add_argument("--panel-errorbar-alpha", type=float, default=0.75,
                    help="error-bar opacity on the manuscript-size _errorbar figures")
    ap.add_argument("--slide-errorbar-alpha", type=float, default=1.0,
                    help="error-bar opacity on the slide error-bar figures; 1.0 makes "
                         "them as solid as their lines (0.75 elsewhere)")
    ap.add_argument("--slide-errorbar-frac", type=float, default=1.0,
                    help="error-bar stroke width as a fraction of --line-size on the "
                         "slide error-bar figures; 1.0 matches the line exactly")
    ap.add_argument("--slide-tick-length", type=float, default=5.0,
                    help="tick length in pt for the slide figures; independent of "
                         "--slide-border-size so thickness and length can be set apart")
    ap.add_argument("--no-slide-square", dest="slide_square", action="store_false",
                    help="let the slide panel fill the canvas instead of forcing a "
                         "square plotting box")
    args = ap.parse_args()

    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run combine_trials.py first")

    tidy = pd.read_csv(args.tidy)

    # A raw per-trial tidy table (straight from tidy_monoculture_od.py) has no `trial`
    # column. Synthesise one so the same code path works: build_ratio_bytrial then sees a
    # single trial, its between-trial variance term is undefined and drops to 0, and the
    # result reduces exactly to the ordinary single-trial propagation.
    if "trial" not in tidy.columns:
        tidy["trial"] = 1
        print(f"note: {args.tidy.name} has no `trial` column -- treating it as a single "
              f"trial. Error bars carry within-trial variance only.")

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

    # build_means / build_ratio group by construct x condition x time only, so every well
    # in the frame is pooled regardless of which trial it came from -- which is exactly
    # the 6-replicate average wanted here.
    g = G.build_means(tidy, args.value, args.error)
    n_con = g.query("sample_type == 'construct'")["construct_id"].nunique()
    n_ctl = g.query("sample_type != 'construct'")["construct_id"].nunique()
    obs = sorted(g.query("sample_type == 'construct'")["n"].unique())
    print(f"{n_con} constructs + {n_ctl} controls, {g['time_h'].nunique()} timepoints, "
          f"error = {args.error}, replicates per mean = {[int(x) for x in obs]}")

    p_lfc, p_tox, p_tox3 = G.make_plots(g, args)

    # second copy of the 2-panel figure on a diverging ramp pinned to --cmap-center.
    # Centring on -1 makes the neutral colour fall exactly on the DESeq2 toxicity
    # threshold (padj < 0.05 & log2FC < -1), so warm/cool reads directly as
    # called-toxic / not-called-toxic rather than as an arbitrary midpoint.
    args_div = copy.copy(args)
    args_div.cmap = args.diverging_cmap
    args_div.cmap_colors = args.diverging_colors
    args_div.cmap_center = args.diverging_center
    args_div.cmap_label = "NGS log$_2$FC"
    p_div, _, _ = G.make_plots(g, args_div)

    # error-bar counterparts of the two 2-panel figures. Same data and scales; only the
    # uncertainty geom differs, so <stem>.png and <stem>_errorbar.png are directly
    # comparable. Bars inherit each series' colour from the same ramp as its line.
    args_2eb = copy.copy(args)
    args_2eb.band = False
    args_2eb.errorbar_width_frac = args.panel_errorbar_frac
    args_2eb.errorbar_alpha = args.panel_errorbar_alpha
    args_2eb_div = copy.copy(args_div)
    args_2eb_div.band = False
    args_2eb_div.errorbar_width_frac = args.panel_errorbar_frac
    args_2eb_div.errorbar_alpha = args.panel_errorbar_alpha
    p_lfc_eb, p_tox_eb, p_tox3_eb = G.make_plots(g, args_2eb)
    p_div_eb, _, _ = G.make_plots(g, args_2eb_div)

    # toxicity colouring across BOTH arms, so the uninduced panel acts as the control:
    # a construct that already separates from GFP without induction is not showing an
    # induction-dependent burden. Emitted with ribbons and with error bars.
    constructs_all, controls_all = G.split_series(g)
    ew_all = (g["time_h"].max() - g["time_h"].min()) * 0.012
    ylab_all = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")
    pad_all = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim_all = (float(g["ymin"].min() - pad_all), float(g["ymax"].max() + pad_all))
    p_tox_both = G.panel_toxicity(constructs_all, controls_all, args, ew_all,
                                  ylim_all, ylab_all, both_conditions=True)
    p_tox_both_eb = G.panel_toxicity(constructs_all, controls_all, args_2eb, ew_all,
                                     ylim_all, ylab_all, both_conditions=True)


    # symmetric variant: limits widened to +/- the larger deviation from the centre, so a
    # given |log2FC| is the same colour intensity whether depleted or enriched.
    args_sym = copy.copy(args_div)
    args_sym.cmap_symmetric = True
    args_sym_eb = copy.copy(args_2eb_div)
    args_sym_eb.cmap_symmetric = True
    p_sym, _, _ = G.make_plots(g, args_sym)
    p_sym_eb, _, _ = G.make_plots(g, args_sym_eb)

    # dead-zone variant: symmetric limits PLUS a flat neutral band of +/-N around the
    # centre, so |log2FC| below N is uniformly grey and the two gradients are spent on
    # the values that clear it.
    args_dz = copy.copy(args_sym)
    args_dz.cmap_deadzone = args.diverging_deadzone
    args_dz_eb = copy.copy(args_sym_eb)
    args_dz_eb.cmap_deadzone = args.diverging_deadzone
    p_dz, _, _ = G.make_plots(g, args_dz)
    p_dz_eb, _, _ = G.make_plots(g, args_dz_eb)

    # slide variant: induced only, no facet strip, enlarged text. Emitted on both ramps
    # so either can be dropped into a deck without another run.
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    p_slide = panel_induced_slide(g, args, ylim, ylab)
    p_slide_div = panel_induced_slide(g, args_div, ylim, ylab)

    # error-bar variants of the same two slide figures. add_uncertainty maps geom_errorbar
    # colour to the same NGS_lfc scale the lines use, so the bars inherit each series'
    # own colour rather than a fixed grey; controls keep their fixed CTRL colour.
    # Bars are drawn every --errorbar-every timepoints, unlike ribbons which cover all.
    # errorbar_width_frac=1.0 draws the bars at exactly the line weight; the 0.45 default
    # is tuned for the small manuscript figures and looks spindly at slide scale.
    args_eb = copy.copy(args)
    args_eb.band = False
    args_eb.errorbar_width_frac = args.slide_errorbar_frac
    args_eb.errorbar_alpha = args.slide_errorbar_alpha
    args_eb_div = copy.copy(args_div)
    args_eb_div.band = False
    args_eb_div.errorbar_width_frac = args.slide_errorbar_frac
    args_eb_div.errorbar_alpha = args.slide_errorbar_alpha
    p_slide_eb = panel_induced_slide(g, args_eb, ylim, ylab)
    p_slide_eb_div = panel_induced_slide(g, args_eb_div, ylim, ylab)
    # NOT G.build_ratio: pooling before dividing turns the common-mode trial offset into
    # spurious independent noise. See build_ratio_bytrial's docstring.
    r = build_ratio_bytrial(tidy, args.error, args.ratio_min_od)
    p_ratio = G.panel_ratio(r, args)
    p_ratio_gfp = G.panel_ratio(r, args, normalized=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for p, stem, wc, asp in (
        (p_lfc, args.stem, args.width_class, args.aspect),
        (p_div, f"{args.stem}_diverging", args.width_class, args.aspect),
        (p_lfc_eb, f"{args.stem}_errorbar", args.width_class, args.aspect),
        (p_div_eb, f"{args.stem}_diverging_errorbar", args.width_class, args.aspect),
        (p_sym, f"{args.stem}_diverging_sym", args.width_class, args.aspect),
        (p_sym_eb, f"{args.stem}_diverging_sym_errorbar", args.width_class, args.aspect),
        (p_dz, f"{args.stem}_diverging_deadzone", args.width_class, args.aspect),
        (p_dz_eb, f"{args.stem}_diverging_deadzone_errorbar",
         args.width_class, args.aspect),
        (p_tox_eb, f"{args.stem}_toxicity_errorbar", None,
         args.single_aspect),
        # two panels -> full width, matching the other 2-panel figures
        (p_tox_both, f"{args.stem}_toxicity_both", args.width_class, args.aspect),
        (p_tox_both_eb, f"{args.stem}_toxicity_both_errorbar",
         args.width_class, args.aspect),
        (p_tox, f"{args.stem}_toxicity", None,
         args.single_aspect),
        # 3-class variant: significantly ENRICHED constructs (padj<0.05 & log2FC>+1)
        # coloured separately instead of folded into the grey Nontoxic class.
        (p_tox3, f"{args.stem}_toxicity3", None,
         args.single_aspect),
        (p_tox3_eb, f"{args.stem}_toxicity3_errorbar", None,
         args.single_aspect),
        (p_ratio, f"{args.stem}_ratio", args.single_width_class, args.single_aspect),
        (p_ratio_gfp, f"{args.stem}_ratio_gfpnorm",
         args.single_width_class, args.single_aspect),
    ):
        # wc is None for the toxicity panels: they are sized to the Fig 1b volcano's
        # height rather than to a shared width class (see VOLCANO_HEIGHT_IN). --no-match-
        # volcano puts them back on the single-panel width class.
        if wc is None and getattr(args, "match_volcano", True):
            kw = G.volcano_matched_size(asp)
        else:
            kw = {"width_class": wc or args.single_width_class, "aspect": asp}
        w, h = save_plotnine(p, args.outdir / stem, **kw)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")

    # The slide variants intentionally break the 6-12 pt manuscript band, so they must not
    # emit an audit sidecar claiming otherwise. Suppress FIG_AUDIT for these two saves only
    # -- an explicit, commented exemption rather than a silently non-compliant figure.
    audit = os.environ.pop("FIG_AUDIT", None)
    try:
        for p, stem in ((p_slide, f"{args.stem}_induced_slide"),
                        (p_slide_div, f"{args.stem}_induced_slide_diverging"),
                        (p_slide_eb, f"{args.stem}_induced_slide_errorbar"),
                        (p_slide_eb_div, f"{args.stem}_induced_slide_diverging_errorbar")):
            w, h = save_plotnine(p, args.outdir / stem,
                                 width_class=args.slide_width_class,
                                 aspect=args.slide_aspect)
            print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)  "
                  f"[slide: text x{args.slide_scale:g}, not audit-gated]")
    finally:
        if audit is not None:
            os.environ["FIG_AUDIT"] = audit


if __name__ == "__main__":
    main()
