#!/usr/bin/env python3
"""
Monoculture growth curves (plotnine): replicate-averaged OD600 vs time,
coloured by NGS DESeq2 log2FoldChange, faceted uninduced | induced.

Reads the tidy table from tidy_monoculture_od.py.

Design choices baked in:
  * replicates (n=3) averaged per construct x condition x timepoint; error bars = SD
    (or SEM via --error sem), drawn every --errorbar-every timepoints to stay readable
  * lines only -- no point markers
  * colour = continuous NGS_lfc on REVERSED viridis, so high luminosity (yellow)
    = most negative log2FC = most depleted / most toxic
  * NO per-construct legend. Legend is the colourbar plus two control keys.
  * GFP and the media Blank are drawn in their own non-viridis colours and are the
    only discrete legend entries.

Writes four figures:
  <stem>.png           uninduced | induced, continuous NGS log2FC colourbar
  <stem>_toxicity.png  induced only, coloured by the binary NGS toxicity call
                           (TOXIC / NONTOXIC from the repo colors.py)
  <stem>_ratio.png     induced/uninduced OD ratio per timepoint, error propagated;
                           1.0 = induction is free, below 1 = induction-dependent defect
  <stem>_ratio_gfpnorm...  the same ratio divided by the GFP ratio at each timepoint, so
                           the generic cost of induction is removed and 1.0 means
                           "no worse than expressing GFP"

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

# Control colours, deliberately outside the viridis ramp (purple->blue->green->yellow)
CTRL = {
    "GFP":           {"color": "#000000", "linetype": "dashed",  "label": "Positive control"},
    "Blank (media)": {"color": "#7F7F7F", "linetype": "dashed", "label": "Blank (media)"},
}
CTRL_ORDER = ["GFP", "Blank (media)"]

# Binary NGS toxicity call (padj < 0.05 & log2FC < -1), palette from the repo colors.py
TOX_ORDER = ["Toxic", "Nontoxic"]

# Three-class variant. Same depletion rule, plus its mirror on the enrichment side:
#   Toxic     padj < 0.05 AND log2FC < -1     (depleted after induction)
#   Enriched  padj < 0.05 AND log2FC > +1     (enriched after induction)
#   Nontoxic  everything else -- NOT evidence of good behaviour, just no detected
#             induction-dependent change (see the assay note in CLAUDE.md)
# The 2-class panel folds Enriched into Nontoxic; on the trial-2 set that hides 3 of
# 15 constructs inside the grey.
# Ordered negative -> neutral -> positive so the legend reads in the direction of the
# effect. Named after what the NGS assay actually measures (read-count change after
# induction), not after an interpretation: "Depleted" is the observation, "toxic" is the
# inference drawn from it.
TOX3_ORDER = ["Depleted", "Not significant", "Enriched"]
TOX3_COLORS = {"Depleted": TOXIC, "Not significant": NONTOXIC, "Enriched": ENRICHED}
TOX3_LEGEND_TITLE = "NGS read change"
ENRICH_LFC_THRESHOLD = 1.0
PADJ_THRESHOLD = 0.05


def build_means(tidy: pd.DataFrame, value: str, error: str) -> pd.DataFrame:
    """Average replicates per construct x condition x timepoint."""
    g = (
        tidy.groupby(["condition", "construct_id", "sample_type", "time_h"], observed=True)
        .agg(od=(value, "mean"), sd=(value, "std"), n=(value, "size"),
             NGS_lfc=("NGS_lfc", "first"), NGS_padj=("NGS_padj", "first"),
             NGS_toxic_label=("NGS_toxic_label", "first"))
        .reset_index()
    )
    g["err"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])
    g["ymin"] = g["od"] - g["err"]
    g["ymax"] = g["od"] + g["err"]
    return g


def build_ratio(tidy: pd.DataFrame, error: str, min_od: float) -> pd.DataFrame:
    """Induced / uninduced OD ratio per construct per timepoint, with propagated error.

    Always uses OD600_corr, never raw OD600: the raw signal carries the same media
    background in numerator and denominator, which drags the ratio toward 1 whenever the
    culture is near blank (i.e. every early timepoint).

    Induced and uninduced are different wells (columns 1-3 vs 4-6), so the two means are
    independent and the standard first-order propagation applies. Written in the absolute
    form
        sigma_R = sqrt( (e_i / m_u)^2 + (m_i * e_u / m_u^2)^2 )
    rather than the relative form R*sqrt((e_i/m_i)^2 + (e_u/m_u)^2), because the latter is
    0 * inf = NaN when the induced mean collapses to zero -- exactly the toxic constructs
    this figure exists to show.
    """
    d = tidy[tidy["sample_type"] != "blank"]
    g = (
        d.groupby(["construct_id", "sample_type", "treatment", "time_h"], observed=True)
        .agg(m=("OD600_corr", "mean"), sd=("OD600_corr", "std"), n=("OD600_corr", "size"),
             NGS_lfc=("NGS_lfc", "first"), NGS_padj=("NGS_padj", "first"),
             NGS_toxic_label=("NGS_toxic_label", "first"))
        .reset_index()
    )
    g["e"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])

    ind = g[g["treatment"] == "M2"].rename(columns={"m": "m_i", "e": "e_i"})
    unind = g[g["treatment"] == "M1"][["construct_id", "time_h", "m", "e"]].rename(
        columns={"m": "m_u", "e": "e_u"})
    r = ind.merge(unind, on=["construct_id", "time_h"], how="inner")

    # the ratio is meaningless while the uninduced culture is still at background
    n_before = len(r)
    r = r[r["m_u"] >= min_od].copy()
    if n_before - len(r):
        # each construct enters as soon as its own uninduced well clears the floor,
        # so the curves start ragged; report the last one in
        t_last = r.groupby("construct_id")["time_h"].min().max() if len(r) else float("nan")
        print(f"  ratio: dropped {n_before - len(r)} of {n_before} points with uninduced "
              f"OD_corr < {min_od}; last construct enters at t = {t_last:.2f} h")

    r["ratio"] = r["m_i"] / r["m_u"]
    r["ratio_err"] = np.sqrt((r["e_i"] / r["m_u"]) ** 2
                             + (r["m_i"] * r["e_u"] / r["m_u"] ** 2) ** 2)
    r["ymin"] = r["ratio"] - r["ratio_err"]
    r["ymax"] = r["ratio"] + r["ratio_err"]
    r["display"] = np.where(r["sample_type"] == "GFP", "GFP", r["construct_id"])
    r["panel"] = "Induced / Uninduced"

    # --- divide out the GFP ratio at the same timepoint ----------------------
    # GFP itself drops to ~0.44 early, so a large part of the raw ratio is the generic
    # cost of induction + expressing anything, not construct-specific burden. Dividing
    # by GFP removes that shared term; 1.0 then means "no worse than expressing GFP".
    # Construct and GFP sit in different wells, so the two ratios are independent and
    # the same absolute-form propagation applies.
    gfp = r.loc[r["sample_type"] == "GFP", ["time_h", "ratio", "ratio_err"]].rename(
        columns={"ratio": "ratio_g", "ratio_err": "err_g"})
    if gfp.empty:
        sys.exit("no GFP control in the data -- cannot build the GFP-normalised ratio")
    r = r.merge(gfp, on="time_h", how="left")
    r["ratio_norm"] = r["ratio"] / r["ratio_g"]
    r["norm_err"] = np.sqrt((r["ratio_err"] / r["ratio_g"]) ** 2
                            + (r["ratio"] * r["err_g"] / r["ratio_g"] ** 2) ** 2)
    r["nymin"] = r["ratio_norm"] - r["norm_err"]
    r["nymax"] = r["ratio_norm"] + r["norm_err"]
    return r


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
    """Toxic / Enriched / Nontoxic from the DESeq2 columns.

    Toxic reuses NGS_toxic_label so the two panels can never disagree about which
    constructs are depleted. Enriched is computed here as the mirror rule; it needs
    NGS_padj, which is why both aggregations above carry it through.
    """
    if "NGS_padj" not in df.columns:
        raise KeyError(
            "classify_three needs NGS_padj; the groupby that built this frame dropped it")
    enriched = ((df["NGS_padj"] < PADJ_THRESHOLD)
                & (df["NGS_lfc"] > ENRICH_LFC_THRESHOLD))
    return np.where(df["NGS_toxic_label"] == 1.0, "Depleted",
                    np.where(enriched, "Enriched", "Not significant"))


def add_controls(p, controls, args, ew, legend: bool, yvar="od"):
    """GFP + Blank layers. `legend` controls which panel carries the Control key.

    Only controls actually present in `controls` get a legend key -- the ratio figure
    drops the Blank (blank/blank is definitionally 1 and carries no information).
    """
    present = [k for k in CTRL_ORDER if not controls[controls["display"] == k].empty]
    for name in present:
        d = controls[controls["display"] == name]
        spec = CTRL[name]
        p = add_uncertainty(p, d, args, ew, fixed=spec["color"], group="display")
        p += p9.geom_line(
            d, p9.aes("time_h", yvar, linetype="display", group="display"),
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


def two_slope_rescaler(center: float):
    """mizani-compatible rescaler that pins `center` to the middle of the colour ramp.

    A diverging colormap is only meaningful if its neutral midpoint sits on a meaningful
    value. plotnine's default rescaler is linear, so the midpoint lands at the middle of
    the data range (here (-10.08 + 6.05)/2 = -2.0), which means nothing. This maps
    [lo, center] -> [0, 0.5] and [center, hi] -> [0.5, 1] with different slopes on each
    side, i.e. matplotlib's TwoSlopeNorm, so the neutral colour lands exactly on `center`.
    """
    def _rescale(x, to=(0, 1), _from=None):
        x = np.asarray(x, dtype=float)
        lo, hi = _from
        below = 0.5 * (x - lo) / (center - lo) if center > lo else np.zeros_like(x)
        above = 0.5 + 0.5 * (x - center) / (hi - center) if hi > center else np.ones_like(x)
        out = np.where(x <= center, below, above)
        return to[0] + np.clip(out, 0, 1) * (to[1] - to[0])
    return _rescale


def sample_cmap(name: str, n: int = 256) -> list[str]:
    """Matplotlib/seaborn colormap -> list of hex stops.

    plotnine resolves cmap_name through MIZANI's registry, not matplotlib's, so seaborn
    palettes (icefire, vlag, mako, rocket, crest, flare) are invisible to
    scale_*_cmap even after `import seaborn` -- it raises "Unknown colormap: icefire".
    Sampling to explicit hex stops and using scale_*_gradientn sidesteps the registry
    entirely and works for any matplotlib-resolvable name.
    """
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    if name.removesuffix("_r") in ("icefire", "vlag", "mako", "rocket", "crest", "flare"):
        try:
            import seaborn  # noqa: F401  (registers these with matplotlib on import)
        except ImportError:
            sys.exit(f"'{name}' is a seaborn colormap but seaborn is not installed")
    try:
        cm = mpl.colormaps[name]
    except KeyError:
        sys.exit(f"unknown colormap '{name}'. Note seaborn's reversed palettes are named "
                 f"e.g. 'icefire_r', not 'icefire_reverse'.")
    return [to_hex(cm(i / (n - 1))) for i in range(n)]


def color_scales(args, lfc_lim, want_fill: bool):
    """Colour (and matching fill) scales for the log2FC ramp.

    Returns plotnine scale objects rather than kwargs so the two code paths -- plain
    cmap_name vs sampled gradient with a recentred rescaler -- stay in one place and the
    line and its ribbon cannot end up on different ramps.
    """
    cmap = getattr(args, "cmap", "viridis_r")
    center = getattr(args, "cmap_center", None)
    label = getattr(args, "cmap_label", "NGS log$_2$FC")
    # explicit hex stops win over a named colormap; evenly spaced over the ramp, so with
    # 3 stops the middle one lands on 0.5 -- which the rescaler pins to `center`.
    stops = getattr(args, "cmap_colors", None)
    out = []

    if center is None:
        kw = {"cmap_name": cmap, "limits": lfc_lim}
        out.append(p9.scale_color_cmap(name=label, **kw))
        if want_fill:
            out.append(p9.scale_fill_cmap(guide=None, **kw))
        return out

    if getattr(args, "cmap_symmetric", False):
        # Equal log2FC magnitudes get equal colour intensity on both sides: widen the
        # limits to +/- the larger deviation from `center`. Without this the ramp still
        # centres correctly but the two halves cover different spans (here -10.08 vs
        # +6.05 about 0), so a +6 enrichment is drawn at full saturation while a -6
        # depletion is only partway down the red side. Widening rather than clipping
        # keeps every construct on scale.
        half = max(abs(lfc_lim[0] - center), abs(lfc_lim[1] - center))
        lfc_lim = (center - half, center + half)

    if not lfc_lim[0] < center < lfc_lim[1]:
        sys.exit(f"colour centre {center} is outside the data range {lfc_lim}")
    kw = {
        "colors": list(stops) if stops else sample_cmap(cmap),
        "limits": lfc_lim,
        "rescaler": two_slope_rescaler(center),
        "breaks": sorted({round(lfc_lim[0], 1), round((lfc_lim[0] + center) / 2),
                          center, round((center + lfc_lim[1]) / 2),
                          round(lfc_lim[1], 1)}),
    }
    dead = getattr(args, "cmap_deadzone", None)
    if dead:
        # Flatten a band of +/-`dead` around the centre to the neutral colour, so
        # everything inside it reads as "no meaningful change" and the red/green
        # gradients are spent entirely on values outside it. Implemented with `values`,
        # which places each stop at an explicit ramp position instead of spacing them
        # evenly: the middle stop is duplicated at the two positions corresponding to
        # center-dead and center+dead, giving a flat grey plateau between them.
        stops3 = kw["colors"]
        if len(stops3) != 3:
            sys.exit("--diverging-deadzone needs exactly 3 --diverging-colors "
                     f"(low, neutral, high); got {len(stops3)}")
        lo, hi = kw["limits"]
        pos = lambda v: (v - lo) / (hi - lo)          # noqa: E731
        p_lo, p_hi = pos(center - dead), pos(center + dead)
        if not 0 < p_lo < p_hi < 1:
            sys.exit(f"deadzone +/-{dead} around {center} does not fit inside "
                     f"the data range {kw['limits']}")
        kw["colors"] = [stops3[0], stops3[1], stops3[1], stops3[2]]
        kw["values"] = [0.0, p_lo, p_hi, 1.0]
        kw.pop("rescaler")        # `values` already encodes the two-slope mapping
        kw["breaks"] = sorted({round(lo, 1), center - dead, center, center + dead,
                               round(hi, 1)})

    out.append(p9.scale_color_gradientn(name=label, **kw))
    if want_fill:
        out.append(p9.scale_fill_gradientn(guide=None, **kw))
    return out


def add_uncertainty(p, d, args, ew, ymin="ymin", ymax="ymax",
                    map_to=None, fixed=None, group=None):
    """Draw the uncertainty on a series: error bars (default) or a shaded ribbon (--band).

    Ribbons map to `fill`, error bars map to `color`. Those are separate plotnine scales,
    so a ribbon can carry the same variable as the line while its scale is suppressed with
    guide=None -- the figure keeps exactly one legend instead of gaining a duplicate.

    Ribbons are drawn at EVERY timepoint (a band is continuous by nature); error bars are
    still thinned by --errorbar-every. Call this before the matching geom_line so the line
    is drawn on top of its own band.

    Error-bar stroke width is line_size * args.errorbar_width_frac (default 0.45, tuned
    for the 8 pt manuscript figures). Set that to 1.0 to draw bars at exactly the line
    weight, which is what the enlarged slide figures use. args.errorbar_alpha (default
    0.75) controls their opacity independently -- at equal stroke width a bar at 0.75
    still reads as fainter than its own fully-opaque line, so the slide figures set 1.0.
    """
    if not args.errorbars:
        return p
    eb_size = args.line_size * getattr(args, "errorbar_width_frac", 0.45)

    aes_kw = {"x": "time_h", "ymin": ymin, "ymax": ymax}
    if group:
        aes_kw["group"] = group

    if getattr(args, "band", False):
        if map_to:
            aes_kw["fill"] = map_to
        kw = {"alpha": args.band_alpha, "show_legend": False}
        if fixed:
            kw["fill"] = fixed
        p += p9.geom_ribbon(d, p9.aes(**aes_kw), **kw)
    else:
        if map_to:
            aes_kw["color"] = map_to
        kw = {"width": ew, "size": eb_size, "show_legend": False,
              "alpha": getattr(args, "errorbar_alpha", 0.75)}
        if fixed:
            kw["color"] = fixed
        p += p9.geom_errorbar(thin(d, args), p9.aes(**aes_kw), **kw)
    return p


# ── Figure 1 panel matching ──────────────────────────────────────────────────
# Panel 1c is placed beside the 1b volcano, which R renders at 8 x 5 in with
# theme_minimal(base_size = 18). Matching the volcano's HEIGHT and font size makes
# the two panels read as one figure; the width then follows from 1c's own aspect:
#     width = VOLCANO_HEIGHT_IN / single_aspect = 5.0 / 0.70 = 7.143 in
#
# This deliberately steps outside the figures/ typography contract (FS 8/9 pt, width
# classes 3.425 / 4.488 / 7.008 in). That contract exists to keep panels consistent
# with each other -- here consistency with the R volcano IS the requirement, and R
# does not use the contract. Do not "restore" these to width_class/FS without
# looking at assembled Figure 1 first. Applies to the toxicity panels only; every
# other output in these scripts still uses the shared width classes.
VOLCANO_HEIGHT_IN = 5.0
VOLCANO_BASE_SIZE = 18


def volcano_matched_theme(base: float = VOLCANO_BASE_SIZE):
    """Re-assert every text element at the volcano's base size.

    paper_theme() sets each element explicitly from FS, so a bare theme(text=...)
    would lose to it -- each element has to be restated by name.
    """
    e = p9.element_text(size=base)
    return p9.theme(text=e, axis_title=e, axis_text=e, axis_text_x=e, axis_text_y=e,
                    legend_title=e, legend_text=e, strip_text=e, plot_title=e)


def volcano_matched_size(aspect: float, height_in: float = VOLCANO_HEIGHT_IN):
    """save_plotnine kwargs for a panel whose height must equal the volcano's."""
    return {"width_in": height_in / aspect, "aspect": aspect}


def base_theme(args, ylim, ylab):
    return [
        p9.coord_cartesian(ylim=ylim),          # shared y across composed panels
        p9.labs(x="Time (h)", y=ylab),
        p9.theme_bw(), paper_theme(),
        p9.theme(panel_grid_minor=p9.element_blank(),
                 legend_key=p9.element_blank(),
                 legend_box_spacing=0.012),
    ]


def panel_lfc(constructs, controls, args, ew, ylim, ylab) -> p9.ggplot:
    """Panels A+B: both conditions, continuous NGS log2FC colourbar."""
    p = p9.ggplot()
    p = add_uncertainty(p, constructs, args, ew,
                        map_to="NGS_lfc", group="construct_id")
    p += p9.geom_line(
        constructs, p9.aes("time_h", "od", color="NGS_lfc", group="construct_id"),
        size=args.line_size,
    )
    p = add_controls(p, controls, args, ew, legend=True)
    lfc_lim = (float(np.nanmin(constructs["NGS_lfc"])),
               float(np.nanmax(constructs["NGS_lfc"])))
    # default is reversed viridis: low (most negative log2FC) -> yellow / high luminosity.
    # a cmap_center on args swaps in a two-slope ramp pinned to that log2FC.
    # fill carries the ribbon on the same ramp, with its legend suppressed.
    for scale in color_scales(args, lfc_lim, want_fill=getattr(args, "band", False)):
        p += scale
    if args.logy:
        p += p9.scale_y_log10()
    p += p9.facet_wrap("~condition", nrow=1)
    for layer in base_theme(args, ylim, ylab):
        p += layer
    return p


def panel_toxicity(constructs, controls, args, ew, ylim, ylab,
                   both_conditions: bool = False,
                   three_class: bool = False) -> p9.ggplot:
    """Coloured by the NGS toxicity call.

    Default is the induced arm alone, since that is where the depletion phenotype shows.
    both_conditions=True keeps the uninduced arm too and lets facet_wrap lay them out
    side by side -- useful as a control panel, because a construct that already differs
    from GFP WITHOUT induction is not showing an induction-dependent burden at all.

    three_class=True splits the grey class, colouring significantly ENRICHED constructs
    (padj < 0.05 & log2FC > +1) separately instead of folding them in with everything
    that simply showed no detected change.
    """
    if both_conditions:
        con, ctl = constructs, controls
    else:
        induced = CONDITION_LABEL["M2"]
        con = constructs[constructs["condition"] == induced]
        ctl = controls[controls["condition"] == induced]

    var    = "tox3" if three_class else "tox"
    values = TOX3_COLORS if three_class else {"Toxic": TOXIC, "Nontoxic": NONTOXIC}
    limits = TOX3_ORDER if three_class else TOX_ORDER

    p = p9.ggplot()
    p = add_uncertainty(p, con, args, ew, map_to=var, group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", "od", color=var, group="construct_id"),
        size=args.line_size,
    )
    p = add_controls(p, ctl, args, ew, legend=True)
    p += p9.scale_color_manual(values=values, limits=limits,
                               name=TOX3_LEGEND_TITLE if three_class else "NGS toxicity")
    if getattr(args, "band", False):
        p += p9.scale_fill_manual(values=values, limits=limits, guide=None)
    if args.logy:
        p += p9.scale_y_log10()
    # Facet only when there are two arms to tell apart. On the single (induced) panel
    # the strip labels the one facet it contains, so it carries no information -- it
    # just puts a grey "Induced" bar across the top of the figure.
    if both_conditions:
        p += p9.facet_wrap("~condition", nrow=1)
    for layer in base_theme(args, ylim, ylab):
        p += layer
    if getattr(args, "match_volcano", True):
        p += volcano_matched_theme(getattr(args, "single_base_size", VOLCANO_BASE_SIZE))
    return p


def panel_ratio(r: pd.DataFrame, args, normalized: bool = False) -> p9.ggplot:
    """Standalone figure: induced/uninduced OD ratio vs time, propagated error bars.

    Raw (normalized=False): 1.0 = induction costs nothing; below 1 = induction-dependent
    growth defect, the monoculture analogue of pooled-NGS depletion. GFP is drawn as a
    control because it carries the generic induction cost.

    GFP-normalized (normalized=True): each ratio divided by the GFP ratio at the same
    timepoint, so 1.0 = indistinguishable from expressing GFP and the shared induction
    cost is removed. GFP is NOT drawn here -- it would be a flat line at exactly 1.0,
    which is what the dotted reference line already is.
    """
    yvar, lo, hi = (("ratio_norm", "nymin", "nymax") if normalized
                    else ("ratio", "ymin", "ymax"))
    con = r[(r["sample_type"] == "construct") & r[yvar].notna()].copy()
    con["panel"] = "GFP-normalized" if normalized else "Induced / Uninduced"
    ew = (r["time_h"].max() - r["time_h"].min()) * 0.012

    p = p9.ggplot()
    p += p9.geom_hline(yintercept=1.0, color="#999999", size=0.4, linetype="dotted")
    p = add_uncertainty(p, con, args, ew, ymin=lo, ymax=hi,
                        map_to="NGS_lfc", group="construct_id")
    p += p9.geom_line(
        con, p9.aes("time_h", yvar, color="NGS_lfc", group="construct_id"),
        size=args.line_size,
    )
    if not normalized:
        ctl = r[r["sample_type"] == "GFP"].copy()
        ctl["display"] = pd.Categorical(ctl["display"], CTRL_ORDER, ordered=True)
        p = add_controls(p, ctl, args, ew, legend=True, yvar="ratio")
    lfc_lim = (float(np.nanmin(con["NGS_lfc"])), float(np.nanmax(con["NGS_lfc"])))
    p += p9.scale_color_cmap(
        cmap_name="viridis_r", name="NGS log$_2$FC", limits=lfc_lim,
    )
    if getattr(args, "band", False):
        p += p9.scale_fill_cmap(cmap_name="viridis_r", limits=lfc_lim, guide=None)
    if args.logy:
        p += p9.scale_y_log10()
    ylab = ("(Induced / uninduced) $\\div$ GFP" if normalized
            else "OD$_{600}$ induced / uninduced")
    p += p9.facet_wrap("~panel", nrow=1)
    p += p9.labs(x="Time (h)", y=ylab)
    p += p9.theme_bw() + paper_theme() + p9.theme(
        panel_grid_minor=p9.element_blank(),
        legend_key=p9.element_blank(),
        legend_box_spacing=0.012,
    )
    return p


def make_plots(g: pd.DataFrame, args):
    """Two independent figures. They are NOT composed: plotnine's Beside forces equal
    grid cells and Compose.save() ignores width/height, so a 2-panel + 1-panel
    composition cannot be given matching panel widths or an exact physical size.
    Shared y limits keep the two files directly comparable."""
    constructs, controls = split_series(g)
    ew = (g["time_h"].max() - g["time_h"].min()) * 0.012  # error-bar cap width
    pad = 0.04 * (g["ymax"].max() - g["ymin"].min())
    ylim = (float(g["ymin"].min() - pad), float(g["ymax"].max() + pad))
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    n_tox = constructs.query("tox == 'Toxic'")["construct_id"].nunique()
    n_non = constructs.query("tox == 'Nontoxic'")["construct_id"].nunique()
    print(f"toxicity figure: {n_tox} toxic / {n_non} nontoxic (padj<0.05 & log2FC<-1)")
    n3 = {k: constructs.query("tox3 == @k")["construct_id"].nunique() for k in TOX3_ORDER}
    print(f"toxicity3 figure: {n3['Depleted']} depleted / {n3['Enriched']} enriched / "
          f"{n3['Not significant']} not significant (|log2FC|>1 & padj<0.05)")

    return (panel_lfc(constructs, controls, args, ew, ylim, ylab),
            panel_toxicity(constructs, controls, args, ew, ylim, ylab),
            panel_toxicity(constructs, controls, args, ew, ylim, ylab, three_class=True))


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
    ap.add_argument("--error", default="sd", choices=["sd", "sem"])
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw an error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--band", action="store_true",
                    help="draw uncertainty as a shaded ribbon at every timepoint instead "
                         "of error bars every --errorbar-every")
    ap.add_argument("--band-alpha", type=float, default=0.18,
                    help="ribbon opacity; lower it when many series overlap")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the 2-panel log2FC figure")
    ap.add_argument("--single-width-class", default="intermediate",
                    choices=["one_col", "intermediate", "two_col"],
                    help="width of the single-panel toxicity and ratio figures")
    ap.add_argument("--ratio-min-od", type=float, default=0.05,
                    help="hide ratio points whose uninduced blank-corrected OD is below "
                         "this, where dividing by near-background is meaningless")
    ap.add_argument("--aspect", type=float, default=0.45,
                    help="height/width of the 2-panel figure")
    ap.add_argument("--single-aspect", type=float, default=0.70,
                    help="height/width of the single-panel figures; the default makes "
                         "all three the same physical height, and is tall enough that "
                         "the colourbar plus Control legend do not overflow")
    ap.add_argument("--single-base-size", type=float, default=VOLCANO_BASE_SIZE,
                    help="Font size for the toxicity panels, matched to the Fig 1b "
                         "volcano's theme_minimal(base_size=18).")
    ap.add_argument("--no-match-volcano", dest="match_volcano", action="store_false",
                    help="Render the toxicity panels at the shared width class and FS "
                         "fonts instead of matching the volcano's height and font.")
    args = ap.parse_args()

    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run tidy_monoculture_od.py first")

    tidy = pd.read_csv(args.tidy)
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

    p_lfc, p_tox, p_tox3 = make_plots(g, args)
    r = build_ratio(tidy, args.error, args.ratio_min_od)
    p_ratio = panel_ratio(r, args)
    p_ratio_gfp = panel_ratio(r, args, normalized=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for p, stem, wc, asp in (
        (p_lfc, args.stem, args.width_class, args.aspect),
        (p_tox, f"{args.stem}_toxicity", None,
         args.single_aspect),
        (p_tox3, f"{args.stem}_toxicity3", None,
         args.single_aspect),
        (p_ratio, f"{args.stem}_ratio", args.single_width_class, args.single_aspect),
        (p_ratio_gfp, f"{args.stem}_ratio_gfpnorm",
         args.single_width_class, args.single_aspect),
    ):
        # wc is None for the toxicity panels: they are sized to the Fig 1b volcano's
        # height rather than to a shared width class (see VOLCANO_HEIGHT_IN). --no-match-
        # volcano puts them back on the single-panel width class.
        if wc is None and getattr(args, "match_volcano", True):
            kw = volcano_matched_size(asp)
        else:
            kw = {"width_class": wc or args.single_width_class, "aspect": asp}
        w, h = save_plotnine(p, args.outdir / stem, **kw)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
