#!/usr/bin/env python3
"""
Three-dataset monoculture comparison: BindCraft | RFdiffusion3 | BoltzGen, one panel each.

Writes two figures, both faceted by dataset with ONE shared legend and ONE shared axis
range, so the three design methods are read against each other rather than one at a time:

  <stem>_growth_trial1.png   OD600 vs time, TRIAL 1 only, coloured by predicted group
  <stem>_auc.png             OD600 AUC per construct, predicted-toxic vs predicted-
                             nontoxic, both trials pooled, individual points + error bars

Input: the tidy tables already written by RFD3/tidy_monoculture_od.py into BC/, RFD3/ and
BoltzGen/ (one `*_od_tidy.csv` per directory) -- NOT the raw plate exports. That matters:
the tidy step is what applies the plate map, the predicted-group labels, the per-arm blank
correction and any --drop-wells exclusion. Re-tidying from the raw CSVs here would silently
undo the BC plate's Tox_3 drop (column 3 of that plate is empty -- the construct does not
exist), so this script reads the tidy tables and refuses to guess.

Three decisions are baked in; all three are visible on the command line except the last:

  * CONDITION = induced (M2), for both figures. Induction is what reveals a fitness
    burden, so it is where the prediction is actually tested; the uninduced arm is the
    control and is flat at ~1.4 for every construct on all three plates. Showing both arms
    would need 6 panels, not the 3 asked for. `--condition uninduced` renders the control
    view instead, still as 3 panels.
  * TRIAL 1 only on the growth figure, per request. `trial` is a COLONY, not a repeated
    run (see RFD3/tidy_monoculture_od.py), so trial 1 means one colony and each curve is
    the mean of its 2 technical wells -- error bars are n=2. The AUC figure pools both
    colonies, so its per-construct values rest on n=4 wells.
  * AUC is integrated on OD600_corr (BLANK-CORRECTED), never raw OD600, and this one is
    not switchable. The media blank sits at ~0.05, so integrating raw OD adds
    ~0.05 x 12 h = 0.6 OD.h of pure media to every construct equally -- it inflates every
    value and compresses the toxic-vs-nontoxic gap this figure exists to show. The growth
    figure keeps raw OD600 (--value) because there the blank is drawn as its own curve and
    should stay at its real baseline, matching the per-plate figures.

What the groups are: the double-filter PREDICTION on each design (ToxFilter for the
toxicity axis, NatFilter for naturalness -- hence "and natural" on the safe group). Growth
is the OUTCOME being tested against it, which is why the legend is titled "Predicted
groups" and not a measured label. Per the assay note in CLAUDE.md the comparison is
asymmetric: a predicted-toxic construct that crushes growth after induction confirms an
induction-dependent host-fitness burden, but a predicted-nontoxic one that grows normally
only means no burden was detected -- it says nothing about expression, folding or function.

Usage:
    python plot_monoculture_three_datasets.py
    python plot_monoculture_three_datasets.py --tmax 12 --point-level well
    python plot_monoculture_three_datasets.py --condition uninduced --stem control
"""

from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import plotnine as p9
from scipy.stats import levene, mannwhitneyu, shapiro, ttest_ind

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                   # .../ToxicityFilter_mfix  (depth-3 script)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import plot_monoculture_growth as G  # noqa: E402
from figures.figure_style import FS  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402
from colors import TOXIC, ENRICHED  # noqa: E402

# Dataset registry: (subdirectory, panel label). Panel order is figure order.
DATASETS = [
    ("BC", "BindCraft"),
    ("RFD3", "RFdiffusion3"),
    ("BoltzGen", "BoltzGen"),
]

# Same palette and legend title as the per-plate figures (RFD3/plot_monoculture_rfd3.py),
# so a red curve means the same thing here as it does there.
CLASS_TOXIC = "Toxic"
CLASS_SAFE = "Nontoxic and natural"
CLASS_ORDER = [CLASS_TOXIC, CLASS_SAFE]
CLASS_LEGEND_TITLE = "Predicted groups"
# Short forms for the AUC x axis, where the full label does not fit in a 1/3-width panel.
CLASS_AXIS_LABEL = {CLASS_TOXIC: "Toxic", CLASS_SAFE: "Nontoxic"}

# Asterisk coding for the pairwise Toxic-vs-Nontoxic bracket. Conventional thresholds;
# "ns" is spelled out rather than left blank so an absent effect is stated, not implied by
# whitespace.
SIG_LEVELS = [(0.001, "***"), (0.01, "**"), (0.05, "*")]
SIG_NS = "ns"

# Which test drives the asterisks. All three are ALWAYS computed and printed -- on this
# data they disagree about two of the three panels, so showing only the selected one would
# hide that the call is test-dependent. See pairwise_stats() for what separates them.
TESTS = ["mannwhitney", "welch", "student"]

AUC_VALUE = "OD600_corr"   # see the docstring -- deliberately not a flag
JITTER_SPAN = 0.30         # total x width the individual points are spread across

# The reader's clock drifts: the read nominally at 12 h is stamped 12.000179 h, so a bare
# `time_h <= 12` silently drops it and --tmax 12 would end the figure at 11.75 h. One
# minute of slack is far below the 15-min read interval, so it can never pull in the next
# read; it only forgives the drift.
TMAX_TOL_H = 1.0 / 60.0
GRID_TOL_H = 1e-3          # two plates' grids count as the same within 3.6 s


def find_tidy(root: Path, subdir: str) -> Path:
    """Locate the single *_od_tidy.csv in a dataset directory."""
    d = root / subdir
    if not d.is_dir():
        sys.exit(f"missing directory {d}")
    hits = sorted(d.glob("*_od_tidy.csv"))
    if not hits:
        sys.exit(f"no *_od_tidy.csv in {d} -- run RFD3/tidy_monoculture_od.py for this "
                 f"plate first (see that script's docstring for the flags)")
    if len(hits) > 1:
        sys.exit(f"{d} has {len(hits)} tidy tables ({[h.name for h in hits]}); "
                 f"expected exactly one")
    return hits[0]


def load(root: Path, tmax: float | None) -> pd.DataFrame:
    """Concatenate the three tidy tables, tagged by dataset.

    construct_id is NOT unique across plates -- every plate has a Tox_1 -- so every
    grouping downstream keys on (dataset, construct_id).
    """
    frames = []
    for subdir, label in DATASETS:
        path = find_tidy(root, subdir)
        d = pd.read_csv(path)
        missing = {"trial", "construct_class", "treatment", "time_h",
                   "OD600", AUC_VALUE, "well_uid"} - set(d.columns)
        if missing:
            sys.exit(f"{path} lacks column(s) {sorted(missing)} -- it was not written by "
                     f"RFD3/tidy_monoculture_od.py")
        d["dataset"] = label
        n_t = d["time_h"].nunique()
        if tmax is not None:
            d = d[d["time_h"] <= tmax + TMAX_TOL_H]
            if d.empty:
                sys.exit(f"--tmax {tmax} is before the first timepoint of {path.name}")
        n_con = d.loc[d["sample_type"] == "construct", "construct_id"].nunique()
        print(f"  {label:<13} {path.name:<32} {n_con} constructs, "
              f"{d['time_h'].nunique()}/{n_t} timepoints kept "
              f"(to {d['time_h'].max():.2f} h), trials {sorted(d['trial'].unique())}")
        frames.append(d)

    all_ = pd.concat(frames, ignore_index=True)
    all_["dataset"] = pd.Categorical(all_["dataset"], [l for _, l in DATASETS],
                                     ordered=True)
    all_["condition"] = pd.Categorical(
        all_["treatment"].map(G.CONDITION_LABEL), G.CONDITION_ORDER, ordered=True)
    if all_["condition"].isna().any():
        sys.exit("unmapped treatment(s): "
                 f"{sorted(all_.loc[all_['condition'].isna(), 'treatment'].unique())}")

    # A timepoint grid that differs between plates would make the shared x axis a lie and
    # would make AUC windows non-comparable. They are written by the same reader protocol,
    # so check rather than assume.
    grids = {lbl: np.array(sorted(g["time_h"].unique()))
             for lbl, g in all_.groupby("dataset", observed=True)}
    ref_lbl, ref = next(iter(grids.items()))
    off = [lbl for lbl, t in grids.items()
           if len(t) != len(ref) or not np.allclose(t, ref, atol=GRID_TOL_H)]
    if off:
        n = {k: len(v) for k, v in grids.items()}
        print(f"  WARNING: plate(s) {off} do not share {ref_lbl}'s timepoint grid ({n}); "
              f"the AUC windows are not directly comparable", file=sys.stderr)
    return all_


# --- figure 1: growth curves ----------------------------------------------------------
def build_means(tidy: pd.DataFrame, value: str, error: str) -> pd.DataFrame:
    """Average replicate wells per dataset x construct x timepoint."""
    keys = ["dataset", "condition", "construct_id", "construct_class", "sample_type",
            "time_h"]
    g = (tidy.groupby(keys, observed=True, dropna=False)
         .agg(od=(value, "mean"), sd=(value, "std"), n=(value, "size"))
         .reset_index())
    g["err"] = g["sd"] if error == "sd" else g["sd"] / np.sqrt(g["n"])
    g["ymin"] = g["od"] - g["err"]
    g["ymax"] = g["od"] + g["err"]
    # `series` is the line-grouping key: construct_id repeats across datasets, and without
    # this every panel's Tox_1 would be joined into one line across facets.
    g["series"] = g["dataset"].astype(str) + "|" + g["construct_id"].astype(str)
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


def growth_figure(g: pd.DataFrame, args, ew, ylim, ylab) -> p9.ggplot:
    constructs, controls = split_series(g)
    p = p9.ggplot()
    p = G.add_uncertainty(p, constructs, args, ew, map_to="cls", group="series")
    p += p9.geom_line(constructs, p9.aes("time_h", "od", color="cls", group="series"),
                      size=args.line_size)
    p = G.add_controls(p, controls, args, ew, legend=True)
    p += p9.scale_color_manual(values={CLASS_TOXIC: args.toxic_color,
                                       CLASS_SAFE: args.safe_color},
                               limits=CLASS_ORDER, name=CLASS_LEGEND_TITLE)
    # Display Nontoxic and natural above Toxic without changing class or curve order.
    p += p9.guides(color=p9.guide_legend(reverse=True))
    if args.xbreaks:
        p += p9.scale_x_continuous(breaks=list(args.xbreaks))
    p += p9.facet_wrap("~dataset", nrow=1)
    for layer in G.base_theme(args, ylim, ylab):
        p += layer
    return p


# --- figure 2: AUC --------------------------------------------------------------------
def well_auc(tidy: pd.DataFrame) -> pd.DataFrame:
    """Trapezoidal AUC of blank-corrected OD600 vs time, one row per well."""
    rows = []
    keys = ["dataset", "condition", "construct_class", "construct_id", "trial", "well_uid"]
    for k, w in tidy.sort_values("time_h").groupby(keys, observed=True):
        rows.append({**dict(zip(keys, k)),
                     "auc": float(np.trapezoid(w[AUC_VALUE].to_numpy(),
                                               w["time_h"].to_numpy())),
                     "n_timepoints": len(w)})
    out = pd.DataFrame(rows)
    out["dataset"] = pd.Categorical(out["dataset"], [l for _, l in DATASETS], ordered=True)
    return out


def auc_points(wells: pd.DataFrame, level: str) -> pd.DataFrame:
    """The individual points to draw: one per construct (means of its wells) or per well.

    Construct level is the default because the wells of one construct are technical
    replicates of the same plasmid -- treating all 4 as independent points would be
    pseudoreplication and would make the error bars look ~2x tighter than the biology
    supports. --point-level well shows the raw well spread instead.
    """
    if level == "well":
        return wells.rename(columns={"auc": "value"}).assign(unit=wells["well_uid"])
    g = (wells.groupby(["dataset", "condition", "construct_class", "construct_id"],
                       observed=True)
         .agg(value=("auc", "mean"), n_wells=("auc", "size")).reset_index())
    return g.assign(unit=g["construct_id"])


def parse_add_point(spec: str) -> dict:
    """Parse DATASET:CLASS:VALUE[:LABEL] into an imputed-point record.

    An added point is NOT a measurement -- it has no wells and no OD600 trace. It is drawn
    as an OPEN marker and reported separately so it can never be mistaken for one.
    """
    parts = spec.split(":")
    if len(parts) not in (3, 4):
        sys.exit(f"--add-point {spec!r}: expected DATASET:CLASS:VALUE[:LABEL]")
    ds_in, cls_in, val_in = parts[0], parts[1], parts[2]
    label = parts[3] if len(parts) == 4 else "added"

    by_label = {l.lower(): l for _, l in DATASETS}
    by_key = {k.lower(): l for k, l in DATASETS}
    ds = by_label.get(ds_in.lower()) or by_key.get(ds_in.lower())
    if ds is None:
        sys.exit(f"--add-point {spec!r}: unknown dataset {ds_in!r}; expected one of "
                 f"{[l for _, l in DATASETS]}")
    cls = {"toxic": CLASS_TOXIC, "nontoxic": CLASS_SAFE,
           CLASS_SAFE.lower(): CLASS_SAFE}.get(cls_in.lower())
    if cls is None:
        sys.exit(f"--add-point {spec!r}: unknown class {cls_in!r}; expected Toxic or "
                 f"Nontoxic")
    try:
        value = float(val_in)
    except ValueError:
        sys.exit(f"--add-point {spec!r}: {val_in!r} is not a number")
    return {"dataset": ds, "construct_class": cls, "value": value,
            "construct_id": label, "unit": label, "imputed": True}


def add_imputed(df: pd.DataFrame, specs: list[dict]) -> pd.DataFrame:
    """Append the imputed points to a points/units frame.

    One row each, regardless of --point-level: an added point stands for a construct that
    was never grown, so it has no wells to expand into. At --point-level well that makes
    it a single marker among many, which UNDERSTATES it visually relative to the measured
    constructs' 4 markers apiece -- worth knowing before reading the well-level panel.
    """
    if "imputed" not in df.columns:
        df = df.assign(imputed=False)
    if not specs:
        return df
    extra = pd.DataFrame(specs)
    for col in ("condition",):
        if col in df.columns and not df.empty:
            extra[col] = df[col].iloc[0]
    out = pd.concat([df, extra], ignore_index=True)
    out["dataset"] = pd.Categorical(out["dataset"].astype(str),
                                    [l for _, l in DATASETS], ordered=True)
    return out


def stars(p: float) -> str:
    for thr, mark in SIG_LEVELS:
        if p < thr:
            return mark
    return SIG_NS


def min_two_sided_p(n1: int, n2: int) -> float:
    """Smallest two-sided Mann-Whitney p this group-size pair can produce.

    With 4-5 constructs per group the test is coarse: perfect separation of 4 vs 5 bottoms
    out at p = 0.016, so that comparison can never earn more than a single asterisk no
    matter how large the effect. Printing the floor keeps a "*" from being read as a weak
    effect when it is actually the strongest result the design can express.
    """
    return 2.0 / comb(n1 + n2, n1)


def pairwise_stats(units: pd.DataFrame, test: str) -> pd.DataFrame:
    """Toxic vs Nontoxic per dataset, one row each, by all three tests.

    `units` carries one row per INDEPENDENT unit (see --stat-level). Computed once and
    handed to both the figure and the printed report, so the asterisks on the panel and
    the p-values in the log cannot drift apart. `test` picks which p drives the asterisks.

    Which to use is a real choice on this data, not a formality:
      * mannwhitney -- rank-based, assumes nothing about the shape. Cost: it is COARSE at
        these group sizes (see min_two_sided_p) and cannot resolve below p = 0.008.
      * welch -- t-test WITHOUT the equal-variance assumption. The toxic groups here carry
        100-200x the variance of the nontoxic ones (one crashed construct blows up the
        SD), and Welch pays for that in Satterthwaite df, so it can LOSE power exactly
        where the rank test sees clean separation.
      * student -- pooled-variance t-test. With variance ratios of 100-200x its pooled SD
        is meaningless; it is offered for completeness and should not be the reported test.
    """
    rows = []
    for ds, g in units.groupby("dataset", observed=True):
        a = g.loc[g["construct_class"] == CLASS_TOXIC, "value"]
        b = g.loc[g["construct_class"] == CLASS_SAFE, "value"]
        if a.empty or b.empty:
            print(f"  WARNING: {ds} has no {'Toxic' if a.empty else 'Nontoxic'} units; "
                  f"no comparison drawn for that panel", file=sys.stderr)
            continue
        u, p_mwu = mannwhitneyu(a, b, alternative="two-sided")
        p_welch = float(ttest_ind(a, b, equal_var=False).pvalue)
        p_student = float(ttest_ind(a, b, equal_var=True).pvalue)
        pv = {"mannwhitney": float(p_mwu), "welch": p_welch,
              "student": p_student}[test]
        # Assumption diagnostics for the t-tests, reported rather than acted on: with 4-5
        # values per group they are themselves underpowered, so a passing Shapiro is not
        # evidence of normality -- only a failing one is evidence against it.
        var_ratio = (float(a.var(ddof=1) / b.var(ddof=1))
                     if len(b) > 1 and b.var(ddof=1) > 0 else np.inf)
        sh = [float(shapiro(v).pvalue) if len(v) >= 3 else np.nan for v in (a, b)]
        lev = float(levene(a, b).pvalue) if len(a) > 1 and len(b) > 1 else np.nan
        floor = min_two_sided_p(len(a), len(b))
        rows.append({"dataset": ds, "n_toxic": len(a), "n_safe": len(b),
                     "mean_toxic": a.mean(), "sd_toxic": a.std(),
                     "mean_safe": b.mean(), "sd_safe": b.std(),
                     "diff": b.mean() - a.mean(), "U": float(u),
                     "p_mwu": float(p_mwu), "p_welch": p_welch, "p_student": p_student,
                     "p": pv, "stars": stars(pv), "test": test,
                     "var_ratio": var_ratio, "shapiro_toxic": sh[0],
                     "shapiro_safe": sh[1], "levene": lev,
                     "p_floor": floor,
                     # The discreteness floor is a property of the RANK test only; a
                     # t-test has no such bound, so the note must not fire for one.
                     "at_floor": bool(test == "mannwhitney"
                                      and np.isclose(p_mwu, floor))})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["dataset"] = pd.Categorical(out["dataset"], [l for _, l in DATASETS],
                                        ordered=True)
    return out


def auc_figure(pts: pd.DataFrame, sig: pd.DataFrame, args) -> p9.ggplot:
    """Predicted-group AUC per panel: individual points, group mean, mean +/- SD bars."""
    pts = pts.copy()
    if "imputed" not in pts.columns:
        pts["imputed"] = False
    pts["imputed"] = pts["imputed"].fillna(False).astype(bool)
    pts["cls"] = pd.Categorical(pts["construct_class"], CLASS_ORDER, ordered=True)
    if pts["cls"].isna().any():
        sys.exit(f"construct_class value(s) "
                 f"{sorted(set(pts.loc[pts['cls'].isna(), 'construct_class']))} "
                 f"are not in CLASS_ORDER {CLASS_ORDER}")
    # Numeric x, so the individual points can be offset by hand. geom_jitter would move
    # them randomly on every run, which makes two renders of the same data disagree.
    pts["xc"] = pts["cls"].cat.codes + 1.0
    pts = pts.sort_values(["dataset", "cls", "value"])
    idx = pts.groupby(["dataset", "cls"], observed=True).cumcount()
    n = pts.groupby(["dataset", "cls"], observed=True)["value"].transform("size")
    # Evenly spaced within the group; a single point sits dead centre.
    pts["x"] = pts["xc"] + np.where(n > 1, (idx / (n - 1).clip(lower=1) - 0.5), 0.0) * JITTER_SPAN

    stat = (pts.groupby(["dataset", "cls"], observed=True)
            .agg(mean=("value", "mean"), sd=("value", "std"), n=("value", "size"))
            .reset_index())
    stat["xc"] = stat["cls"].cat.codes + 1.0
    stat["ymin"] = stat["mean"] - stat["sd"]
    stat["ymax"] = stat["mean"] + stat["sd"]

    # Headroom must clear the ERROR BARS, not just the points: a group whose SD exceeds
    # its point spread (BindCraft nontoxic: mean+SD = 10.8 vs top point 9.4) had its upper
    # cap clipped off by the panel edge when this was sized on the points alone.
    vmax = float(max(pts["value"].max(), stat["ymax"].max()))
    draw_br = bool(args.brackets) and not sig.empty
    y_line = vmax * 1.07              # the bracket rail, above every drawn element
    tick = vmax * 0.025               # downward ticks at each end of the rail
    y_text = y_line + vmax * 0.015    # asterisks sit just above the rail
    # Reclaim the bracket's headroom when nothing is drawn in it, so --no-brackets is a
    # tighter panel rather than the same panel with a blank band across the top.
    ytop = (y_line + vmax * 0.17) if draw_br else vmax * 1.08
    # The axis normally sits flush at 0. A point AT 0 (an added zero) would then be half
    # cut off by the panel edge, so open a sliver -- and only then, so every other figure
    # keeps the flush baseline.
    ybot = -0.03 * vmax if float(pts["value"].min()) <= 0 else 0.0

    # One 4-point path per panel: down-tick, across, down-tick. Drawn in plain black
    # rather than a group colour -- the bracket belongs to the COMPARISON, not to either
    # group, and colouring it would imply it did.
    # iterrows() hands back plain strings, so the rebuilt frame must be re-cast to the
    # ordered Categorical. Without it plotnine sees one layer whose `dataset` is unordered
    # and falls back to ALPHABETICAL facets -- BindCraft | BoltzGen | RFdiffusion3.
    order = [l for _, l in DATASETS]
    br = pd.concat([
        pd.DataFrame({"dataset": str(r["dataset"]),
                      "bx": [1.0, 1.0, 2.0, 2.0],
                      "by": [y_line - tick, y_line, y_line, y_line - tick]})
        for _, r in sig.iterrows()
    ], ignore_index=True) if draw_br else pd.DataFrame(columns=["dataset", "bx", "by"])
    br["dataset"] = pd.Categorical(br["dataset"], order, ordered=True)
    lab = sig.assign(lx=1.5, ly=y_text) if draw_br else pd.DataFrame()
    if draw_br:
        lab = lab.assign(dataset=pd.Categorical(lab["dataset"].astype(str), order,
                                                ordered=True))

    p = (
        p9.ggplot()
        + p9.geom_errorbar(stat, p9.aes("xc", ymin="ymin", ymax="ymax", color="cls"),
                           width=0.22, size=args.line_size * 0.8, show_legend=False)
        + p9.geom_crossbar(stat, p9.aes("xc", y="mean", ymin="mean", ymax="mean",
                                        color="cls"),
                           width=0.42, size=args.line_size * 0.8, fatten=0,
                           show_legend=False)
        # Measured points are filled; added (imputed) points are OPEN, so a marker that
        # stands for a construct with no OD600 trace cannot be read as a measured well.
        + p9.geom_point(pts[~pts["imputed"]], p9.aes("x", "value", color="cls"),
                        size=args.point_size, alpha=0.85, stroke=0)
        + p9.geom_point(pts[pts["imputed"]], p9.aes("x", "value", color="cls"),
                        size=args.point_size * 1.5, fill="none", stroke=0.7,
                        show_legend=False)
        + p9.scale_color_manual(values={CLASS_TOXIC: args.toxic_color,
                                        CLASS_SAFE: args.safe_color},
                                limits=CLASS_ORDER, name=CLASS_LEGEND_TITLE)
        + p9.scale_x_continuous(breaks=[1.0, 2.0],
                                labels=[CLASS_AXIS_LABEL[c] for c in CLASS_ORDER],
                                limits=(0.5, 2.5))
        # AUC is an area, so the axis starts at 0 -- a floating baseline would exaggerate
        # the gap between the groups. Headroom is kept at the top only.
        + p9.scale_y_continuous(expand=(0, 0, 0.06, 0))
        + p9.coord_cartesian(ylim=(ybot, ytop))
        + p9.facet_wrap("~dataset", nrow=1)
        + p9.labs(x="", y="OD$_{600}$ AUC (OD$\\cdot$h)")
        + p9.theme_bw() + paper_theme()
        + p9.theme(panel_grid_minor=p9.element_blank(),
                   panel_grid_major_x=p9.element_blank(),
                   legend_key=p9.element_blank(),
                   legend_box_spacing=0.012)
    )
    if draw_br:
        p += p9.geom_path(br, p9.aes("bx", "by"), color="black",
                          size=args.line_size * 0.5)
        p += p9.geom_text(lab, p9.aes("lx", "ly", label="stars"), color="black",
                          size=FS["annot"], va="bottom")
    return p


def report_auc(wells: pd.DataFrame, pts: pd.DataFrame, sig: pd.DataFrame,
               level: str, stat_level: str, window: str) -> None:
    """Print the numbers behind the AUC figure, and the group comparison per dataset."""
    print(f"\nOD600 AUC ({AUC_VALUE}, {window}), per construct, both trials pooled:")
    tab = (wells.groupby(["dataset", "construct_class", "construct_id"], observed=True)
           .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), n_wells=("auc", "size"))
           .round(2))
    print(tab.to_string())

    print(f"\ngroup summary (points plotted = one per {level}):")
    for ds, g in pts.groupby("dataset", observed=True):
        parts = [f"{cls} n={len(v)} mean={v.mean():.2f} SD={v.std():.2f}"
                 for cls in CLASS_ORDER
                 for v in [g.loc[g["construct_class"] == cls, "value"]]]
        print(f"  {ds:<13} " + " | ".join(parts))

    test = sig["test"].iloc[0] if not sig.empty else "none"
    print(f"\npairwise Toxic vs Nontoxic, two-sided, one value per {stat_level}. "
          f"The asterisks on the figure encode the {test} column:")
    hdr = (f"  {'dataset':<13} {'n':>7}  {'diff':>7}  {'Mann-Whitney':>13}  "
           f"{'Welch t':>9}  {'Student t':>9}   drawn")
    print(hdr)
    for _, r in sig.iterrows():
        mark = {"mannwhitney": "p_mwu", "welch": "p_welch", "student": "p_student"}[test]
        cells = []
        for col, w in (("p_mwu", 13), ("p_welch", 9), ("p_student", 9)):
            txt = f"{r[col]:.4f}{'<' if col == mark else ' '}"
            cells.append(f"{txt:>{w}}")
        print(f"  {r['dataset']:<13} {int(r['n_toxic'])}v{int(r['n_safe']):<5}  "
              f"{r['diff']:+7.2f}  " + "  ".join(cells) + f"   {r['stars']}")
    print("  key: " + ", ".join(f"{m} p<{t}" for t, m in SIG_LEVELS) + f", {SIG_NS} = not "
          f"significant. `<` marks the test the figure uses (--test).")

    if len(set(sig["stars"])) and any(
            stars(r["p_mwu"]) != stars(r["p_welch"]) for _, r in sig.iterrows()):
        flips = [f"{r['dataset']} ({stars(r['p_mwu'])} -> {stars(r['p_welch'])})"
                 for _, r in sig.iterrows()
                 if stars(r["p_mwu"]) != stars(r["p_welch"])]
        print(f"  WARNING: Mann-Whitney and Welch DISAGREE on {', '.join(flips)}. The "
              f"asterisk is test-dependent\n           on this data, so state which test "
              f"was used in the caption -- and do not pick the test\n           after "
              f"seeing which one gives the answer you want.")

    print("\n  t-test assumptions (reported, not enforced -- both are underpowered at "
          "n=4-5, so a passing\n  test is not evidence the assumption HOLDS, only a "
          "failing one is evidence against it):")
    for _, r in sig.iterrows():
        bad = []
        if r["var_ratio"] > 4 or r["var_ratio"] < 0.25:
            bad.append("unequal variance -> Student t invalid, use Welch")
        if min(r["shapiro_toxic"], r["shapiro_safe"]) < 0.05:
            bad.append("non-normal group -> favours the rank test")
        print(f"    {r['dataset']:<13} var ratio {r['var_ratio']:>7.1f}x  "
              f"Shapiro tox/safe {r['shapiro_toxic']:.3f}/{r['shapiro_safe']:.3f}  "
              f"Levene {r['levene']:.3f}"
              + (f"   <-- {'; '.join(bad)}" if bad else ""))

    at_floor = sig[sig["at_floor"]]
    if not at_floor.empty:
        names = ", ".join(str(d) for d in at_floor["dataset"])
        print(f"  NOTE: {names} sit at the SMALLEST p their group sizes can produce -- the "
              f"two groups are\n        perfectly separated, and the asterisk count is "
              f"capped by n, not by effect size. A bigger\n        effect could not earn "
              f"more stars here.")

    clipped = []
    for (ds, cls), g in pts.groupby(["dataset", "construct_class"], observed=True):
        lo = g["value"].mean() - g["value"].std()
        if lo < 0:
            clipped.append(f"{ds}/{cls} (mean-SD = {lo:.2f})")
    if clipped:
        print(f"  NOTE: mean-SD falls below 0 for {', '.join(clipped)}. AUC cannot be "
              f"negative, so the y axis stops at 0 and those error bars are drawn "
              f"CLIPPED -- the spread is wider than the figure can show.")

    # The caveat is not the same one at the two stat levels, and getting it backwards is
    # how a pseudoreplicated p-value ends up quoted as a result.
    if stat_level == "well":
        print("  CAVEAT: --stat-level well tests WELLS, and the 4 wells of a construct are "
              "technical replicates\n          of one plasmid, not independent samples. "
              "That inflates n ~4x and shrinks p accordingly --\n          these p-values "
              "are PSEUDOREPLICATED and must not be quoted. The group means are identical\n"
              "          either way (the design is balanced); only the spread, the n and "
              "the p change.")
    else:
        print("  CAVEAT: the test rests on a handful of CONSTRUCTS per group (see n= "
              "above), so it has very\n          little power -- a `ns` here is not "
              "evidence that the groups match.")
        if level == "well":
            print("          Note the mismatch on purpose: the panel draws one point per "
                  "WELL, but the asterisks\n          are computed per CONSTRUCT, which is "
                  "the independent unit. Say so in the caption.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE,
                    help="directory containing the BC/ RFD3/ BoltzGen/ subdirectories")
    ap.add_argument("--outdir", type=Path, default=HERE / "combined")
    ap.add_argument("--stem", default="three_datasets")
    ap.add_argument("--condition", default="induced", choices=["induced", "uninduced"],
                    help="which arm both figures show (default: induced, where an "
                         "induction-dependent burden appears)")
    ap.add_argument("--growth-trial", type=int, default=1, metavar="N",
                    help="colony shown on the growth figure (default: 1)")
    ap.add_argument("--tmax", type=float, default=12.0, metavar="HOURS",
                    help="truncate every series -- and the AUC window -- at this "
                         "timepoint (default: 12)")
    ap.add_argument("--value", default="OD600", choices=["OD600", "OD600_corr"],
                    help="y value on the GROWTH figure only; the AUC is always computed "
                         f"on {AUC_VALUE} (see the docstring)")
    ap.add_argument("--point-level", default="construct", choices=["construct", "well"],
                    help="what one point on the AUC figure is (default: construct, the "
                         "mean of its wells -- see auc_points())")
    ap.add_argument("--stat-level", default="construct", choices=["construct", "well"],
                    help="the independent unit the asterisks are computed on. Deliberately "
                         "INDEPENDENT of --point-level and defaulting to construct even "
                         "when the panel draws one point per well: the 4 wells of a "
                         "construct are technical replicates, so testing on them is "
                         "pseudoreplication and inflates significance ~4x. Set `well` only "
                         "if you know why you want that")
    ap.add_argument("--add-point", nargs="*", default=[], metavar="SPEC",
                    help="add a point that was never measured, as "
                         "DATASET:CLASS:VALUE[:LABEL] (repeatable). It joins the group's "
                         "stats as one unit and is drawn as an OPEN marker. Use for a "
                         "construct with no growth trace at all -- e.g. one the synthesis "
                         "vendor could not build. NOTE this imports a verdict from a "
                         "DIFFERENT assay onto the OD600 axis; say so in the caption")
    ap.add_argument("--test", default="mannwhitney", choices=TESTS,
                    help="which test the asterisks encode (default: mannwhitney). All "
                         "three are computed and printed regardless. On this data they "
                         "disagree about BoltzGen and BindCraft -- see pairwise_stats()")
    ap.add_argument("--no-brackets", dest="brackets", action="store_false",
                    help="omit the pairwise significance bracket from the AUC figure. The "
                         "test is still computed and printed -- this hides the annotation, "
                         "it does not skip the comparison")
    ap.add_argument("--error", default="sd", choices=["sd", "sem"],
                    help="error bars on the GROWTH figure (AUC bars are always mean+/-SD)")
    ap.add_argument("--errorbar-every", type=int, default=4,
                    help="draw a growth-curve error bar every Nth timepoint (4 = hourly)")
    ap.add_argument("--no-errorbars", dest="errorbars", action="store_false")
    ap.add_argument("--errorbar-frac", dest="errorbar_width_frac", type=float, default=0.45)
    ap.add_argument("--errorbar-alpha", type=float, default=0.75)
    ap.add_argument("--toxic-color", default=TOXIC, metavar="HEX")
    ap.add_argument("--safe-color", default=ENRICHED, metavar="HEX")
    ap.add_argument("--xbreaks", nargs="*", type=float, default=[0, 4, 8, 12], metavar="H",
                    help="x ticks on the growth figure; the default keeps the three "
                         "panels' labels from colliding at the panel borders")
    ap.add_argument("--line-size", type=float, default=1.0)
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--width-class", default="two_col",
                    choices=["one_col", "intermediate", "two_col"])
    ap.add_argument("--growth-aspect", type=float, default=0.38)
    ap.add_argument("--auc-aspect", type=float, default=0.42)
    ap.add_argument("--only", nargs="+", default=None, choices=["growth", "auc"],
                    help="write only these figures (default: both)")
    args = ap.parse_args()

    print(f"reading tidy tables under {args.root}")
    tidy = load(args.root, args.tmax)

    arm = G.CONDITION_LABEL["M2" if args.condition == "induced" else "M1"]
    tidy = tidy[tidy["condition"] == arm]
    window = f"0-{tidy['time_h'].max():.2f} h"
    print(f"condition: {arm} ({args.condition}); window {window}")

    # --- growth, one colony ---------------------------------------------------
    gt = tidy[tidy["trial"] == args.growth_trial]
    if gt.empty:
        sys.exit(f"--growth-trial {args.growth_trial} not present; available: "
                 f"{sorted(set(tidy['trial']))}")
    means = build_means(gt, args.value, args.error)
    n_wells = sorted(int(x) for x in
                     means.query("sample_type == 'construct'")["n"].unique())
    print(f"growth figure: trial {args.growth_trial} only, "
          f"{means.query('sample_type == \"construct\"')['series'].nunique()} constructs, "
          f"wells per mean = {n_wells}, error = {args.error}")
    if max(n_wells) <= 2:
        print("  NOTE: one colony means each curve is the mean of its 2 technical wells, "
              "so these error bars are within-colony scatter only -- they carry no "
              "between-colony variance. The AUC figure pools both colonies.")

    ew = (means["time_h"].max() - means["time_h"].min()) * 0.012
    lo, hi = float(means["ymin"].min()), float(means["ymax"].max())
    pad = 0.04 * (hi - lo)
    ylim = (lo - pad, hi + pad)
    ylab = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr") else "")

    # --- AUC, both colonies ---------------------------------------------------
    con = tidy[tidy["sample_type"] == "construct"]
    wells = well_auc(con)
    added = [parse_add_point(spec) for spec in args.add_point]
    pts = add_imputed(auc_points(wells, args.point_level), added)
    # The stat unit is chosen independently of the plotted unit -- see --stat-level.
    units = pts if args.stat_level == args.point_level else add_imputed(
        auc_points(wells, args.stat_level), added)
    for a in added:
        print(f"  ADDED POINT: {a['dataset']} / {a['construct_class']} / "
              f"{a['construct_id']} = {a['value']:.2f} OD.h -- imputed, NOT measured; "
              f"counts as one unit in the test and is drawn as an open marker")
    sig = pairwise_stats(units, args.test)
    report_auc(wells, pts, sig, args.point_level, args.stat_level, window)

    figs = {
        "growth": (growth_figure(means, args, ew, ylim, ylab),
                   f"{args.stem}_growth_trial{args.growth_trial}", args.growth_aspect),
        "auc": (auc_figure(pts, sig, args), f"{args.stem}_auc", args.auc_aspect),
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    print()
    for key, (p, stem, asp) in figs.items():
        if args.only and key not in args.only:
            continue
        w, h = save_plotnine(p, args.outdir / stem, width_class=args.width_class,
                             aspect=asp)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
