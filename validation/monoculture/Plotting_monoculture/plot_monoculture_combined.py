#!/usr/bin/env python3
"""
Combined-trial growth figures: the same two plots as plot_monoculture_growth.py, but
averaging all 6 replicates (3 per trial x 2 trials) instead of 3 from a single trial.

For the BindCraft/Figure 1c analysis, pass --tidy monoculture_od_combined_tidy.csv
from combine_trials.py. The bare --tidy default currently targets the separate
metagenomic plate and does not select the Figure 1c input.

What changes versus the single-trial script:
  * every mean pools 6 wells across both trials, so SD/SEM now include between-trial
    variance as well as within-trial variance. Error bars are legitimately wider; that is
    reproducibility being measured, not noise being added.
  * T08A0122 and T04A0949 rest on 3 replicates (trial 2 only) because their trial-1 wells
    held the wrong samples. They are plotted alongside everything else, and the reduced n
    is reported on stdout at every run. Nothing on the figure marks them.
  * no trial-offset correction is applied: means are the raw pooled values.
  * --trials 2 restricts to trial 2, which is how the manuscript panel is rendered.

Plotting machinery (panels, palette, control layers, paper theme) is imported from
plot_monoculture_growth rather than copied, so the single-trial and combined figures
cannot drift apart. Only the input table and the reporting differ.

Writes the two canonical figures, same names as the single-trial script:
  <stem>_toxicity3_errorbar.png       induced arm only, single panel
  <stem>_toxicity3_both_errorbar.png  uninduced | induced, two panels

With --by-trial, two more that keep the trials in separate panels instead of pooling
their wells (re-added 2026-09-03; an earlier by-trial variant was removed 2026-08-09):
  <stem>_toxicity3_bytrial_errorbar.png       induced arm only, Trial 1 | Trial 2
  <stem>_toxicity3_bytrial_both_errorbar.png  2x2, trial (rows) x induction (columns)
These carry WITHIN-trial error bars and take their y limits from their own means frame,
so they are NOT axis-comparable with the pooled pair above.

The colour-scheme and layout variants this script used to emit (continuous log2FC
colourbar, diverging / symmetric / dead-zone ramps, slide figures, 2-class panels, the
induced/uninduced ratio plots and build_ratio_bytrial) were removed 2026-08-09 -- the
3-class error-bar pair is canonical. Recover from git if ever needed.

Usage:
    python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv
    python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --trials 2 --stem trial2 --outdir results_trial2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                   # .../ToxicityFilter_mfix
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import plot_monoculture_growth as G  # noqa: E402
from figures.plotnine_style import save_plotnine  # noqa: E402

DEFAULT_TIDY = HERE / "metagenomic/monoculture_odtrial2_tidy.csv"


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
    ap.add_argument("--aspect", type=float, default=0.45)
    ap.add_argument("--single-aspect", type=float, default=0.70)
    ap.add_argument("--by-trial", action="store_true",
                    help="ALSO write the two by-trial figures, which keep the trials in "
                         "separate panels instead of pooling their wells. Needs a tidy "
                         "table holding more than one trial")
    ap.add_argument("--bytrial-aspect", type=float, default=0.75, metavar="R",
                    help="height/width of the 2x2 trial x induction figure (default 0.75, "
                         "matching the RFD3/LEAH _bytrial_both_ panels)")
    args = ap.parse_args()


    if not args.tidy.exists():
        sys.exit(f"missing {args.tidy} -- run combine_trials.py first")

    tidy = pd.read_csv(args.tidy)

    # A raw per-trial tidy table (straight from tidy_monoculture_od.py) has no `trial`
    # column. Synthesise one so the same code path works and report_depth has something
    # to count.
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

    # build_means groups by construct x condition x time only, so every well in the frame
    # is pooled regardless of which trial it came from -- which is exactly the 6-replicate
    # average wanted here.
    g = G.build_means(tidy, args.value, args.error)
    n_con = g.query("sample_type == 'construct'")["construct_id"].nunique()
    n_ctl = g.query("sample_type != 'construct'")["construct_id"].nunique()
    obs = sorted(g.query("sample_type == 'construct'")["n"].unique())
    print(f"{n_con} constructs + {n_ctl} controls, {g['time_h'].nunique()} timepoints, "
          f"error = {args.error}, replicates per mean = {[int(x) for x in obs]}")

    p_tox3, p_tox3_both = G.make_plots(g, args)

    # By-trial pair. Built from their own means frame (within-trial error bars) and their
    # own y limits, so they are comparable with each other but NOT with the pooled pair
    # above -- the error bars are a different quantity.
    bytrial = []
    if args.by_trial:
        n_trials = tidy["trial"].nunique()
        if n_trials < 2:
            sys.exit(f"--by-trial needs more than one trial; {args.tidy.name} holds "
                     f"{n_trials} after --trials/--exclude filtering")
        gt = G.build_means(tidy, args.value, args.error, by_trial=True)
        con_t, ctl_t = G.split_series(gt)
        ew_t = (gt["time_h"].max() - gt["time_h"].min()) * 0.012
        pad_t = 0.04 * (gt["ymax"].max() - gt["ymin"].min())
        ylim_t = (float(gt["ymin"].min() - pad_t), float(gt["ymax"].max() + pad_t))
        ylab_t = "OD$_{600}$" + (" (blank-corrected)" if args.value.endswith("corr")
                                 else "")
        obs_t = sorted(gt.query("sample_type == 'construct'")["n"].unique())
        print(f"by-trial figures: trials "
              f"{sorted(int(t) for t in gt['trial'].unique())}, "
              f"replicates per mean = {[int(x) for x in obs_t]} (WITHIN-trial error bars)")
        bytrial = [
            (G.panel_toxicity(con_t, ctl_t, args, ew_t, ylim_t, ylab_t, by_trial=True),
             f"{args.stem}_toxicity3_bytrial_errorbar",
             args.width_class, args.aspect),
            (G.panel_toxicity(con_t, ctl_t, args, ew_t, ylim_t, ylab_t,
                              both_conditions=True, by_trial=True),
             f"{args.stem}_toxicity3_bytrial_both_errorbar",
             args.width_class, args.bytrial_aspect),
        ]

    args.outdir.mkdir(parents=True, exist_ok=True)
    for p, stem, wc, asp in (
        (p_tox3, f"{args.stem}_toxicity3_errorbar",
         args.single_width_class, args.single_aspect),
        (p_tox3_both, f"{args.stem}_toxicity3_both_errorbar",
         args.width_class, args.aspect),
        *bytrial,
    ):
        w, h = save_plotnine(p, args.outdir / stem, width_class=wc, aspect=asp)
        print(f"wrote {args.outdir / stem}.png  ({w} x {h} in)")


if __name__ == "__main__":
    main()
