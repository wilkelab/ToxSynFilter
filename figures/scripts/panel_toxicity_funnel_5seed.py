"""Plot labeled BindCraft toxicity through nested filtering stages across five seeds.

Reads stage-03 thresholded predictions: all designs, ToxFilter pass, double pass.
Bars show mean toxic percentage, points show seeds, and error bars show SD
(--errorbar sem selects SEM). Reports one-sided paired Wilcoxon tests against
the unfiltered pool, with the alternative fixed to lower toxicity after filtering.
The spread across seeds shows how much the result depends on which train/test
split was drawn and which model was fitted on it.
"""
from pathlib import Path


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(_REPO))
from figures.figure_style import apply_style, FS, save_figure
from figures.ggplot_theme import ggplot_panel

OUTPUTS_ROOT = _REPO / "ToxSynFilterPipeline/outputs_model_training_0611"
DEF_OUT = _REPO / "figures/_renders"
DEF_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]

STAGE_ORDER = ["all", "tox_pass", "double"]
STAGE_LABEL = {
    "all":      "All designs\n(no filter)",
    "tox_pass": "ToxFilter pass\n(pred. non-toxic)",
    "double":   "Double-pass\n(Tox + Nat)",
}
STAGE_FILL = {"all": "#9E9E9E", "tox_pass": "#9E9E9E", "double": "#9E9E9E"}
STAGE_EDGE = {"all": "#6f6f6f", "tox_pass": "#6f6f6f", "double": "#6f6f6f"}

RNG_SEED = 0


TREE = "outputs_03_threshnat_p75"   # canonical: ratio override over BOTH natural classes


# Per-seed tables carrying only the four columns this panel reads.
# Regenerate with tools/export_figure_tables.py --panel 3e.
TRACKED = _REPO / "ToxSynFilterPipeline/outputs/figure_tables"


def predictions_path(seed: int) -> Path:
    """Return one seed's predictions path: the tracked table if it exists, else the
    path into the full stage-03 tree. Existence is not checked here; main() skips
    seeds whose file is missing."""
    slim = TRACKED / f"funnel_seed_{seed}.csv"
    return slim if slim.exists() else (
        OUTPUTS_ROOT / f"seed_{seed}/{TREE}/test_combined_all_predictions.csv")


def stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def draw_bracket(ax, y0, y1, x, w, text):
    """Draw a significance bracket right of the bars: an arm of length w leaves each
    row (y0, y1) at x, a vertical spine joins the arms at x+w, text sits past it."""
    ax.plot([x, x + w, x + w, x], [y0, y0, y1, y1], lw=0.9, color="black", zorder=6)
    ax.text(x + w + 0.6, (y0 + y1) / 2, text, ha="left", va="center",
            fontsize=FS["annot"], color="black")


def per_seed_pct_toxic(seed: int):
    """Return dict stage -> (pct_toxic, n) for one seed's labeled BindCraft."""
    # Prediction tables normally carry natfilter_pass; derive it from the predicted
    # class when a table only has pred_nat_str.
    cols = pd.read_csv(predictions_path(seed), nrows=0).columns
    want = ["source_class", "label", "pred_tox_bcmodel"]
    want += ["natfilter_pass"] if "natfilter_pass" in cols else ["pred_nat_str"]
    df = pd.read_csv(predictions_path(seed), usecols=want)
    if "natfilter_pass" not in df.columns:
        df["natfilter_pass"] = df["pred_nat_str"].astype(str).str.strip() != "bindcraft"
    bc = df[(df["source_class"].astype(str).str.strip() == "bindcraft")
            & (df["label"].notna())].copy()
    bc["label"] = bc["label"].astype(int)
    nontox = bc["pred_tox_bcmodel"].astype(int) == 0
    natpass = bc["natfilter_pass"].astype(str).str.strip().str.lower().isin(["true", "1"])

    masks = {"all": np.ones(len(bc), bool),
             "tox_pass": nontox.to_numpy(),
             "double": (nontox & natpass).to_numpy()}
    out = {}
    for stage, m in masks.items():
        n = int(m.sum())
        pct = 100.0 * float(bc.loc[m, "label"].mean()) if n else np.nan
        out[stage] = (pct, n)
    return out


def main():
    global TREE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEF_SEEDS)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--stem", default="panel_toxicity_funnel_5seed")
    ap.add_argument("--tree", default=TREE,
                    help="Which 03 output tree to read. Default is the canonical "
                         "natural-arm ratio tree. Pass outputs_03_thresh_p75 for the legacy "
                         "metagenomic-only tree that produced the originally published panel, "
                         "or outputs_03_DoubleFilter_inference_p75 for no override at all.")
    ap.add_argument("--target-w-in", type=float, default=2.7625)
    ap.add_argument("--errorbar", choices=["sd", "sem"], default="sd",
                    help="Error-bar meaning across the 5 seeds: sd = seed-to-seed "
                         "spread (default); sem = SD/sqrt(n) uncertainty of the mean.")
    args = ap.parse_args()
    TREE = args.tree

    # One entry per seed in each list: pct[stage] = % of labeled BindCraft that is
    # toxic, nct[stage] = how many labeled BindCraft designs reach that stage.
    pct = {s: [] for s in STAGE_ORDER}
    nct = {s: [] for s in STAGE_ORDER}
    for seed in args.seeds:
        if not predictions_path(seed).exists():
            print(f"  MISSING predictions for seed {seed}; skipping.", file=sys.stderr)
            continue
        res = per_seed_pct_toxic(seed)
        for s in STAGE_ORDER:
            pct[s].append(res[s][0])
            nct[s].append(res[s][1])
    n_seeds = len(pct["all"])

    means = {s: float(np.mean(pct[s])) for s in STAGE_ORDER}
    sd = {s: float(np.std(pct[s], ddof=1)) for s in STAGE_ORDER}
    mean_n = {s: float(np.mean(nct[s])) for s in STAGE_ORDER}
    base_rate = means["all"]

    # Error-bar offsets from the mean. The low offset is capped at the mean, so the
    # left whisker stops at 0 instead of extending below it.
    half = {s: sd[s] / np.sqrt(n_seeds) if args.errorbar == "sem" else sd[s]
            for s in STAGE_ORDER}
    err = {s: (min(means[s], half[s]), half[s]) for s in STAGE_ORDER}
    err_desc = "SEM" if args.errorbar == "sem" else "SD"

    # one-sided paired Wilcoxon, H1: filtered group has lower % toxic than "all"
    p_all_pass = float(stats.wilcoxon(pct["tox_pass"], pct["all"],
                                      alternative="less", zero_method="wilcox").pvalue)
    p_all_double = float(stats.wilcoxon(pct["double"], pct["all"],
                                        alternative="less", zero_method="wilcox").pvalue)

    apply_style()
    # Design canvas; save_figure() rescales this uniformly to --target-w-in.
    fig, ax = plt.subplots(figsize=(2.5, 1.95), layout="constrained")
    # Reverse the row positions so the funnel reads downward
    ypos = np.arange(len(STAGE_ORDER))[::-1]
    vals = [means[s] for s in STAGE_ORDER]
    lo = [err[s][0] for s in STAGE_ORDER]
    hi = [err[s][1] for s in STAGE_ORDER]

    ax.barh(ypos, vals, height=0.62,
            color=[STAGE_FILL[s] for s in STAGE_ORDER],
            edgecolor=[STAGE_EDGE[s] for s in STAGE_ORDER],
            linewidth=0.6, zorder=2)
    ax.errorbar(vals, ypos, xerr=[lo, hi], fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2.5, zorder=4)

    # One point per seed, jittered vertically (fixed RNG_SEED, so renders repeat)
    # so seeds with near-equal values stay visible.
    rng = np.random.default_rng(RNG_SEED)
    for i, s in enumerate(STAGE_ORDER):
        jit = rng.uniform(-0.13, 0.13, size=len(pct[s]))
        ax.scatter(pct[s], ypos[i] + jit, s=16, color="white",
                   edgecolor="black", linewidth=0.6, zorder=5)

    x_data_max = max(max(pct[s]) for s in STAGE_ORDER)
    x_lo = x_data_max + 2.5    # inner bracket: all -> ToxFilter pass
    x_hi = x_data_max + 6.5    # outer bracket: all -> double-pass
    xlim_right = x_hi + 5.0    # headroom for the outer bracket arm + its star

    # unfiltered base-rate reference line (== length of the 'All designs' bar)
    ax.axvline(base_rate, ls="--", lw=0.8, color="#999999", zorder=1)
    ax.text(base_rate, len(STAGE_ORDER) - 0.5, f"base rate {base_rate:.0f}%",
            ha="center", va="bottom", fontsize=FS["annot"], color="#666666")

    # significance brackets: one-sided paired Wilcoxon vs "all"
    row = {s: ypos[i] for i, s in enumerate(STAGE_ORDER)}
    draw_bracket(ax, row["all"], row["tox_pass"], x_lo, 0.8, stars(p_all_pass))
    draw_bracket(ax, row["all"], row["double"],   x_hi, 0.8, stars(p_all_double))

    ax.set_yticks(ypos)
    ax.set_ylim(-0.55, len(STAGE_ORDER) - 0.05)   # headroom for the base-rate label
    # margins(x=0) as well as the limit: a later autoscale re-pads the bar bases otherwise.
    ax.set_xlim(0, xlim_right)
    ax.margins(x=0)
    # Gridlines only at the x breaks, as a horizontal bar chart draws them: a line through
    # each bar's own row would cut the bar in half.
    ggplot_panel(ax, grid="x")
    # Open the box on the two sides no bar or whisker reaches, so the significance brackets
    # drawn right of the longest bar are not boxed in by a line they overhang.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Sized from FS: text left to fall through to the rc defaults renders a point small.
    ax.set_yticklabels([STAGE_LABEL[s] for s in STAGE_ORDER], fontsize=FS["tick"])
    ax.set_xlabel("% toxic\n(labeled BindCraft)", fontsize=FS["axis"], labelpad=2.0)

    out = Path(args.output_dir) / args.stem
    size = save_figure(fig, str(out), target_w_in=args.target_w_in)
    plt.close(fig)

    print(f"[funnel] seeds={n_seeds}  errorbar={err_desc}  one-sided paired Wilcoxon vs all: "
          f"pass<all p={p_all_pass:.4g} ({stars(p_all_pass)}); "
          f"double<all p={p_all_double:.4g} ({stars(p_all_double)})")
    for s in STAGE_ORDER:
        print(f"  {s:9s} mean%tox={means[s]:6.2f}  SD={sd[s]:.2f}  "
              f"err=[-{err[s][0]:.2f},+{err[s][1]:.2f}]  "
              f"per-seed={[round(v,1) for v in pct[s]]}  mean_n={mean_n[s]:.0f}")
    print(f"  saved {out}.png at {size} in")


if __name__ == "__main__":
    main()
