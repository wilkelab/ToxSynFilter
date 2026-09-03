"""
Double-filter toxicity-enrichment funnel across the 5 seed models.

Same visual format as figures/scripts/cart_doublefilter_recovery.py (bars + CI +
dashed base-rate line + n annotations, shared figure_style), but:
  - HORIZONTAL bars, rooted at x=0 on the left and growing rightward; the
    measured axis is x = % TOXIC (ground-truth, labeled BindCraft), not
    recovery rate. Stages are stacked top-to-bottom in funnel order, so the
    bars shorten as you read down;
  - three NESTED filter stages, each a subset of the previous, so % toxic
    should fall as more filters are applied (enrichment of less-toxic designs):
        1. All designs        (no filter)                  -> base rate
        2. ToxFilter pass     (pred_tox_bcmodel == 0)
        3. Double-pass        (ToxFilter pass AND natfilter_pass)
  - computed on ALL 5 seed models (5132026..5132030), each seed treated as one
    experimental unit: one value per seed, then aggregated across seeds.

Per stage: bar = mean % toxic across the 5 seeds, the 5 per-seed values overlaid
as jittered points, error bar = SD across the 5 seeds by default (seed-to-seed
spread; --errorbar sem for the uncertainty-of-the-mean alternative). A
dashed vertical line marks the unfiltered base rate (stage-1 mean). Two
brackets, drawn to the right of the bars, carry
one-sided paired Wilcoxon tests vs the unfiltered pool (H1: the filtered group
has LOWER % toxic than "all"; direction fixed by the filters' design purpose,
not chosen to minimise p): all -> ToxFilter pass, and all -> double-pass.

Data = the per-seed prediction CSVs written by 03_combined_inference.py:
    ToxNatFilterPipeline/outputs_model_training_0611/seed_{seed}/outputs_03_thresh_p75/
        test_combined_all_predictions.csv
No re-inference.

Usage:
    python panel_toxicity_funnel_5seed.py
    python panel_toxicity_funnel_5seed.py --seeds 5132026 5132027 5132028 5132029 5132030
"""
from pathlib import Path


def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and ship in the release bundle, so this
    keeps resolving correctly if the script moves between directory levels. The old
    fixed-hop form silently retargeted every path it built, with no error.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



_REPO = _find_repo_root()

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
from colors import GENERATED, NATURAL

OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_model_training_0611"
DEF_OUT = _REPO / "figures/_renders"
DEF_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]

STAGE_ORDER = ["all", "tox_pass", "double"]
STAGE_LABEL = {
    "all":      "All designs\n(no filter)",
    "tox_pass": "ToxFilter pass\n(pred. non-toxic)",
    "double":   "Double-pass\n(Tox + Nat)",
}
# Fill carries the stage: unfiltered = neutral gray, one filter = BindCraft
# salmon, both filters = metagenomic teal (mirrors panel_D's GENERATED/NATURAL).
STAGE_FILL = {"all": "#9E9E9E", "tox_pass": "#9E9E9E", "double": "#9E9E9E"}
STAGE_EDGE = {"all": "#6f6f6f", "tox_pass": "#6f6f6f", "double": "#6f6f6f"}

RNG_SEED = 0


def predictions_path(seed: int) -> Path:
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_thresh_p75/test_combined_all_predictions.csv"


def stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def draw_bracket(ax, y0, y1, x, w, text):
    """Bracket spanning rows y0..y1, drawn to the RIGHT of the bars at x, with
    arms of length w and the significance text just beyond the arm."""
    ax.plot([x, x + w, x + w, x], [y0, y0, y1, y1], lw=0.9, color="black", zorder=6)
    ax.text(x + w + 0.6, (y0 + y1) / 2, text, ha="left", va="center",
            fontsize=FS["annot"], color="black")


def per_seed_pct_toxic(seed: int):
    """Return dict stage -> (pct_toxic, n) for one seed's labeled BindCraft."""
    # pred_nat_str is read so a pre-2026-09-03 CSV -- which carries only the retired
    # metagenomic-only natfilter_pass_strict -- still resolves to the CORRECT cut here
    # rather than silently reproducing the old grouping.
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEF_SEEDS)
    ap.add_argument("--output-dir", default=str(DEF_OUT))
    ap.add_argument("--stem", default="panel_toxicity_funnel_5seed")
    # 2.7625 = 1.3 x the original 2.125 in placement width. save_figure scales the
    # canvas uniformly, and FS point sizes do NOT scale with it — so the type stays
    # 8/9 pt in the output and simply gets more room around it.
    ap.add_argument("--target-w-in", type=float, default=2.7625)
    ap.add_argument("--errorbar", choices=["sd", "sem"], default="sd",
                    help="Error-bar meaning across the 5 seeds: sd = seed-to-seed "
                         "spread (default); sem = SD/sqrt(n) uncertainty of the mean.")
    args = ap.parse_args()

    # per-seed % toxic and n at each stage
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

    # error-bar half-widths (lo, hi offsets from the mean), per --errorbar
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
    # Canvas width stays at 2.5 in so save_figure's uniform rescale to
    # --target-w-in (2.125) is the same 0.85x the vertical version used. Widening
    # the canvas instead would shrink the panel relative to the type, which is how
    # the text ends up oversized and the x-label clipped. Only the height drops:
    # three horizontal rows need less of it than three vertical bars did.
    fig, ax = plt.subplots(figsize=(2.5, 1.95), layout="constrained")
    # Reverse the row positions so STAGE_ORDER[0] ('all') sits at the TOP and the
    # funnel reads downward. Done this way rather than invert_yaxis() so every
    # later text placement stays in normal (upward-increasing) coordinates.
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

    # overlay the 5 per-seed points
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
    # Label sits ABOVE the top bar rather than below the bottom one: the bars are
    # rooted at the left, so the area under the shortest bar is occupied.
    ax.text(base_rate, len(STAGE_ORDER) - 0.5, f"base rate {base_rate:.0f}%",
            ha="center", va="bottom", fontsize=FS["annot"], color="#666666")

    # significance brackets (one-sided paired Wilcoxon vs "all"), drawn to the
    # RIGHT of the bars: inner all -> ToxFilter pass, outer all -> double-pass
    row = {s: ypos[i] for i, s in enumerate(STAGE_ORDER)}
    draw_bracket(ax, row["all"], row["tox_pass"], x_lo, 0.8, stars(p_all_pass))
    draw_bracket(ax, row["all"], row["double"],   x_hi, 0.8, stars(p_all_double))

    ax.set_yticks(ypos)
    ax.set_yticklabels([STAGE_LABEL[s] for s in STAGE_ORDER])
    ax.set_ylim(-0.55, len(STAGE_ORDER) - 0.05)   # headroom for the base-rate label
    ax.set_xlim(0, xlim_right)
    # Wrapped: the two-line stage labels push the axes right, and an x-label is
    # centred on the AXES, not the figure — a single-line version overflows the
    # canvas at this width instead of being shrunk to fit.
    ax.set_xlabel("% toxic\n(labeled BindCraft)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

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
