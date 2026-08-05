"""
ToxNatFilterPipeline/aux_perseed_filter_2x2.py

Per-seed % toxic comparison for the double filter on labeled BindCraft
sequences. For each seed, compute:

  pass_pct_tox    = 100 * (pass & toxic) / (pass total)
  reject_pct_tox  = 100 * (reject & toxic) / (reject total)

Both groups are restricted to PREDICTED-NONTOXIC labeled BindCraft sequences
(pred_tox_bcmodel == 0), split by the naturalness filter:
  "pass"   = predicted nontoxic AND metagenomic-like (natfilter_pass_strict == True)
  "reject" = predicted nontoxic BUT bindcraft-like   (natfilter_pass_strict == False)
so this isolates the NatFilter's marginal effect among ToxFilter-passers. Treat
each seed as one experimental unit. Test pass vs. reject with a ONE-SIDED paired
Wilcoxon signed-rank test whose pre-specified alternative is that the
metagenomic-like group enriches for LOWER toxicity (pass_pct_tox < reject_pct_tox),
and report the mean per-seed difference with a 95% percentile bootstrap CI.

The direction is fixed by the double filter's design purpose (it is meant to
reduce toxicity), NOT chosen to minimise p. scipy computes d = pass - reject,
so this is alternative="less".

Why not pool a single 2x2 across seeds: pooling mixes 5 different trained
models' decisions and double-counts sequences that appear in multiple
seed test sets, inflating apparent sample size.

n=5 note: the one-sided Wilcoxon signed-rank test on 5 paired observations
has a minimum achievable p-value of 1/2^5 = 0.03125, so it CAN reach p<0.05
when all 5 seeds agree in sign (unlike the two-sided test, whose floor is
2/2^5 = 0.0625 and can never be significant at n=5). The mean difference +
95% bootstrap CI remains the primary effect-size evidence; the Wilcoxon
p-value is supplementary.

Inputs:
    outputs_0513/seed_sensitivity_report_thresh/pooled_filter_2x2_per_seed.csv
    (produced by aux_pooled_filter_2x2.py). If missing, the script
    recomputes per-seed counts directly from the per-seed prediction CSVs.

Outputs:
    perseed_filter_2x2_summary.csv  — one row per seed plus mean/SD rows
    perseed_filter_2x2_stats.csv    — long-form metric/value table
    perseed_filter_2x2_paired.png   — paired dot plot with connecting lines

Usage:
    python aux_perseed_filter_2x2.py
    python aux_perseed_filter_2x2.py --seeds 5132026 5132027 5132028 5132029 5132030
    python aux_perseed_filter_2x2.py --input-csv /path/to/per_seed.csv
"""
from __future__ import annotations
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

REPO_ROOT    = Path(__file__).resolve().parent.parent
MODELS_ROOT  = Path(str(_REPO / "models/mfix0611"))
OUTPUTS_ROOT = Path(str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611"))
sys.path.insert(0, str(REPO_ROOT))
try:
    from colors import TOXIC, NONTOXIC
except ImportError:
    TOXIC, NONTOXIC = "#FC434F", "#ADADAD"

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
DEFAULT_INPUT_CSV = OUTPUTS_ROOT / "seed_sensitivity_report_thresh" / "pooled_filter_2x2_per_seed.csv"

REQUIRED_COLS = ["seed", "pass_tox", "pass_nontox", "reject_tox", "reject_nontox",
                 "pass_n", "reject_n", "pass_pct_tox", "reject_pct_tox"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV,
                   help="Per-seed counts CSV (produced by aux_pooled_filter_2x2.py). "
                        "If missing, this script recomputes from per-seed prediction CSVs.")
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "seed_sensitivity_report_thresh")
    p.add_argument("--bootstrap-n", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    return p.parse_args()


def predictions_path(seed: int) -> Path:
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_thresh_p75/test_combined_all_predictions.csv"


def stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def recompute_per_seed(seeds):
    rows = []
    for seed in seeds:
        path = predictions_path(seed)
        if not path.exists():
            print(f"  MISSING: seed={seed}: {path}", file=sys.stderr)
            continue
        df = pd.read_csv(path, usecols=["source_class", "label", "pred_tox_bcmodel", "natfilter_pass_strict"])
        bc = df[df["source_class"].astype(str).str.strip() == "bindcraft"].copy()
        bc = bc[bc["label"].notna()]
        bc["label"] = bc["label"].astype(int)
        nat_pass = bc["natfilter_pass_strict"].astype(str).str.strip().str.lower().isin(["true", "1"])
        nontox   = bc["pred_tox_bcmodel"].astype(int) == 0
        passes   = nontox & nat_pass    # RIGHT: predicted nontoxic AND metagenomic-like
        reject   = nontox & ~nat_pass   # LEFT:  predicted nontoxic BUT bindcraft-like

        a = int((passes & (bc["label"] == 1)).sum())
        b = int((passes & (bc["label"] == 0)).sum())
        c = int((reject & (bc["label"] == 1)).sum())
        d = int((reject & (bc["label"] == 0)).sum())
        rows.append({"seed": seed,
                     "pass_tox": a, "pass_nontox": b,
                     "reject_tox": c, "reject_nontox": d,
                     "pass_n": a + b, "reject_n": c + d,
                     "pass_pct_tox":   100.0 * a / (a + b) if (a + b) else np.nan,
                     "reject_pct_tox": 100.0 * c / (c + d) if (c + d) else np.nan})
    return pd.DataFrame(rows)


def build_per_seed_df(args) -> pd.DataFrame:
    if args.input_csv.exists():
        df = pd.read_csv(args.input_csv)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            print(f"  WARNING: {args.input_csv} missing columns {missing}; recomputing.", file=sys.stderr)
            df = recompute_per_seed(args.seeds)
        else:
            df = df[df["seed"].isin(args.seeds)].copy()
            if len(df) != len(args.seeds):
                print(f"  WARNING: input CSV has {len(df)} of {len(args.seeds)} requested seeds; "
                      "recomputing the rest.", file=sys.stderr)
                df = recompute_per_seed(args.seeds)
    else:
        print(f"  Input CSV not found ({args.input_csv}); recomputing from per-seed prediction CSVs.",
              file=sys.stderr)
        df = recompute_per_seed(args.seeds)
    return df.sort_values("seed").reset_index(drop=True)


def bootstrap_mean_ci(values: np.ndarray, n_resamples: int, seed: int,
                      confidence: float = 0.95) -> tuple[float, float]:
    """95% percentile bootstrap CI on the mean. Prefer scipy.stats.bootstrap;
    fall back to a manual numpy loop on older SciPy."""
    try:
        res = stats.bootstrap((values,), np.mean,
                              n_resamples=n_resamples,
                              confidence_level=confidence,
                              method="percentile",
                              random_state=seed)
        return float(res.confidence_interval.low), float(res.confidence_interval.high)
    except (AttributeError, TypeError):
        rng = np.random.default_rng(seed)
        n = len(values)
        means = np.empty(n_resamples)
        for i in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            means[i] = values[idx].mean()
        alpha = (1.0 - confidence) / 2.0
        return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_seed = build_per_seed_df(args)
    if len(per_seed) < 2:
        print("Need at least 2 seeds for paired analysis.", file=sys.stderr)
        sys.exit(1)

    per_seed["diff_pct"] = per_seed["reject_pct_tox"] - per_seed["pass_pct_tox"]

    print("\nPer-seed % toxic:")
    print(per_seed[["seed", "pass_n", "pass_pct_tox", "reject_n", "reject_pct_tox", "diff_pct"]]
          .to_string(index=False))

    pass_pct   = per_seed["pass_pct_tox"].to_numpy(dtype=float)
    reject_pct = per_seed["reject_pct_tox"].to_numpy(dtype=float)
    diff_pct   = per_seed["diff_pct"].to_numpy(dtype=float)
    n_seeds    = len(per_seed)

    mean_pass,   sd_pass   = float(np.mean(pass_pct)),   float(np.std(pass_pct, ddof=1))
    mean_reject, sd_reject = float(np.mean(reject_pct)), float(np.std(reject_pct, ddof=1))
    mean_diff,   sd_diff   = float(np.mean(diff_pct)),   float(np.std(diff_pct, ddof=1))

    # One-sided: H1 that "both filters pass" enriches for lower toxicity, i.e.
    # pass_pct_tox < reject_pct_tox. scipy computes d = pass - reject, so "less".
    wstat = stats.wilcoxon(pass_pct, reject_pct, alternative="less", zero_method="wilcox")
    w_W, w_p = float(wstat.statistic), float(wstat.pvalue)
    w_floor = 1.0 / (2 ** n_seeds)  # one-sided minimum achievable p at this n

    ci_lo, ci_hi = bootstrap_mean_ci(diff_pct, args.bootstrap_n, args.bootstrap_seed)
    sign_agree = int(np.sum(diff_pct > 0))

    print(f"\nGroup summaries (n={n_seeds} seeds, paired):")
    print(f"  Pass    % toxic: mean={mean_pass:.2f}  SD={sd_pass:.2f}")
    print(f"  Reject  % toxic: mean={mean_reject:.2f}  SD={sd_reject:.2f}")
    print(f"  Diff (Reject - Pass): mean={mean_diff:.2f}  SD={sd_diff:.2f}")
    print(f"  95% bootstrap CI on mean diff: [{ci_lo:.2f}, {ci_hi:.2f}]  "
          f"(n_resamples={args.bootstrap_n})")
    print(f"  Sign agreement (diff > 0): {sign_agree}/{n_seeds} seeds")
    print(f"  Wilcoxon signed-rank (one-sided, H1: pass < reject / enriches for lower "
          f"toxicity): W={w_W:.3f}, p={w_p:.4g}  ({stars(w_p)})")
    print(f"  Note: with n={n_seeds} paired observations, one-sided Wilcoxon p has a floor of "
          f"{w_floor:.4g} (reachable at p<0.05 when all seeds agree).")

    summary_csv = args.output_dir / "perseed_filter_2x2_summary.csv"
    summary = per_seed[["seed", "pass_n", "pass_pct_tox",
                        "reject_n", "reject_pct_tox", "diff_pct"]].copy()
    summary_aug = pd.concat([
        summary,
        pd.DataFrame([{"seed": "mean",
                       "pass_n": np.nan,   "pass_pct_tox": mean_pass,
                       "reject_n": np.nan, "reject_pct_tox": mean_reject,
                       "diff_pct": mean_diff},
                      {"seed": "sd",
                       "pass_n": np.nan,   "pass_pct_tox": sd_pass,
                       "reject_n": np.nan, "reject_pct_tox": sd_reject,
                       "diff_pct": sd_diff}])
    ], ignore_index=True)
    summary_aug.to_csv(summary_csv, index=False)
    print(f"\nSaved: {summary_csv}")

    stats_csv = args.output_dir / "perseed_filter_2x2_stats.csv"
    stats_rows = [
        {"metric": "n_seeds",                "value": n_seeds},
        {"metric": "mean_pass_pct",          "value": mean_pass},
        {"metric": "sd_pass_pct",            "value": sd_pass},
        {"metric": "mean_reject_pct",        "value": mean_reject},
        {"metric": "sd_reject_pct",          "value": sd_reject},
        {"metric": "mean_diff_pct",          "value": mean_diff},
        {"metric": "sd_diff_pct",            "value": sd_diff},
        {"metric": "bootstrap_ci_lo",        "value": ci_lo},
        {"metric": "bootstrap_ci_hi",        "value": ci_hi},
        {"metric": "bootstrap_n_resamples",  "value": args.bootstrap_n},
        {"metric": "wilcoxon_W",             "value": w_W},
        {"metric": "wilcoxon_p_one_sided",   "value": w_p},
        {"metric": "wilcoxon_alternative",   "value": "less (pass < reject; enriches for lower toxicity)"},
        {"metric": "wilcoxon_annotation",    "value": stars(w_p)},
        {"metric": "wilcoxon_p_floor_one_sided", "value": w_floor},
        {"metric": "sign_agreement_count",   "value": sign_agree},
        {"metric": "notes",
         "value": "Paired by seed. Diff = reject_pct_tox - pass_pct_tox. One-sided "
                  "Wilcoxon (pre-specified direction: both-pass enriches for lower "
                  "toxicity). Bootstrap is percentile method on per-seed differences."},
    ]
    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False)
    print(f"Saved: {stats_csv}")

    # ── Paired dot plot (style mirrors aux_venn_toxicity_per_seed.py) ────────
    group_labels = ["Predicted nontoxic,\nbut bindcraft",
                    "Predicted nontoxic and\nmetagenomic-like"]
    group_vals   = [reject_pct, pass_pct]
    group_means  = [mean_reject, mean_pass]
    group_sds    = [sd_reject, sd_pass]

    fig, ax = plt.subplots(figsize=(3.8, 5.2))
    rng = np.random.default_rng(0)
    xs = np.array([0.0, 1.0])

    y_max_data = 0.0
    for i, (vals, m, s) in enumerate(zip(group_vals, group_means, group_sds)):
        jitter = rng.uniform(-0.09, 0.09, size=len(vals))
        ax.scatter(np.full(len(vals), xs[i]) + jitter, vals,
                   color=TOXIC, edgecolor="black", s=70, zorder=3, alpha=0.85)
        ax.hlines(m, xs[i] - 0.20, xs[i] + 0.20, color="black", lw=2, zorder=4)
        ax.errorbar(xs[i], m, yerr=s, fmt="none", ecolor="black", capsize=6, lw=1.5, zorder=4)
        y_max_data = max(y_max_data, float(np.max(vals)))

    # Significance bracket (Wilcoxon)
    y_top    = max(y_max_data, 1.0)
    step     = max(y_top * 0.08, 1.5)
    y_bar    = y_top + step
    ax.plot([0, 0, 1, 1], [y_bar, y_bar + step * 0.2, y_bar + step * 0.2, y_bar],
            lw=1.2, color="black")
    ax.text(0.5, y_bar + step * 0.25, stars(w_p), ha="center", va="bottom", fontsize=16)
    ax.set_ylim(0, y_bar + step * 1.8)
    ax.set_xlim(-0.5, 1.5)

    ax.set_xticks(xs)
    ax.set_xticklabels(group_labels, fontsize=8)
    ax.set_ylabel("% toxic (labeled BindCraft)", fontsize=11)

    plt.tight_layout()
    out_png = args.output_dir / "perseed_filter_2x2_paired.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
