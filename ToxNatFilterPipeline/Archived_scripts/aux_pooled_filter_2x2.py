"""
ToxNatFilterPipeline/aux_pooled_filter_2x2.py

Pooled 2x2 contingency analysis across all seeds for the double filter on
labeled BindCraft sequences:

                       | Actually toxic  | Actually nontoxic
Both filters pass      |       a         |       b
Filter rejects (not B) |       c         |       d

A single Fisher's exact test on this pooled table tests whether passing
the double filter (B) is associated with being nontoxic. "Reject" = all
labeled BC sequences NOT in B (region A union region C union anything else).

Outputs:
    pooled_filter_2x2_counts.csv
    pooled_filter_2x2_stats.csv
    pooled_filter_2x2_bar.png    — stacked %-toxic bars (Pass vs Reject)

Usage:
    python aux_pooled_filter_2x2.py
    python aux_pooled_filter_2x2.py --seeds 5132026 5132027 5132028 5132029 5132030
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

REPO_ROOT    = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = REPO_ROOT / "ToxNatFilterPipeline" / "outputs_0513"
sys.path.insert(0, str(REPO_ROOT))
try:
    from colors import TOXIC, NONTOXIC
except ImportError:
    TOXIC, NONTOXIC = "#FC434F", "#ADADAD"

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "seed_sensitivity_report")
    p.add_argument("--alternative", choices=["two-sided", "less", "greater"],
                   default="two-sided",
                   help="Fisher's exact alternative. 'less' tests pass-row has "
                        "fewer toxic than reject-row (one-sided in direction of "
                        "filter reducing toxicity).")
    return p.parse_args()


def predictions_path(seed: int) -> Path:
    if seed == 5132026:
        return OUTPUTS_ROOT / "0513_run/combined_inference_BC_just_AP/test_combined_all_predictions.csv"
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_DoubleFilter_inference/test_combined_all_predictions.csv"


def stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Build pooled per-seed counts ──────────────────────────────────────────
    per_seed_rows = []
    pooled = {"pass_tox": 0, "pass_nontox": 0, "reject_tox": 0, "reject_nontox": 0}

    for seed in args.seeds:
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
        passes   = nontox & nat_pass

        a = int(((passes)  & (bc["label"] == 1)).sum())  # pass & toxic
        b = int(((passes)  & (bc["label"] == 0)).sum())  # pass & nontoxic
        c = int(((~passes) & (bc["label"] == 1)).sum())  # reject & toxic
        d = int(((~passes) & (bc["label"] == 0)).sum())  # reject & nontoxic

        per_seed_rows.append({"seed": seed,
                              "pass_tox": a, "pass_nontox": b,
                              "reject_tox": c, "reject_nontox": d,
                              "pass_n": a + b, "reject_n": c + d,
                              "pass_pct_tox":   100.0 * a / (a + b) if (a + b) else np.nan,
                              "reject_pct_tox": 100.0 * c / (c + d) if (c + d) else np.nan})
        pooled["pass_tox"]     += a
        pooled["pass_nontox"]  += b
        pooled["reject_tox"]   += c
        pooled["reject_nontox"]+= d

    per_seed_df = pd.DataFrame(per_seed_rows)
    print("\nPer-seed counts:")
    print(per_seed_df.to_string(index=False))

    # ── Pooled 2x2 ────────────────────────────────────────────────────────────
    a, b = pooled["pass_tox"],   pooled["pass_nontox"]
    c, d = pooled["reject_tox"], pooled["reject_nontox"]
    table = [[a, b], [c, d]]

    pass_n,   reject_n   = a + b, c + d
    pass_pct, reject_pct = (100.0 * a / pass_n if pass_n else np.nan,
                            100.0 * c / reject_n if reject_n else np.nan)

    odds, p_two = stats.fisher_exact(table, alternative="two-sided")
    _,    p_alt = stats.fisher_exact(table, alternative=args.alternative)

    # 95% CI on odds ratio (Woolf / log-OR normal approx)
    if all(x > 0 for x in (a, b, c, d)):
        log_or = np.log((a * d) / (b * c))
        se     = np.sqrt(1/a + 1/b + 1/c + 1/d)
        or_lo, or_hi = np.exp(log_or - 1.96*se), np.exp(log_or + 1.96*se)
    else:
        or_lo, or_hi = np.nan, np.nan

    print(f"\nPooled 2x2 (rows=filter decision, cols=actual label):")
    print(f"                 toxic  nontoxic   total")
    print(f"  Pass    (B)    {a:>5}    {b:>5}   {pass_n:>5}   ({pass_pct:.2f}% toxic)")
    print(f"  Reject (A+C)   {c:>5}    {d:>5}   {reject_n:>5}   ({reject_pct:.2f}% toxic)")
    print(f"\nFisher's exact:")
    print(f"  OR = {odds:.3f}   95% CI = [{or_lo:.3f}, {or_hi:.3f}]")
    print(f"  p (two-sided)        = {p_two:.4g}  ({stars(p_two)})")
    print(f"  p ({args.alternative:<10}) = {p_alt:.4g}  ({stars(p_alt)})")

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    per_seed_csv = args.output_dir / "pooled_filter_2x2_per_seed.csv"
    per_seed_df.to_csv(per_seed_csv, index=False)
    print(f"\nSaved: {per_seed_csv}")

    counts_csv = args.output_dir / "pooled_filter_2x2_counts.csv"
    pd.DataFrame([
        {"row": "Pass (B)",        "actually_toxic": a, "actually_nontoxic": b, "n": pass_n,   "pct_toxic": pass_pct},
        {"row": "Reject (A+C)",    "actually_toxic": c, "actually_nontoxic": d, "n": reject_n, "pct_toxic": reject_pct},
    ]).to_csv(counts_csv, index=False)
    print(f"Saved: {counts_csv}")

    stats_csv = args.output_dir / "pooled_filter_2x2_stats.csv"
    pd.DataFrame([
        {"test": "fisher_exact_two_sided", "stat": odds, "p_value": p_two, "annotation": stars(p_two),
         "ci_lo": or_lo, "ci_hi": or_hi, "note": "OR = (a*d)/(b*c); 95% CI via log-OR normal approx"},
        {"test": f"fisher_exact_{args.alternative}", "stat": odds, "p_value": p_alt,
         "annotation": stars(p_alt), "ci_lo": np.nan, "ci_hi": np.nan, "note": ""},
    ]).to_csv(stats_csv, index=False)
    print(f"Saved: {stats_csv}")

    # ── Stacked-bar plot: % toxic per row ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    rows = ["Filter rejects\n(A ∪ C)", "Both filters\npass"]
    pct_tox    = [reject_pct, pass_pct]
    pct_nontox = [100 - reject_pct, 100 - pass_pct]
    ns_total   = [reject_n, pass_n]
    tox_counts    = [pooled["reject_tox"],    pooled["pass_tox"]]
    nontox_counts = [pooled["reject_nontox"], pooled["pass_nontox"]]

    xs = np.arange(len(rows))
    ax.bar(xs, pct_nontox, color=NONTOXIC, edgecolor="black", label="nontoxic", zorder=3)
    ax.bar(xs, pct_tox,    bottom=pct_nontox, color=TOXIC, edgecolor="black", label="toxic", zorder=3)

    for i, (pt, pn, n) in enumerate(zip(pct_tox, pct_nontox, ns_total)):
        ax.text(i, pn + pt/2, f"{pt:.1f}%\n(n={int(tox_counts[i])})",
                ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        ax.text(i, pn/2, f"{pn:.1f}%\n(n={int(nontox_counts[i])})",
                ha="center", va="center", fontsize=10, color="black")
        ax.text(i, 102, f"total n={n:,}", ha="center", va="bottom", fontsize=9, color="#555555")

    ax.set_xticks(xs)
    ax.set_xticklabels(rows, fontsize=11)
    ax.set_ylabel("% of labeled BindCraft sequences", fontsize=11)
    ax.set_ylim(0, 118)
    ax.set_title("Pooled across 5 seeds: filter decision vs. actual toxicity\n(labeled BindCraft only)",
                 fontsize=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), framealpha=0.95, borderaxespad=0)

    # Significance bracket between bars — show the actual p-value
    y_bar = 112
    ax.plot([0, 0, 1, 1], [y_bar - 2, y_bar, y_bar, y_bar - 2], lw=1.3, color="black")
    ax.text(0.5, y_bar + 0.5, f"p = {p_two:.3g}",
            ha="center", va="bottom", fontsize=12)

    # Fisher info under the plot (outside the axes panel)
    caption = (f"Fisher's exact test (two-sided):  "
               f"OR = {odds:.2f}  [95% CI {or_lo:.2f}, {or_hi:.2f}],  "
               f"p = {p_two:.3g}")
    fig.text(0.5, -0.02, caption, ha="center", va="top", fontsize=10)

    plt.tight_layout()
    out_png = args.output_dir / "pooled_filter_2x2_bar.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
