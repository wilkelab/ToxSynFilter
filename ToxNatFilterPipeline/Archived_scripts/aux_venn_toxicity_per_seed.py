"""
ToxNatFilterPipeline/aux_venn_toxicity_per_seed.py

Per-seed %toxic in each of the three Venn regions from 03_combined_inference
(labeled BindCraft sequences only):
    A: Nontoxic, not metagenomic-like   (pred_tox_bcmodel==0 & ~natfilter_pass_strict)
    B: Both filters pass                (pred_tox_bcmodel==0 &  natfilter_pass_strict)
    C: Metagenomic-like, not nontoxic   (pred_tox_bcmodel!=0 &  natfilter_pass_strict)

For each seed, %toxic = 100 * n_toxic / n_labeled within the region.
Seeds whose region has zero labeled BC are dropped from that region only
(they contribute nothing to the mean / ANOVA / Tukey HSD for that group).

Outputs a jittered dot plot with mean +/- SD and pairwise Tukey HSD significance
annotations.

Usage:
    python aux_venn_toxicity_per_seed.py
    python aux_venn_toxicity_per_seed.py --seeds 5132026 5132027 5132028 5132029 5132030
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

REPO_ROOT    = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = REPO_ROOT / "ToxNatFilterPipeline" / "outputs_0513"
sys.path.insert(0, str(REPO_ROOT))
try:
    from colors import TOXIC, NONTOXIC  # noqa: F401
except ImportError:
    TOXIC = "#FC434F"

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
REGIONS = [
    ("A", "Nontoxic\nnot metagenomic-like"),
    ("B", "Both filters\npass"),
    ("C", "Metagenomic-like\nnot nontoxic"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "seed_sensitivity_report")
    p.add_argument("--drop-regions", nargs="+", default=[],
                   help="Region keys to drop (A, B, or C). e.g. --drop-regions C")
    p.add_argument("--suffix", default="",
                   help="Suffix appended to output filenames (e.g. '_noC').")
    p.add_argument("--annot-test", choices=["tukey", "fisher"], default="tukey",
                   help="Which test's p-values to draw on the plot bars. "
                        "'tukey' = per-seed ANOVA + Tukey HSD (default). "
                        "'fisher' = pooled-across-seeds Fisher's exact on counts.")
    return p.parse_args()


def predictions_path(seed: int) -> Path:
    if seed == 5132026:
        return OUTPUTS_ROOT / "0513_run/combined_inference_BC_just_AP/test_combined_all_predictions.csv"
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_DoubleFilter_inference/test_combined_all_predictions.csv"


def venn_counts(df: pd.DataFrame) -> dict:
    bc = df[df["source_class"].astype(str).str.strip() == "bindcraft"].copy()
    bc = bc[bc["label"].notna()]
    bc["label"] = bc["label"].astype(int)
    nat_pass = bc["natfilter_pass_strict"].astype(str).str.strip().str.lower().isin(["true", "1"])
    nontox   = bc["pred_tox_bcmodel"].astype(int) == 0

    masks = {
        "A": nontox  & ~nat_pass,
        "B": nontox  &  nat_pass,
        "C": ~nontox &  nat_pass,
    }
    out = {}
    for key, mask in masks.items():
        sub = bc[mask]
        n_total = len(sub)
        n_tox   = int((sub["label"] == 1).sum())
        out[key] = (n_total, n_tox)
    return out


def stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    drop_set = {r.upper() for r in args.drop_regions}
    active_regions = [(k, lbl) for k, lbl in REGIONS if k not in drop_set]
    if not active_regions:
        sys.exit("All regions dropped — nothing to plot.")

    rows = []
    for seed in args.seeds:
        path = predictions_path(seed)
        if not path.exists():
            print(f"  MISSING: seed={seed}: {path}", file=sys.stderr)
            continue
        df = pd.read_csv(path, usecols=["source_class", "label", "pred_tox_bcmodel", "natfilter_pass_strict"])
        counts = venn_counts(df)
        for key, _label in active_regions:
            n_labeled, n_tox = counts[key]
            pct = (100.0 * n_tox / n_labeled) if n_labeled > 0 else np.nan
            rows.append({
                "seed": seed,
                "region_key": key,
                "region": _label.replace("\n", " "),
                "n_labeled": n_labeled,
                "n_toxic": n_tox,
                "pct_toxic": pct,
            })

    per_seed = pd.DataFrame(rows)
    per_seed_csv = args.output_dir / f"venn_toxicity_per_seed{args.suffix}.csv"
    per_seed.to_csv(per_seed_csv, index=False)
    print(f"Saved: {per_seed_csv}")

    # ANOVA + Tukey on rows with n_labeled > 0 (drop NaN %toxic)
    valid = per_seed.dropna(subset=["pct_toxic"]).copy()
    groups = {k: valid.loc[valid["region_key"] == k, "pct_toxic"].to_numpy()
              for k, _ in active_regions}

    stats_rows = []
    populated_keys = [k for k, _ in active_regions if groups[k].size >= 2]
    if len(populated_keys) >= 2:
        f_stat, p_anova = stats.f_oneway(*[groups[k] for k in populated_keys])
    else:
        f_stat, p_anova = np.nan, np.nan
    stats_rows.append({"test": "one_way_anova",
                       "groups": ",".join(populated_keys),
                       "stat": f_stat, "p_value": p_anova, "annotation": stars(p_anova) if not np.isnan(p_anova) else "n/a"})

    tukey_pairs = {}
    if len(populated_keys) >= 2:
        long_df = pd.concat([
            pd.DataFrame({"value": groups[k], "group": k}) for k in populated_keys
        ], ignore_index=True)
        if long_df["group"].nunique() >= 2 and len(long_df) >= 3:
            try:
                tk = pairwise_tukeyhsd(long_df["value"], long_df["group"])
                summary = tk.summary().data
                header = summary[0]
                for row in summary[1:]:
                    rec = dict(zip(header, row))
                    g1, g2 = rec["group1"], rec["group2"]
                    p_adj = float(rec["p-adj"])
                    tukey_pairs[(g1, g2)] = p_adj
                    stats_rows.append({"test": "tukey_hsd",
                                       "groups": f"{g1} vs {g2}",
                                       "stat": float(rec["meandiff"]),
                                       "p_value": p_adj,
                                       "annotation": stars(p_adj)})
            except Exception as e:
                print(f"Tukey HSD failed: {e}", file=sys.stderr)

    # ── Pooled Fisher's exact across seeds (A vs B, A vs C, B vs C) ─────────
    pooled = (per_seed.dropna(subset=["pct_toxic"])
                      .groupby("region_key")[["n_labeled", "n_toxic"]].sum())
    pooled["n_nontoxic"] = pooled["n_labeled"] - pooled["n_toxic"]
    pooled["pct_toxic_pooled"] = 100.0 * pooled["n_toxic"] / pooled["n_labeled"]
    print("\nPooled across seeds:")
    print(pooled[["n_labeled", "n_toxic", "pct_toxic_pooled"]].to_string())

    from itertools import combinations
    fisher_pairs = {}
    for k in pooled.index:
        stats_rows.append({"test": "pooled_pct",
                           "groups": k,
                           "stat": float(pooled.loc[k, "pct_toxic_pooled"]),
                           "p_value": np.nan,
                           "annotation": f"n_tox={int(pooled.loc[k,'n_toxic'])}/{int(pooled.loc[k,'n_labeled'])}"})
    for g1, g2 in combinations(pooled.index, 2):
        table = [[int(pooled.loc[g1, "n_toxic"]), int(pooled.loc[g1, "n_nontoxic"])],
                 [int(pooled.loc[g2, "n_toxic"]), int(pooled.loc[g2, "n_nontoxic"])]]
        odds, p_fisher = stats.fisher_exact(table, alternative="two-sided")
        fisher_pairs[(g1, g2)] = p_fisher
        stats_rows.append({"test": "fisher_exact_pooled",
                           "groups": f"{g1} vs {g2}",
                           "stat": odds,
                           "p_value": p_fisher,
                           "annotation": stars(p_fisher)})
        print(f"Fisher pooled {g1} vs {g2}: OR={odds:.3f}, p={p_fisher:.4g} -> {stars(p_fisher)}")

    stats_csv = args.output_dir / f"venn_toxicity_per_seed_stats{args.suffix}.csv"
    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False)
    print(f"Saved: {stats_csv}")
    print(f"ANOVA: F={f_stat:.3f}, p={p_anova:.4g} -> {stars(p_anova) if not np.isnan(p_anova) else 'n/a'}")
    for (g1, g2), p_adj in tukey_pairs.items():
        print(f"Tukey {g1} vs {g2}: p_adj={p_adj:.4g} -> {stars(p_adj)}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig_w = max(4.0, 2.2 * len(active_regions) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, 5.5))
    rng = np.random.default_rng(0)
    xs = np.arange(len(active_regions))
    region_keys  = [k for k, _ in active_regions]
    region_lbls  = [lbl for _, lbl in active_regions]

    y_max_data = 0.0
    for i, key in enumerate(region_keys):
        vals = groups[key]
        if vals.size == 0:
            ax.text(i, 1.0, "no labeled\nsequences", ha="center", va="bottom",
                    color="#888888", fontsize=9)
            continue
        jitter = rng.uniform(-0.12, 0.12, size=vals.size)
        ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                   color=TOXIC, edgecolor="black", s=70, zorder=3, alpha=0.85)
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        ax.hlines(m, i - 0.25, i + 0.25, color="black", lw=2, zorder=4)
        ax.errorbar(i, m, yerr=s, fmt="none", ecolor="black", capsize=6, lw=1.5, zorder=4)
        y_max_data = max(y_max_data, float(np.max(vals)))

    ax.set_xticks(xs)
    ax.set_xticklabels(region_lbls, fontsize=10)
    ax.set_ylabel("% toxic (labeled BindCraft)", fontsize=11)
    n_regions = len(active_regions)
    title = f"Per-seed % toxic by Venn region (n={len(args.seeds)} seeds)"
    ax.set_title(title, fontsize=12)

    # Significance bars: choose Tukey (per-seed) or pooled Fisher's exact
    plot_pairs = fisher_pairs if args.annot_test == "fisher" else tukey_pairs
    bar_label  = "Fisher's exact (pooled)" if args.annot_test == "fisher" else "Tukey HSD"
    if plot_pairs:
        pair_order = sorted(plot_pairs.keys(), key=lambda p: abs(region_keys.index(p[0]) - region_keys.index(p[1])))
        y_top  = max(y_max_data, 1.0)
        step   = max(y_top * 0.08, 1.5)
        y_cursor = y_top + step
        for (g1, g2) in pair_order:
            if g1 not in region_keys or g2 not in region_keys:
                continue
            x1, x2 = region_keys.index(g1), region_keys.index(g2)
            x1, x2 = sorted([x1, x2])
            p_adj  = plot_pairs[(g1, g2)]
            ann    = stars(p_adj)
            ax.plot([x1, x1, x2, x2], [y_cursor, y_cursor + step*0.2, y_cursor + step*0.2, y_cursor],
                    lw=1.2, color="black")
            ax.text((x1 + x2) / 2, y_cursor + step*0.25, ann,
                    ha="center", va="bottom", fontsize=12)
            y_cursor += step
        ax.set_ylim(0, y_cursor + step)
    else:
        ax.set_ylim(0, max(y_max_data * 1.15, 1.0))

    # Corner annotation
    corner_lines = [f"bars: {bar_label}"]
    if args.annot_test == "fisher" and fisher_pairs:
        for (g1, g2), p_f in fisher_pairs.items():
            corner_lines.append(f"{g1} vs {g2}: p={p_f:.3g} ({stars(p_f)})")
    elif not np.isnan(p_anova):
        corner_lines.append(f"ANOVA: F={f_stat:.2f}, p={p_anova:.3g} ({stars(p_anova)})")
    ax.text(0.02, 0.98, "\n".join(corner_lines),
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.3"))

    plt.tight_layout()
    out_png = args.output_dir / f"venn_toxicity_per_seed{args.suffix}.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
