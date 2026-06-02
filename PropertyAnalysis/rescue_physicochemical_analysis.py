#!/usr/bin/env python3
"""
PropertyAnalysis/rescue_physicochemical_analysis.py

Compare physicochemical properties of rescue candidates vs their parent designs.

Groups:
  "rescue"  — sequences from rescue_candidates.csv that pass all three gates:
                pass_all_filters (Tier-2 structural) AND toxfilter_pass AND naturalness_pass
                Optionally further restricted to unanimous (5/5 seeds) via --unanimous
  "parent"  — original parent BindCraft designs (control sequences from metadata)

Uses _metrics_lib.compute_metrics / compare_groups / plot_top.

Outputs to outputs_rescue_physicochemical/:
  rescue_metrics.csv       — metrics for all sequences (group col = 'group')
  rescue_stats.csv         — ranked deltas (Cohen's d, AUC, FDR)
  rescue_top_metrics.png   — violin plot of top significant metrics

Usage:
  python rescue_physicochemical_analysis.py
  python rescue_physicochemical_analysis.py --unanimous --top-n 16
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _metrics_lib import METRIC_COLS, compute_metrics, compare_groups, plot_top

RESCUE_CSV = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/summary/rescue_candidates.csv")
META_CSV   = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/mpnn_variants/mpnn_variants_metadata.csv")
OUT_DIR    = HERE / "outputs_rescue_physicochemical"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rescue-csv", type=Path, default=RESCUE_CSV)
    p.add_argument("--meta-csv",   type=Path, default=META_CSV)
    p.add_argument("--out-dir",    type=Path, default=OUT_DIR)
    p.add_argument("--top-n",      type=int,  default=16,
                   help="Top N significant metrics to plot (default 16)")
    p.add_argument("--unanimous",  action="store_true",
                   help="Further restrict to sequences with 5/5 seeds on both filters")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── load rescue candidates ──────────────────────────────────────────────
    rc = pd.read_csv(args.rescue_csv, low_memory=False)
    seq_col    = "sequence" if "sequence" in rc.columns else "Sequence"
    design_col = "Design"   if "Design"   in rc.columns else "safe_name"

    # gate 1: passed Tier-2 structural filters
    mask = rc["pass_all_filters"] == True  # noqa: E712
    # gate 2+3: passed tox + nat (may be absent if 04 not re-run yet)
    if "toxfilter_pass" in rc.columns:
        mask &= rc["toxfilter_pass"] == True   # noqa: E712
    else:
        print("  WARNING: toxfilter_pass column absent — skipping tox gate")
    if "naturalness_pass" in rc.columns:
        mask &= rc["naturalness_pass"] == True  # noqa: E712
    else:
        print("  WARNING: naturalness_pass column absent — skipping nat gate")

    candidates = rc[mask].copy()
    print(f"Rescue candidates: {len(rc)} total → {len(candidates)} pass all gates")

    if args.unanimous:
        pre = len(candidates)
        candidates = candidates[
            (candidates["n_nontoxic_seeds"] == 5) & (candidates["n_natural_seeds"] == 5)
        ]
        print(f"  Unanimous (5/5 both): {len(candidates)}/{pre}")

    if candidates.empty:
        sys.exit("ERROR: no candidates after filtering.")

    candidates = candidates.rename(columns={seq_col: "sequence", design_col: "ID"})
    candidates["group"] = "rescue"

    # ── load parent (control) sequences ─────────────────────────────────────
    meta = pd.read_csv(args.meta_csv, low_memory=False)
    controls = meta[meta["is_control"] == True].copy()
    active_parents = candidates["parent_identifier"].unique() if "parent_identifier" in candidates.columns else []
    if len(active_parents):
        controls = controls[controls["parent_identifier"].isin(active_parents)]
    print(f"Parent sequences: {len(controls)} (parents: {list(controls['parent_identifier'].unique())})")

    if controls.empty:
        sys.exit("ERROR: no parent/control sequences found in metadata.")

    controls = controls.rename(columns={"seq_id": "ID"})
    controls["group"] = "parent"

    # ── combine and compute ──────────────────────────────────────────────────
    keep = ["ID", "sequence", "group", "parent_identifier"]
    df = pd.concat([
        candidates[[c for c in keep if c in candidates.columns]],
        controls[[c for c in keep if c in controls.columns]],
    ], ignore_index=True)
    print(f"\nCombined: {len(df)} sequences "
          f"({(df.group=='rescue').sum()} rescue, {(df.group=='parent').sum()} parent)")

    print("\nComputing physicochemical metrics...")
    df = compute_metrics(df, seq_col="sequence")
    df.to_csv(args.out_dir / "rescue_metrics.csv", index=False)
    print(f"Saved: {args.out_dir / 'rescue_metrics.csv'}")

    # ── compare groups ───────────────────────────────────────────────────────
    print("\nComparing rescue vs parent...")
    available = [c for c in METRIC_COLS if c in df.columns]
    stats_df = compare_groups(df, available, "group", "parent", "rescue")
    stats_df.to_csv(args.out_dir / "rescue_stats.csv", index=False)
    print(f"Saved: {args.out_dir / 'rescue_stats.csv'}")

    # ── print top deltas ─────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    label = '(unanimous)' if args.unanimous else '(all gate passers)'
    print(f"TOP METRIC DELTAS — rescue {label} vs parent, ranked by |Cohen's d|")
    print(f"{'='*68}")
    print(f"  {'metric':<32} {'parent':>8} {'rescue':>8} {'Δ':>8} {'|d|':>6} {'AUC':>6} {'FDR':>8}")
    print("  " + "-"*66)
    for _, row in stats_df.head(20).iterrows():
        sig  = "*" if row["significant"] else " "
        delta = row["mean_rescue"] - row["mean_parent"]
        print(f"  {sig}{row['metric']:<31} "
              f"{row['mean_parent']:>8.3f} {row['mean_rescue']:>8.3f} "
              f"{delta:>+8.3f} {row['abs_cohens_d']:>6.2f} "
              f"{row['auc_single_feature']:>6.3f} {row['p_fdr']:>8.4f}")
    n_sig = stats_df["significant"].sum()
    print(f"\n  {n_sig}/{len(stats_df)} metrics significant at FDR < 0.05")

    # ── plot ─────────────────────────────────────────────────────────────────
    print(f"\nPlotting top {args.top_n} significant metrics...")
    unani_label = " (5/5 unanimous)" if args.unanimous else ""
    plot_top(
        df, stats_df,
        group_col="group", group_a="parent", group_b="rescue",
        label_a="Parent (toxic)",
        label_b=f"Rescue{unani_label}",
        top_n=args.top_n,
        fname=str(args.out_dir / "rescue_top_metrics.png"),
    )
    print(f"\nDone. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
