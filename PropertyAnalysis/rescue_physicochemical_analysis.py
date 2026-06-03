#!/usr/bin/env python3
"""
PropertyAnalysis/rescue_physicochemical_analysis.py

Paired physicochemical comparison: each rescue candidate vs its own parent.

For each metric, computes the per-sequence delta (rescue - parent), then
reports mean delta ± std across all rescue sequences, sorted by |mean delta|.
No statistical test needed — n_parent=1, so paired delta is the right framing.

Also produces:
  - a bar chart of the top N metrics by |mean delta|
  - rescue_metrics.csv with all per-sequence metric values
  - rescue_deltas.csv with per-metric summary (mean_delta, std_delta, min, max)

Usage:
  python rescue_physicochemical_analysis.py
  python rescue_physicochemical_analysis.py --unanimous --top-n 20
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _metrics_lib import METRIC_COLS, compute_metrics

RESCUE_CSV = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/summary/rescue_candidates.csv")
META_CSV   = Path("/stor/home/dhc837/ToxFilter_data/bindcraft_rescue/mpnn_variants/mpnn_variants_metadata.csv")
OUT_DIR    = HERE / "outputs_rescue_physicochemical"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rescue-csv", type=Path, default=RESCUE_CSV)
    p.add_argument("--meta-csv",   type=Path, default=META_CSV)
    p.add_argument("--out-dir",    type=Path, default=OUT_DIR)
    p.add_argument("--top-n",      type=int,  default=20,
                   help="Top N metrics to plot by |mean delta| (default 20)")
    p.add_argument("--unanimous",  action="store_true",
                   help="Restrict to 5/5 seeds on both tox and nat filters")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── load rescue candidates ──────────────────────────────────────────────
    rc = pd.read_csv(args.rescue_csv, low_memory=False)
    seq_col    = "sequence" if "sequence" in rc.columns else "Sequence"
    design_col = "Design"   if "Design"   in rc.columns else "safe_name"

    mask = rc["pass_all_filters"] == True  # noqa: E712
    if "toxfilter_pass" in rc.columns:
        mask &= rc["toxfilter_pass"] == True   # noqa: E712
    else:
        print("  WARNING: toxfilter_pass absent — skipping tox gate")
    if "naturalness_pass" in rc.columns:
        mask &= rc["naturalness_pass"] == True  # noqa: E712
    else:
        print("  WARNING: naturalness_pass absent — skipping nat gate")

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

    # ── load parent (control) sequences ────────────────────────────────────
    meta = pd.read_csv(args.meta_csv, low_memory=False)
    controls = meta[meta["is_control"] == True].copy()
    active_parents = candidates["parent_identifier"].unique()
    controls = controls[controls["parent_identifier"].isin(active_parents)]
    print(f"Parent sequences: {len(controls)} (parents: {sorted(controls['parent_identifier'].unique())})")

    if controls.empty:
        sys.exit("ERROR: no parent/control sequences found in metadata.")

    # ── compute metrics on rescue + parents separately ──────────────────────
    print("\nComputing metrics for rescue candidates...")
    rescue_df = compute_metrics(
        candidates[["ID", "sequence", "parent_identifier"]].copy(),
        seq_col="sequence"
    )

    print("\nComputing metrics for parents...")
    parent_input = controls[["seq_id", "sequence", "parent_identifier"]].copy()
    parent_input = parent_input.rename(columns={"seq_id": "ID"})
    parent_df = compute_metrics(parent_input, seq_col="sequence")

    # build parent lookup: parent_identifier → metric values
    parent_metrics = parent_df.set_index("parent_identifier")

    # ── compute paired deltas ───────────────────────────────────────────────
    available = [c for c in METRIC_COLS if c in rescue_df.columns and c in parent_df.columns]

    delta_rows = []
    for _, row in rescue_df.iterrows():
        pid = row["parent_identifier"]
        if pid not in parent_metrics.index:
            continue
        parent_row = parent_metrics.loc[pid]
        d = {"ID": row["ID"], "parent_identifier": pid}
        for m in available:
            d[f"delta_{m}"] = row[m] - parent_row[m]
            d[f"rescue_{m}"] = row[m]
            d[f"parent_{m}"] = parent_row[m]
        delta_rows.append(d)

    delta_df = pd.DataFrame(delta_rows)
    print(f"\nPaired deltas computed for {len(delta_df)} rescue sequences")

    # ── summary: z-score of parent within rescue distribution ──────────────
    # z = (rescue_mean - parent_value) / rescue_std
    # Answers: how many SDs is the parent from the rescue cloud?
    # Scale-free: comparable across all metrics regardless of units.
    summary_rows = []
    for m in available:
        col = f"delta_{m}"
        if col not in delta_df.columns:
            continue
        rescue_vals = rescue_df[m].dropna()
        parent_val  = parent_df[m].dropna().iloc[0] if len(parent_df) == 1 else parent_df[m].mean()
        r_mean = rescue_vals.mean()
        r_std  = rescue_vals.std()
        z = (r_mean - parent_val) / r_std if r_std > 1e-9 else 0.0
        summary_rows.append({
            "metric":        m,
            "parent_value":  round(parent_val, 4),
            "rescue_mean":   round(r_mean, 4),
            "rescue_std":    round(r_std, 4),
            "mean_delta":    round(r_mean - parent_val, 4),
            "z_score":       round(z, 3),
            "abs_z_score":   abs(z),
        })

    summary = pd.DataFrame(summary_rows).sort_values("abs_z_score", ascending=False).reset_index(drop=True)

    # ── save outputs ────────────────────────────────────────────────────────
    all_metrics = pd.concat([
        rescue_df.assign(group="rescue"),
        parent_df.assign(group="parent"),
    ], ignore_index=True)
    all_metrics.to_csv(args.out_dir / "rescue_metrics.csv", index=False)
    delta_df.to_csv(args.out_dir / "rescue_paired_deltas.csv", index=False)
    summary.drop(columns="abs_z_score").to_csv(args.out_dir / "rescue_deltas.csv", index=False)
    print(f"Saved: {args.out_dir}/rescue_metrics.csv")
    print(f"Saved: {args.out_dir}/rescue_paired_deltas.csv")
    print(f"Saved: {args.out_dir}/rescue_deltas.csv")

    # ── print top deltas ────────────────────────────────────────────────────
    label = "(unanimous)" if args.unanimous else "(all gate passers)"
    n_rescue = len(delta_df)
    print(f"\n{'='*72}")
    print(f"TOP METRICS BY Z-SCORE — rescue {label} vs parent  (n={n_rescue})")
    print(f"z = (rescue_mean - parent) / rescue_std  |  |z|>2 = parent is outlier")
    print(f"{'='*72}")
    print(f"  {'metric':<32} {'parent':>8} {'resc_mean':>9} {'resc_std':>9} {'mean Δ':>8} {'z':>7}")
    print("  " + "-"*70)
    for _, row in summary.head(args.top_n).iterrows():
        print(f"  {row['metric']:<32} {row['parent_value']:>8.3f} {row['rescue_mean']:>9.3f} "
              f"{row['rescue_std']:>9.3f} {row['mean_delta']:>+8.3f} {row['z_score']:>+7.2f}")

    # ── bar chart of top N metrics ──────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        top = summary.head(args.top_n).copy()
        top = top.sort_values("z_score")  # ascending for horizontal bar
        colors = ["#dc2626" if z > 0 else "#2563eb" for z in top["z_score"]]
        fig, ax = plt.subplots(figsize=(9, max(4, args.top_n * 0.38)))
        bars = ax.barh(top["metric"], top["z_score"], color=colors, alpha=0.85)
        ax.axvline(0,  color="#555", linewidth=0.8, linestyle="--")
        ax.axvline( 2, color="#dc2626", linewidth=0.6, linestyle=":", alpha=0.5)
        ax.axvline(-2, color="#2563eb", linewidth=0.6, linestyle=":", alpha=0.5)
        ax.set_xlabel("Z-score  (rescue_mean − parent) / rescue_std", fontsize=10)
        ax.set_title(f"Physicochemical z-scores: rescue {label} vs parent\n"
                     f"(n={n_rescue} rescue, ranked by |z|, dotted lines = ±2 SD, red=higher, blue=lower)",
                     fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        out_fig = args.out_dir / "rescue_top_deltas.png"
        plt.savefig(out_fig, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_fig}")
    except Exception as e:
        print(f"  [warn] plot failed: {e}")

    print(f"\nDone. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
