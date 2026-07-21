"""
ToxNatFilterPipeline/aux_toxproba_vs_tox.py

Companion to aux_natproba_vs_tox.py, SAME x-axis (labeled BindCraft split by
true toxic vs nontoxic label), but the y-axis is the ToxFilter toxicity
probability instead of the NatFilter naturalness probability.

Where P(natural) was degenerate (near 0 for both classes, AUC ~0.5), the BC
ToxFilter score P(toxic) is well spread over [0, 1] and separates the classes,
so this panel is the informative contrast to the naturalness null.

y = bc_tox_score = BC ToxFilter P(toxic), the deployed positive-class
probability. Unlike NatFilter proba, this IS stored in the prediction CSVs
(predict_scores -> predict_proba[:, 1]), so we read the column directly.
Plotted on a LINEAR axis because it is not saturated (no log transform).

Statistics (rank-based):
  - Mann-Whitney U, two-sided, toxic vs nontoxic P(toxic)
  - AUROC = P(random toxic has higher P(toxic) than random nontoxic); 0.5 = no
    separation. This is the AUROC of bc_tox_score predicting the label.
Per-seed AUROC/p for all 5 seeds are written to the stats CSV.

Outputs:
    outputs_mfix0611/toxproba_vs_tox/toxproba_vs_tox_bindcraft.png
    outputs_mfix0611/toxproba_vs_tox/toxproba_vs_tox_stats.csv

Usage:
    python aux_toxproba_vs_tox.py
    python aux_toxproba_vs_tox.py --seed 5132030
    python aux_toxproba_vs_tox.py --all-seeds 5132026 5132027 5132028 5132029 5132030
"""
from __future__ import annotations
from pathlib import Path

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

_REPO = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_mfix0611"
sys.path.insert(0, str(_REPO))
try:
    from colors import TOXIC, NONTOXIC
except ImportError:
    TOXIC, NONTOXIC = "#FC434F", "#ADADAD"

DEFAULT_SEED = 5132030
DEFAULT_ALL_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Seed whose predictions drive the plotted figure.")
    p.add_argument("--all-seeds", nargs="+", type=int, default=DEFAULT_ALL_SEEDS,
                   help="Seeds included in the per-seed robustness stats CSV.")
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "toxproba_vs_tox")
    return p.parse_args()


def predictions_path(seed: int) -> Path:
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_thresh_p75/test_combined_all_predictions.csv"


def toxproba_labeled_bc(seed: int) -> pd.DataFrame:
    """Return labeled BindCraft rows with columns [label, ptox] for one seed.

    ptox = bc_tox_score = BC ToxFilter P(toxic), read straight from the
    prediction CSV (it is the deployed positive-class probability).
    """
    df = pd.read_csv(predictions_path(seed),
                     usecols=["source_class", "label", "bc_tox_score"])
    bc = df[(df["source_class"].astype(str).str.strip() == "bindcraft")
            & (df["label"].notna())].copy()
    bc["label"] = bc["label"].astype(int)
    bc = bc.rename(columns={"bc_tox_score": "ptox"})
    return bc[["label", "ptox"]].reset_index(drop=True)


def mwu_auroc(v0: np.ndarray, v1: np.ndarray) -> tuple[float, float]:
    """Two-sided MWU p and AUROC = P(toxic P(toxic) > nontoxic P(toxic))."""
    u = stats.mannwhitneyu(v1, v0, alternative="two-sided")  # toxic vs nontoxic
    y = np.r_[np.zeros(len(v0)), np.ones(len(v1))]
    auroc = roc_auc_score(y, np.r_[v0, v1])
    return float(u.pvalue), float(auroc)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── per-seed robustness stats ────────────────────────────────────────────
    rows = []
    for seed in args.all_seeds:
        if not predictions_path(seed).exists():
            print(f"  MISSING predictions for seed {seed}; skipping.", file=sys.stderr)
            continue
        d = toxproba_labeled_bc(seed)
        v0 = d.loc[d["label"] == 0, "ptox"].to_numpy()
        v1 = d.loc[d["label"] == 1, "ptox"].to_numpy()
        p, auroc = mwu_auroc(v0, v1)
        rows.append({"seed": seed, "n_nontox": len(v0), "n_tox": len(v1),
                     "median_ptox_nontox": float(np.median(v0)),
                     "median_ptox_tox": float(np.median(v1)),
                     "auroc_tox": auroc, "mwu_p_two_sided": p})
    stats_df = pd.DataFrame(rows)
    stats_csv = args.output_dir / "toxproba_vs_tox_stats.csv"
    stats_df.to_csv(stats_csv, index=False)
    print("\nPer-seed P(toxic) vs toxicity (labeled BindCraft):")
    print(stats_df.to_string(index=False))
    print(f"Saved: {stats_csv}")

    # ── figure for the chosen seed ───────────────────────────────────────────
    d = toxproba_labeled_bc(args.seed)
    v0 = d.loc[d["label"] == 0, "ptox"].to_numpy()  # nontoxic
    v1 = d.loc[d["label"] == 1, "ptox"].to_numpy()  # toxic
    p, auroc = mwu_auroc(v0, v1)
    groups = [("Nontoxic", v0, NONTOXIC), ("Toxic", v1, TOXIC)]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    rng = np.random.default_rng(0)
    xs = [0.0, 1.0]

    parts = ax.violinplot([v0, v1], positions=xs, widths=0.7,
                          showmeans=False, showextrema=False)
    for body, (_, _, col) in zip(parts["bodies"], groups):
        body.set_facecolor(col)
        body.set_edgecolor("black")
        body.set_alpha(0.35)

    for x, (_, v, col) in zip(xs, groups):
        jitter = rng.uniform(-0.10, 0.10, size=len(v))
        ax.scatter(np.full(len(v), x) + jitter, v,
                   color=col, edgecolor="black", s=16, lw=0.3,
                   alpha=0.55, zorder=3)
        med = float(np.median(v))
        ax.hlines(med, x - 0.28, x + 0.28, color="black", lw=2.2, zorder=4)

    ax.set_ylim(0.0, 1.02)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.tick_params(axis="y", labelsize=11)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"Nontoxic\n(n={len(v0)})", f"Toxic\n(n={len(v1)})"],
                       fontsize=11)
    ax.set_ylabel("BC ToxFilter P(toxic) = bc_tox_score", fontsize=11)
    ax.set_title(f"Toxicity probability vs toxicity\n"
                 f"labeled BindCraft, seed {args.seed}", fontsize=12, pad=10)

    # stats annotation inside the axes (upper-left; that region is sparse)
    ax.text(0.03, 0.97, f"MWU p = {p:.2g}\nAUROC = {auroc:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=0.8))

    caption = ("BC ToxFilter P(toxic) is well spread over [0, 1] and separates "
               "the classes (toxic shifted higher) -- the informative contrast to\n"
               "the naturalness-probability null. Robust across 5 seeds: AUROC "
               f"{stats_df['auroc_tox'].min():.3f}-"
               f"{stats_df['auroc_tox'].max():.3f} (0.5 = no separation).")
    fig.text(0.5, -0.06, caption, ha="center", va="top", fontsize=8.5, wrap=True)

    plt.tight_layout()
    out_png = args.output_dir / "toxproba_vs_tox_bindcraft.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
