"""
ToxNatFilterPipeline/aux_natproba_vs_tox.py

Relationship between NatFilter naturalness probability and toxicity label
on labeled BindCraft sequences.

Motivation: quartile-dividing P(bindcraft) failed because NatFilter classifies
~99% of BindCraft designs as BindCraft, so P(natural) = 1 - P(bindcraft)
saturates near 0 and the quartiles degenerate. Instead of binning the saturated
axis, this plots the full distribution of P(natural) split by toxic vs nontoxic
as a violin + jittered strip, on a log10 y-axis so the near-0 mass is visible.

NatFilter is 3-class [bindcraft, metagenomic, uniref]; it does NOT store a
probability in the prediction CSVs (only the argmax class). We recompute
predict_proba from the seed's natfilter_pca20.pkl on the 960-dim embeddings
that ARE stored in the prediction CSV, then take P(natural) = 1 - P(bindcraft).

Statistics (rank-based, so unaffected by the log transform):
  - Mann-Whitney U, two-sided, nontoxic vs toxic P(natural)
  - AUC = U / (n0 * n1) = P(random nontoxic has higher P(natural) than random
    toxic); 0.5 = no relationship. Equivalent to AUROC of using P(natural) to
    rank toxicity.
Per-seed AUC/p for all 5 seeds are written to the stats CSV for robustness.

Outputs:
    outputs_mfix0611/natproba_vs_tox/natproba_vs_tox_bindcraft.png
    outputs_mfix0611/natproba_vs_tox/natproba_vs_tox_stats.csv

Usage:
    python aux_natproba_vs_tox.py
    python aux_natproba_vs_tox.py --seed 5132030
    python aux_natproba_vs_tox.py --all-seeds 5132026 5132027 5132028 5132029 5132030
"""
from __future__ import annotations
from pathlib import Path

import argparse
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

_REPO = Path(__file__).resolve().parents[1]
MODELS_ROOT = _REPO / "models/mfix0611"
OUTPUTS_ROOT = _REPO / "ToxNatFilterPipeline/outputs_mfix0611"
sys.path.insert(0, str(_REPO))
try:
    from colors import TOXIC, NONTOXIC
except ImportError:
    TOXIC, NONTOXIC = "#FC434F", "#ADADAD"

DEFAULT_SEED = 5132030
DEFAULT_ALL_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
FEATURE_COLS = [f"column_{i}" for i in range(960)]
FLOOR = 1e-7  # display floor for log axis; min nonzero P(nat) observed ~1.7e-7


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Seed whose model + predictions drive the plotted figure.")
    p.add_argument("--all-seeds", nargs="+", type=int, default=DEFAULT_ALL_SEEDS,
                   help="Seeds included in the per-seed robustness stats CSV.")
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUTS_ROOT / "natproba_vs_tox")
    return p.parse_args()


def predictions_path(seed: int) -> Path:
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_thresh_p75/test_combined_all_predictions.csv"


def natfilter_path(seed: int) -> Path:
    return MODELS_ROOT / f"seed_{seed}/natfilter_pca20.pkl"


def p_natural_labeled_bc(seed: int) -> pd.DataFrame:
    """Return labeled BindCraft rows with columns [label, pnat] for one seed.

    pnat = P(natural) = 1 - P(bindcraft), recomputed from the seed's NatFilter
    bundle on the embeddings stored in that seed's prediction CSV.
    """
    bundle = pickle.load(open(natfilter_path(seed), "rb"))
    clf, pca, bc_idx = bundle["clf"], bundle["pca"], bundle["bc_idx"]

    df = pd.read_csv(predictions_path(seed),
                     usecols=FEATURE_COLS + ["source_class", "label"])
    bc = df[(df["source_class"].astype(str).str.strip() == "bindcraft")
            & (df["label"].notna())].copy()
    bc["label"] = bc["label"].astype(int)

    X = pca.transform(bc[FEATURE_COLS].to_numpy())
    proba = clf.predict_proba(X)
    bc["pnat"] = 1.0 - proba[:, bc_idx]
    return bc[["label", "pnat"]].reset_index(drop=True)


def mwu_auc(v0: np.ndarray, v1: np.ndarray) -> tuple[float, float]:
    """Two-sided MWU p and AUC = P(nontoxic P(nat) > toxic P(nat))."""
    u = stats.mannwhitneyu(v0, v1, alternative="two-sided")
    return float(u.pvalue), float(u.statistic / (len(v0) * len(v1)))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── per-seed robustness stats ────────────────────────────────────────────
    rows = []
    for seed in args.all_seeds:
        if not predictions_path(seed).exists() or not natfilter_path(seed).exists():
            print(f"  MISSING inputs for seed {seed}; skipping.", file=sys.stderr)
            continue
        d = p_natural_labeled_bc(seed)
        v0 = d.loc[d["label"] == 0, "pnat"].to_numpy()
        v1 = d.loc[d["label"] == 1, "pnat"].to_numpy()
        p, auc = mwu_auc(v0, v1)
        rows.append({"seed": seed, "n_nontox": len(v0), "n_tox": len(v1),
                     "median_pnat_nontox": float(np.median(v0)),
                     "median_pnat_tox": float(np.median(v1)),
                     "auc_nontox_gt_tox": auc, "mwu_p_two_sided": p})
    stats_df = pd.DataFrame(rows)
    stats_csv = args.output_dir / "natproba_vs_tox_stats.csv"
    stats_df.to_csv(stats_csv, index=False)
    print("\nPer-seed P(natural) vs toxicity (labeled BindCraft):")
    print(stats_df.to_string(index=False))
    print(f"Saved: {stats_csv}")

    # ── figure for the chosen seed ───────────────────────────────────────────
    d = p_natural_labeled_bc(args.seed)
    v0 = d.loc[d["label"] == 0, "pnat"].to_numpy()  # nontoxic
    v1 = d.loc[d["label"] == 1, "pnat"].to_numpy()  # toxic
    p, auc = mwu_auc(v0, v1)

    # log10 space so the near-0 mass is visible; stats are rank-based (unaffected)
    log0 = np.log10(np.clip(v0, FLOOR, None))
    log1 = np.log10(np.clip(v1, FLOOR, None))
    groups = [("Nontoxic", log0, v0, NONTOXIC), ("Toxic", log1, v1, TOXIC)]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    rng = np.random.default_rng(0)
    xs = [0.0, 1.0]

    parts = ax.violinplot([log0, log1], positions=xs, widths=0.7,
                          showmeans=False, showextrema=False)
    for body, (_, _, _, col) in zip(parts["bodies"], groups):
        body.set_facecolor(col)
        body.set_edgecolor("black")
        body.set_alpha(0.35)

    for x, (_, logv, _, col) in zip(xs, groups):
        jitter = rng.uniform(-0.10, 0.10, size=len(logv))
        ax.scatter(np.full(len(logv), x) + jitter, logv,
                   color=col, edgecolor="black", s=16, lw=0.3,
                   alpha=0.55, zorder=3)
        med = float(np.median(logv))
        ax.hlines(med, x - 0.28, x + 0.28, color="black", lw=2.2, zorder=4)

    # log10 tick labels as powers of ten
    lo = int(np.floor(np.log10(FLOOR)))
    ax.set_ylim(lo - 0.4, 0.4)
    ticks = list(range(lo, 1))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"$10^{{{t}}}$" for t in ticks], fontsize=11)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"Nontoxic\n(n={len(v0)})", f"Toxic\n(n={len(v1)})"],
                       fontsize=11)
    ax.set_ylabel("NatFilter P(natural) = 1 - P(bindcraft)", fontsize=11)
    ax.set_title(f"Naturalness probability vs toxicity\n"
                 f"labeled BindCraft, seed {args.seed}", fontsize=12, pad=10)

    # stats annotation inside the axes (upper-left; that region is sparse)
    ax.text(0.03, 0.97, f"MWU p = {p:.2g}\nAUC = {auc:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=0.8))

    caption = ("P(natural) saturates near 0 for both classes (NatFilter classes "
               "~99% of BindCraft as BindCraft), so it is uninformative about "
               "toxicity.\nRobust across 5 seeds: AUC "
               f"{stats_df['auc_nontox_gt_tox'].min():.3f}-"
               f"{stats_df['auc_nontox_gt_tox'].max():.3f} (0.5 = no relationship). "
               "Values floored at 1e-7 for display.")
    fig.text(0.5, -0.06, caption, ha="center", va="top", fontsize=8.5, wrap=True)

    plt.tight_layout()
    out_png = args.output_dir / "natproba_vs_tox_bindcraft.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
