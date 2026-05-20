"""
ToxNatFilterPipeline/aux_venn_avg_seeds.py

Computes the average ± SD of the three Venn-diagram region sizes across 5
seeds for the GSAF BindCraft holdout run, then plots a final 2-circle Venn
with "mean ± SD" labels using the same formatting as 03_combined_inference.py.

Three regions (BindCraft sequences only):
  "10" (left only)  : pred_tox_bcmodel == 0  &  NOT natfilter_pass_strict
  "11" (center)     : pred_tox_bcmodel == 0  &  natfilter_pass_strict
  "01" (right only) : pred_tox_bcmodel != 0  &  natfilter_pass_strict

Usage:
    python aux_venn_avg_seeds.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib_venn import venn2, venn2_circles

REPO_ROOT    = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = REPO_ROOT / "ToxNatFilterPipeline" / "outputs_0513"
OUT_DIR      = OUTPUTS_ROOT / "seed_sensitivity_report"

sys.path.insert(0, str(REPO_ROOT))
from colors import NATURAL, NONTOXIC  # noqa: E402

DEFAULT_SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]


def predictions_path(seed: int) -> Path:
    if seed == 5132026:
        return OUTPUTS_ROOT / "0513_run/combined_inference_BC_just_AP/test_combined_all_predictions.csv"
    return OUTPUTS_ROOT / f"seed_{seed}/outputs_03_DoubleFilter_inference/test_combined_all_predictions.csv"


def venn_counts(df: pd.DataFrame) -> dict[str, int]:
    """Return n_nontox, n_natural, n_both for BindCraft sequences."""
    bc = df[df["source_class"].astype(str).str.strip() == "bindcraft"].copy()
    nontox  = bc["pred_tox_bcmodel"].astype(int) == 0
    natural = bc["natfilter_pass_strict"].astype(str).str.strip().str.lower().isin(["true", "1"])
    return {
        "n_nontox":  int(nontox.sum()),
        "n_natural": int(natural.sum()),
        "n_both":    int((nontox & natural).sum()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in DEFAULT_SEEDS:
        path = predictions_path(seed)
        if not path.exists():
            print(f"  MISSING seed={seed}: {path}", file=sys.stderr)
            continue
        df = pd.read_csv(path, usecols=["source_class", "pred_tox_bcmodel", "natfilter_pass_strict"])
        counts = venn_counts(df)
        counts["seed"] = seed
        rows.append(counts)
        print(f"  seed {seed}: nontox={counts['n_nontox']}, natural={counts['n_natural']}, both={counts['n_both']}")

    if not rows:
        sys.exit("No seed data found.")

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(OUT_DIR / "venn_avg_seeds_counts.csv", index=False)
    print(f"\nSaved: {OUT_DIR / 'venn_avg_seeds_counts.csv'}")

    # Compute per-seed region sizes directly, then average
    stats_df["n_nontox_only"]  = stats_df["n_nontox"]  - stats_df["n_both"]
    stats_df["n_natural_only"] = stats_df["n_natural"] - stats_df["n_both"]

    def ms(col: str) -> tuple[float, float]:
        return stats_df[col].mean(), stats_df[col].std(ddof=1)

    m_nontox_only,  sd_nontox_only  = ms("n_nontox_only")
    m_natural_only, sd_natural_only = ms("n_natural_only")
    m_both,         sd_both         = ms("n_both")

    print(f"\n  nontox-only : {m_nontox_only:.1f} ± {sd_nontox_only:.1f}")
    print(f"  natural-only: {m_natural_only:.1f} ± {sd_natural_only:.1f}")
    print(f"  both        : {m_both:.1f} ± {sd_both:.1f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    v = venn2(
        subsets=(1, 1, 1),
        set_labels=("Predicted non-toxic", "Predicted metagenomic-like"),
        set_colors=(NONTOXIC, NATURAL),
        alpha=0.55,
        ax=ax,
    )
    venn2_circles(subsets=(1, 1, 1), linewidth=1.0, color="#888888", ax=ax)

    labels = {
        "10": f"{m_nontox_only:.0f} ± {sd_nontox_only:.0f}",
        "01": f"{m_natural_only:.0f} ± {sd_natural_only:.0f}",
        "11": f"{m_both:.0f} ± {sd_both:.0f}",
    }
    for patch_id, text in labels.items():
        lbl = v.get_label_by_id(patch_id)
        if lbl is not None:
            lbl.set_text(text)
            lbl.set_fontsize(14)
            lbl.set_fontweight("bold")

    n_seeds = len(rows)
    ax.set_title(
        f"Double-filter regions — BindCraft holdout\n"
        f"mean ± SD across {n_seeds} seeds (GSAF)",
        fontsize=12, pad=10,
    )
    plt.tight_layout()
    out_png = OUT_DIR / "venn_avg_seeds.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
