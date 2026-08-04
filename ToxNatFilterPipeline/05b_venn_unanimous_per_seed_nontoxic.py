"""
ToxNatFilterPipeline/05b_venn_unanimous_per_seed_nontoxic.py

Copy of 05b_venn_unanimous_per_seed.py, focused on the mean-toxicity density comparison
with a THIRD group added:

  - "Unanimously Nontoxic"                  = predicted nontoxic by ALL seeds
                                              (toxicity filter only; the superset)
  - "Unanimous Nontoxic + Natural-like"     = double-pass by ALL seeds
                                              (nontoxic AND natural; the subset)
  - "Unanimously Toxic"                      = predicted toxic by ALL seeds

Lets you compare how the mean-predicted-toxicity distribution shifts between the toxicity-
filter-only set and the stricter double-filter subset. The original 05b (and its venns) are
left untouched; this writes a separate, non-clobbering figure.

Inputs:
  <out-dir>/predictions_per_seed.csv

Outputs:
  <out-dir>/mean_bc_score_distribution_nontoxic.png / .pdf
  <out-dir>/unanimous_nontoxic_BindCraft.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import plotnine as pln

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from colors import TOXIC, NONTOXIC, NATURAL  # noqa: E402
from figures.figure_style import apply_style  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

apply_style()

DEFAULT_DIR = REPO_ROOT / "ToxNatFilterPipeline" / "outputs_untested_BindCraft"

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]

# Group labels + palette (all colors from colors.py). NONTOXIC is 8-digit (#RRGGBBAA); strip
# the alpha byte so the gray reads as solid, matching the 6-digit TOXIC/NATURAL.
G_NONTOX = "Unanimously Nontoxic"
G_SUBSET = "Unanimous Nontoxic + Natural-like"
G_TOXIC  = "Unanimously Toxic"
GROUP_ORDER = [G_NONTOX, G_SUBSET, G_TOXIC]  # gray superset first so green subset draws on top
PALETTE = {G_NONTOX: NONTOXIC[:7], G_SUBSET: NATURAL, G_TOXIC: TOXIC}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-csv", type=Path,
                   default=DEFAULT_DIR / "predictions_per_seed.csv")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    return p.parse_args()


def to_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)

    missing = []
    for s in SEEDS:
        for col in (f"double_pass__{s}", f"pred_tox__{s}"):
            if col not in df.columns:
                missing.append(col)
    if "design_id" not in df.columns:
        missing.append("design_id")
    if missing:
        raise SystemExit(f"Missing columns in {args.input_csv}: {missing}")

    bc_score_cols = [f"bc_score__{s}" for s in SEEDS]
    df["mean_bc_score"] = df[bc_score_cols].mean(axis=1)

    pass_sets = {s: set(df.loc[to_bool(df[f"double_pass__{s}"]), "design_id"])
                 for s in SEEDS}
    toxic_sets = {s: set(df.loc[df[f"pred_tox__{s}"] == 1, "design_id"])
                  for s in SEEDS}
    nontoxic_sets = {s: set(df.loc[df[f"pred_tox__{s}"] == 0, "design_id"])
                     for s in SEEDS}

    unanimous_pass = set.intersection(*pass_sets.values())          # double-pass subset
    unanimous_toxic = set.intersection(*toxic_sets.values())
    unanimous_nontoxic = set.intersection(*nontoxic_sets.values())  # tox-filter-only superset

    print(f"Unanimous nontoxic (tox-filter only):            {len(unanimous_nontoxic)}")
    print(f"Unanimous nontoxic + natural-like (double-pass): {len(unanimous_pass)}")
    print(f"Unanimous toxic:                                 {len(unanimous_toxic)}")

    df[df["design_id"].isin(unanimous_nontoxic)].to_csv(
        args.out_dir / "unanimous_nontoxic_BindCraft.csv", index=False)

    long = pd.concat([
        df[df["design_id"].isin(unanimous_nontoxic)].assign(group=G_NONTOX)[["mean_bc_score", "group"]],
        df[df["design_id"].isin(unanimous_pass)].assign(group=G_SUBSET)[["mean_bc_score", "group"]],
        df[df["design_id"].isin(unanimous_toxic)].assign(group=G_TOXIC)[["mean_bc_score", "group"]],
    ], ignore_index=True)
    long["group"] = pd.Categorical(long["group"], categories=GROUP_ORDER, ordered=True)

    p = (pln.ggplot(long, pln.aes(x="mean_bc_score", fill="group", color="group"))
         + pln.geom_density(alpha=0.42, size=0.8)
         + pln.scale_fill_manual(values=PALETTE, limits=GROUP_ORDER)
         + pln.scale_color_manual(values=PALETTE, limits=GROUP_ORDER)
         + pln.labs(x="Mean predicted toxicity (over 5 training seeds)",
                    y="Relative density")
         + pln.theme_bw() + paper_theme()
         # Legend at bottom so the 3 entries (incl. the long middle label) don't crush the
         # panel width and cram the x-axis ticks; no legend title.
         + pln.theme(legend_title=pln.element_blank(), legend_position="bottom"))
    save_plotnine(p, args.out_dir / "mean_bc_score_distribution_nontoxic",
                  width_in=4.2, aspect=4.5 / 7, bbox_inches="tight")
    print("Saved: mean_bc_score_distribution_nontoxic.pdf / .png")


if __name__ == "__main__":
    main()
