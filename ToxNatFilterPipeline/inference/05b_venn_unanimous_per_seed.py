"""
ToxNatFilterPipeline/inference/05b_venn_unanimous_per_seed.py
Follow up to: 05_predict_general_DF_inference_multiseed.py


Builds 5-set Venn diagrams of per-seed agreement for untested BindCraft
double-filter predictions, and (re)writes the two unanimous CSVs.

Inputs:
  outputs/untested_BindCraft/predictions_per_seed.csv

Outputs:
  outputs/untested_BindCraft/venn_unanimous_pass.png
  outputs/untested_BindCraft/venn_unanimous_toxic.png
  outputs/untested_<dataset>/unanimous_pass_<dataset>.csv
  outputs/untested_<dataset>/unanimous_toxic_<dataset>.csv

The <dataset> suffix is taken from the --out-dir name. It was hardcoded "BindCraft" until
2026-09-03, so a run against BoltzGen or RFdiffusion3 wrote BindCraft-named files into
those directories -- and aux_select_for_testing.py, which looks for the dataset-suffixed
name, therefore warned and SILENTLY SKIPPED RFdiffusion3 rather than failing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

def _find_repo_root():
    """Repo root finder function, shared across scripts"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



import matplotlib.pyplot as plt
import pandas as pd
import plotnine as pln
from venn import venn

REPO_ROOT = _find_repo_root()
sys.path.insert(0, str(REPO_ROOT))
from colors import TOXIC, NATURAL  # noqa: E402
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

apply_style()


def _style_venn(ax):
    """venn library hardcodes 13 pt count + legend text; resize to shared sizes."""
    for t in ax.texts:
        t.set_fontsize(FS["annot"])
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_fontsize(FS["legend"])

DEFAULT_DIR = REPO_ROOT / "ToxNatFilterPipeline" / "outputs/untested_BindCraft"

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-csv", type=Path,
                   default=DEFAULT_DIR / "predictions_per_seed.csv")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--cmap", default="plasma")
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

    unanimous_pass = set.intersection(*pass_sets.values())
    unanimous_toxic = set.intersection(*toxic_sets.values())

    print("Per-seed pass set sizes:")
    for s in SEEDS:
        print(f"  {s}: {len(pass_sets[s])}")
    print(f"Unanimous pass (intersection): {len(unanimous_pass)}")

    print("\nPer-seed toxic set sizes:")
    for s in SEEDS:
        print(f"  {s}: {len(toxic_sets[s])}")
    print(f"Unanimous toxic (intersection): {len(unanimous_toxic)}")

    # Derived, never hardcoded -- see the docstring for the bug this caused.
    dataset = args.out_dir.name.removeprefix("untested_")
    pass_csv = args.out_dir / f"unanimous_pass_{dataset}.csv"
    toxic_csv = args.out_dir / f"unanimous_toxic_{dataset}.csv"
    df[df["design_id"].isin(unanimous_pass)].to_csv(pass_csv, index=False)
    df[df["design_id"].isin(unanimous_toxic)].to_csv(toxic_csv, index=False)
    print(f"\nSaved: {pass_csv}")
    print(f"Saved: {toxic_csv}")

    labeled_pass  = {f"Seed {i+1}": s for i, s in enumerate(pass_sets.values())}
    labeled_toxic = {f"Seed {i+1}": s for i, s in enumerate(toxic_sets.values())}

    venn(labeled_pass, cmap=args.cmap)
    _style_venn(plt.gca())
    save_figure(plt.gcf(), args.out_dir / "venn_unanimous_pass", width_class="one_col")
    plt.close()
    print("Saved: venn_unanimous_pass.png")

    venn(labeled_toxic, cmap=args.cmap)
    _style_venn(plt.gca())
    save_figure(plt.gcf(), args.out_dir / "venn_unanimous_toxic", width_class="one_col")
    plt.close()
    print("Saved: venn_unanimous_toxic.png")

    long = pd.concat([
        df[df["design_id"].isin(unanimous_pass)].assign(group="Nontoxic + Natural")[["mean_bc_score", "group"]],
        df[df["design_id"].isin(unanimous_toxic)].assign(group="Toxic")[["mean_bc_score", "group"]],
    ], ignore_index=True)

    palette = {"Nontoxic + Natural": NATURAL, "Toxic": TOXIC}
    p = (pln.ggplot(long, pln.aes(x="mean_bc_score", fill="group", color="group"))
         + pln.geom_density(alpha=0.42, size=0.8)
         + pln.scale_fill_manual(values=palette)
         + pln.scale_color_manual(values=palette)
         + pln.labs(x="Mean predicted toxicity (over 5 training seeds)",
                    y="Relative density",
                    fill="Groups by prediction", color="Groups by prediction")
         + pln.theme_bw() + paper_theme())
    # Shrink toward 75% width (0.75 x intermediate = 3.366 in); bbox_inches="tight"
    # stops the fixed-size x-title/legend from clipping when it can't reach full 75%.
    save_plotnine(p, args.out_dir / "mean_bc_score_distribution",
                  width_in=3.366, aspect=4.5 / 7, bbox_inches="tight")
    print("Saved: mean_bc_score_distribution.png")


if __name__ == "__main__":
    main()
