"""
ToxNatFilterPipeline/05b_venn_unanimous_per_seed.py
Follow up to: 05_predict_general_DF_inference_multiseed.py


Builds 5-set Venn diagrams of per-seed agreement for untested RFdiffusion3
double-filter predictions, and (re)writes the two unanimous CSVs.

Inputs:
  outputs_untested_RFdiffusion3/predictions_per_seed.csv

Outputs:
  outputs_untested_RFdiffusion3/venn_unanimous_pass.png
  outputs_untested_RFdiffusion3/venn_unanimous_toxic.png
  outputs_untested_RFdiffusion3/unanimous_pass_RFdiffusion3.csv
  outputs_untested_RFdiffusion3/unanimous_toxic_RFdiffusion3.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotnine as pln
from venn import venn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from colors import TOXIC, NATURAL  # noqa: E402

DEFAULT_DIR = REPO_ROOT / "ToxNatFilterPipeline" / "outputs_untested_RFdiffusion3"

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

    pass_csv = args.out_dir / "unanimous_pass_RFdiffusion3.csv"
    toxic_csv = args.out_dir / "unanimous_toxic_RFdiffusion3.csv"
    df[df["design_id"].isin(unanimous_pass)].to_csv(pass_csv, index=False)
    df[df["design_id"].isin(unanimous_toxic)].to_csv(toxic_csv, index=False)
    print(f"\nSaved: {pass_csv}")
    print(f"Saved: {toxic_csv}")

    labeled_pass  = {f"Seed {i+1}": s for i, s in enumerate(pass_sets.values())}
    labeled_toxic = {f"Seed {i+1}": s for i, s in enumerate(toxic_sets.values())}

    venn(labeled_pass, cmap=args.cmap)
    pass_png = args.out_dir / "venn_unanimous_pass.png"
    plt.savefig(pass_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {pass_png}")

    venn(labeled_toxic, cmap=args.cmap)
    toxic_png = args.out_dir / "venn_unanimous_toxic.png"
    plt.savefig(toxic_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {toxic_png}")

    long = pd.concat([
        df.assign(group="all")[["mean_bc_score", "group"]],
        df[df["design_id"].isin(unanimous_pass)].assign(group="unanimous_pass")[["mean_bc_score", "group"]],
        df[df["design_id"].isin(unanimous_toxic)].assign(group="unanimous_toxic")[["mean_bc_score", "group"]],
    ], ignore_index=True)

    palette = {"all": "#888888", "unanimous_pass": NATURAL, "unanimous_toxic": TOXIC}
    p = (pln.ggplot(long, pln.aes(x="mean_bc_score", fill="group", color="group"))
         + pln.geom_density(alpha=0.42, size=0.8)
         + pln.scale_fill_manual(values=palette)
         + pln.scale_color_manual(values=palette)
         + pln.labs(x="Mean predicted toxicity (ToxFilter, avg over 5 seeds)",
                    y="relative density",
                    title="Distribution of average predicted toxicity")
         + pln.theme_bw())
    dist_png = args.out_dir / "mean_bc_score_distribution.png"
    p.save(dist_png, dpi=300, width=7, height=4.5, verbose=False)
    print(f"Saved: {dist_png}")


if __name__ == "__main__":
    main()
