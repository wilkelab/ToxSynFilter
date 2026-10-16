"""Plot per-seed agreement and export unanimous pass/toxic sets.

Reads predictions_per_seed.csv from multiseed inference. Writes Venn PNGs and
unanimous_pass_<dataset>.csv / unanimous_toxic_<dataset>.csv; the dataset suffix
is derived from --out-dir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import matplotlib.pyplot as plt
import pandas as pd
from venn import venn

REPO_ROOT = _REPO
sys.path.insert(0, str(REPO_ROOT))
from figures.figure_style import apply_style, FS, save_figure  # noqa: E402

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

    # Derived from --out-dir, never hardcoded: a fixed suffix makes a re-run for a
    # different dataset silently overwrite the previous dataset's two CSVs.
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

    # The per-dataset mean-BC-score density was retired 2026-10-15. It emitted one single-
    # dataset panel per run (fig4d BoltzGen + supplemental BindCraft/RFdiffusion3), and its
    # groups came from the stored base-rule `double_pass__<seed>` columns, so it could not
    # follow a naturalness-rule change without re-running stage 05. The replacement is
    # figures/scripts/panel_untested_score_dist.py: one three-panel figure that recomputes
    # naturalness from the stored per-seed probabilities instead.


if __name__ == "__main__":
    main()
