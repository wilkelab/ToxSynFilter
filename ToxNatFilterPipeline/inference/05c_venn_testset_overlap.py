"""
ToxNatFilterPipeline/inference/05c_venn_testset_overlap.py

Plots a 5-set Venn diagram showing overlap of sequence IDs in each seed's
Test_bindcraft.csv across the 5 splits_mfix0611_seed* splits.

Inputs:
  $TOXFILTER_DATA_ROOT/splits_mfix0611_seed{SEED}/Test_bindcraft.csv
  (one per seed, 5 total)

Outputs:
  outputs/testset_overlap/venn_testset_overlap.png
"""
from __future__ import annotations

import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



import matplotlib.pyplot as plt
import pandas as pd
from venn import venn

REPO_ROOT = _find_repo_root()
sys.path.insert(0, str(REPO_ROOT))

from figures.figure_style import apply_style, FS, save_figure  # noqa: E402
from data_paths import DATA_ROOT  # noqa: E402

apply_style()

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]
SPLITS_BASE = DATA_ROOT
OUT_DIR = _find_repo_root() / "ToxNatFilterPipeline" / "outputs/testset_overlap"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sets: dict[str, set] = {}
    for seed in SEEDS:
        csv = SPLITS_BASE / f"splits_mfix0611_seed{seed}" / "Test_bindcraft.csv"
        df = pd.read_csv(csv, usecols=["ID"])
        sets[f"Seed {seed}"] = set(df["ID"])
        print(f"Seed {seed}: {len(sets[f'Seed {seed}'])} sequences")

    sizes = [len(s) for s in sets.values()]
    print(f"\nMin: {min(sizes)}  Max: {max(sizes)}  Intersection: {len(set.intersection(*sets.values()))}")

    fig, ax = plt.subplots(figsize=(8, 7.6))
    venn(sets, ax=ax, cmap="plasma")
    # the venn library hardcodes its subset-count labels + legend at 13 pt (ignores
    # rcParams); resize both to the shared sizes for consistency.
    for t in ax.texts:
        t.set_fontsize(FS["annot"])
    # the library puts the legend at loc="upper right" *inside* the axes, where it covers
    # the petal counts; move it below the diagram (3 per row) instead.
    _leg = ax.get_legend()
    if _leg is not None:
        handles = _leg.legend_handles
        labels = [t.get_text() for t in _leg.get_texts()]
        _leg.remove()
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                  ncol=3, frameon=False, fontsize=FS["legend"],
                  handlelength=1.4, handleheight=0.9, columnspacing=1.4,
                  borderaxespad=0.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.10)
    ax.set_title("Test set overlap across 5 seeds (Test_bindcraft.csv)", fontsize=FS["subtitle"])
    out_stem = OUT_DIR / "venn_testset_overlap"
    save_figure(fig, out_stem, width_class="intermediate")
    plt.close(fig)
    print(f"\nSaved: {out_stem}.png")


if __name__ == "__main__":
    main()
