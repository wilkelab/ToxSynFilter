"""
ToxNatFilterPipeline/05c_venn_testset_overlap.py

Plots a 5-set Venn diagram showing overlap of sequence IDs in each seed's
Test_bindcraft.csv across the 5 splits_mfix0611_seed* splits.

Inputs:
  /stor/home/dhc837/ToxFilter_data/splits_mfix0611_seed{SEED}/Test_bindcraft.csv
  (one per seed, 5 total)

Outputs:
  outputs_testset_overlap/venn_testset_overlap.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from venn import venn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SEEDS = ["5132026", "5132027", "5132028", "5132029", "5132030"]
SPLITS_BASE = Path("/stor/home/dhc837/ToxFilter_data")
OUT_DIR = Path(__file__).resolve().parent / "outputs_testset_overlap"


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

    fig, ax = plt.subplots(figsize=(8, 7))
    venn(sets, ax=ax, cmap="plasma")
    ax.set_title("Test set overlap across 5 seeds (Test_bindcraft.csv)", fontsize=13)
    out_png = OUT_DIR / "venn_testset_overlap.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_png}")


if __name__ == "__main__":
    main()
