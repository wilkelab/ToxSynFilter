#!/usr/bin/env python
"""Rebuild the input CSVs for ESM-C pseudo-log-likelihood (pLL) scoring, from the splits.

Only needed if you want to recompute the pLL scores from scratch.

    python PropertyAnalysis/build_pll_inputs.py
"""
import sys
from pathlib import Path

import pandas as pd

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "data_paths.py").exists() and (p / "colors.py").exists())
sys.path.insert(0, str(REPO))
import data_paths as dp  # noqa: E402

SEED = 5132030          # must match SEED in esmc_pll_vs_natfilter.ipynb
COLS = ["ID", "sequence"]
OUT = REPO / "PropertyAnalysis/outputs_esmc_pll"

sd = dp.splits_dir(SEED)
OUT.mkdir(parents=True, exist_ok=True)
read = lambda n: pd.read_csv(sd / n, usecols=COLS)   # noqa: E731

# Labelled BindCraft = the train split followed by the test split.
bc = pd.concat([read("Train_bindcraft.csv"), read("Test_bindcraft.csv")], ignore_index=True)
bc.to_csv(OUT / "_input_bindcraft_labelled.csv", index=False)

# Natural = all uniref + all metagenomic rows. UniRef has no test file, so
# Train_uniref.csv is the whole of it.
nat = pd.concat([read("Train_uniref.csv").assign(source="uniref"),
                 read("Train_metagenomic.csv").assign(source="metagenomic"),
                 read("Test_metagenomic.csv").assign(source="metagenomic")], ignore_index=True)

nat["gpu"] = nat.index % 2
nat[["ID", "source", "gpu"]].to_csv(OUT / "_natural_manifest.csv", index=False)
for g, part in nat.groupby("gpu"):
    part[COLS].to_csv(OUT / f"_input_natural_gpu{g}.csv", index=False)

assert not nat.ID.duplicated().any(), "duplicate natural IDs across splits"
assert len(nat) == sum((nat.gpu == g).sum() for g in (0, 1)), "shards do not partition"

print(f"  _input_bindcraft_labelled.csv  {len(bc):,}")
print(f"  _natural_manifest.csv          {len(nat):,}  "
      + "  ".join(f"{k}={v:,}" for k, v in nat.source.value_counts().items()))
for g in (0, 1):
    print(f"  _input_natural_gpu{g}.csv       {int((nat.gpu == g).sum()):,}")
print(f"  -> {OUT}")
