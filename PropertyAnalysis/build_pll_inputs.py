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

# Natural = all uniref + all metagenomic rows. There is no Test_uniref.csv: the
# held-out uniref rows sit in Test_combined.csv, picked out by source_class.
bulk = pd.concat([read("Train_uniref.csv").assign(source="uniref"),
                  read("Train_metagenomic.csv").assign(source="metagenomic"),
                  read("Test_metagenomic.csv").assign(source="metagenomic")], ignore_index=True)
tc = pd.read_csv(sd / "Test_combined.csv", usecols=COLS + ["source_class"])
uni_test = tc[tc.source_class == "uniref"][COLS].assign(source="uniref").reset_index(drop=True)

# Rows are dealt round-robin into one input file per worker of the run that scored them,
# so these names match the pll_*.csv already on disk: the bulk set ran over 2 GPUs,
# uniref test over 8 processes.
shards = {f"natural_gpu{g}": part for g, part in bulk.groupby(bulk.index % 2)}
shards.update({f"uniref_test_sh{i}": part for i, part in uni_test.groupby(uni_test.index % 8)})
for name, part in shards.items():
    part[COLS].to_csv(OUT / f"_input_{name}.csv", index=False)

nat = pd.concat([part.assign(shard=name) for name, part in shards.items()], ignore_index=True)
nat[["ID", "source", "shard"]].to_csv(OUT / "_natural_manifest.csv", index=False)

assert not nat.ID.duplicated().any(), "duplicate natural IDs across splits"

print(f"  _input_bindcraft_labelled.csv  {len(bc):,}")
print(f"  _natural_manifest.csv          {len(nat):,}  "
      + "  ".join(f"{k}={v:,}" for k, v in nat.source.value_counts().items()))
print(f"  _input_natural_gpu{{0,1}}.csv      {len(bulk):,}")
print(f"  _input_uniref_test_sh{{0..7}}.csv  {len(uni_test):,}")
print(f"  -> {OUT}")
