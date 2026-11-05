# ToxSynFilter — reproducing the paper

This document contains instructions to reproduce results and figures from the paper. Not all is reproducible byte-by-byte, because some steps include non-deterministic processes such as unseeded mmseqs2. Most will be the same, and some variability could exist. 

After accessing the Zenodo datasets [doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544):

Only `ToxSynFilter_large_data.tar.gz` is needed to rebuild the figures; download it and unpack it beside your clone:

```bash
tar -xzf ToxSynFilter_large_data.tar.gz -C ..     # unpacks ToxSynFilter_large_data/ beside your clone

```
so that
    ToxSynFilter/       repo, models included
    ToxSynFilter_large_data/      larger files

## Setup

**Point the scripts at the Zenodo data.** 

```bash
(cd ../ToxSynFilter_large_data && ./setup_links.sh)   # makes 4 shortcuts; Figures 4a and 5b need them
export TOXFILTER_STRICT_BUNDLE=1                      # recommended while checking a fresh copy
```

Nine paths carry a second location, on the machine that built the bundle.
`TOXFILTER_STRICT_BUNDLE=1` switches that fallback off, so a missing file names the bundle
entry you are short of rather than a path in a stranger's home directory.

**MMseqs2 must be on your PATH for every script that clusters sequences:**
`data_prep/00_cluster_and_split.py` (stage 00, which builds the splits),
`train/02_train_natfilter_5class.py`, `naturalness_analysis/umap_before_after_clustering.py`,
`qc/aux_select_for_testing.py` and `paper/tools/cluster_downsample.sh`. Each shells out to `mmseqs`
itself, so a missing binary fails at run time rather than at import.

The DESeq2 step and the other Rscript panels need `Rscript` and the packages in
`paper/R_scripts/requirements-R.txt`.

## Plot the figures in the paper

`--check` resolves every target's inputs and runs nothing, so it answers what this machine
can do: a target with a missing input is reported `BLOCKED` and skipped, and only a target
that ran and returned non-zero is `FAILED`. `--list` names every target, its tier and its
working directory, and ends with what it does not draw itself: three schematics, two
notebooks and the UMAP lookalike chain;
[FIGURES.md](FIGURES.md) records what each panel reads, and panels 3e and 4b carry the
double-filter and naturalness results.

```bash
bash paper/tools/render_all_figures.sh --check --heavy   # what is runnable here
bash paper/tools/render_all_figures.sh --run            # panels from the tracked tables
bash paper/tools/render_all_figures.sh --run --full     # + DESeq2 and 5-seed inference
bash paper/tools/render_all_figures.sh --run --heavy    # + training and re-embedding (hours; use tmux)
python paper/figures/figure3.py                         # or one whole figure at a time
python paper/figures/fig3/panel_3d.py                   # or one panel of it
```

47 targets are defined. The default run takes the 34 that read stored tables and caches;
`--full` swaps the 2 quick stand-ins for the 6 that re-run inference or DESeq2 (38), and
`--heavy` implies `--full` and adds the 7 that retrain, re-embed or recompute SHAP (45).
Naming a target runs it whatever its tier. Panels the default run skips stay as the tracked
copies in `paper/figures/supplemental/`, so even a quick run leaves the gallery complete.

Six targets replace a published value with one that cannot be reproduced, and print
`SKIPPED` unless you pass `--allow-destructive`: `cluster_split`, `natfilter_5class`,
`umapsweep_full`, `1c`, `shap_full` and `4a_cache`.

A `--run` copies finished panels into the galleries when it ends. `--collect-only` does that
copy on its own without re-running any producer, and
`python paper/figures/scripts/collect_figures.py --check` reports gallery staleness without
copying anything.

## Rebuilding the inputs

These stages regenerate what the tracked tables already hold. Run them in this order;
each needs the Zenodo data bundle.

The sequencing archive has every intermediate, so you can pick up at raw reads, trimmed
reads, alignments, or the final read counts. The read counts are already in the repo,
30 CSVs under `paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/` and `GSAF_data_30k/`, which
makes them the quickest starting point.

**Rebuild the toxicity labels from read counts** (needs R and DESeq2)

```bash
(
  cd paper/R_scripts/Deseq2_pipeline
  Rscript DESEQ2_pipeline_080426.R 7k
  Rscript DESEQ2_pipeline_080426.R 30k
  python promote_deseq2_labels.py   # compares label sets; --force replaces them
)
```

You should get 7,330 rows with 2,032 toxic for 7k, and 29,957 with 2,200 for 30k.

**Embed and split** (needs MMseqs2 on `PATH`)

These two write into the data root, which they do not create, so name it first. Asking
`data_paths` for it gives whatever the rest of the pipeline will use:

```bash
export TOXFILTER_DATA_ROOT=$(python -c "from data_paths import DATA_ROOT; print(DATA_ROOT)")
mkdir -p "$TOXFILTER_DATA_ROOT/MMseqs2_output"

python ToxSynFilterPipeline/data_prep/00_consolidate_data.py \
  --bindcraft-deseq paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv \
  --metagenomic-deseq paper/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv \
  --device cpu --output "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
python ToxSynFilterPipeline/data_prep/00_cluster_and_split.py \
  --input "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
```

**Train the five seed-classifiers.** The orchestrator skips a stage when its output files exist, which
is not a freshness check: after changing inputs or settings, pass `--force` or delete the
affected outputs. Run it under `tmux`.

```bash
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py
```

**Run inference** on the stored test and CAR-T embeddings

```bash
python ToxSynFilterPipeline/inference/03_combined_inference.py
python ToxSynFilterPipeline/inference/04_predict_leah.py
```

SolubleMPNN-driven resurfacing needs separate LigandMPNN and BindCraft environments; see its
[workflow](../../ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).

## What's in the bundle

85 files, 7.2 GB unpacked: 83 data files, `MANIFEST.txt` and `setup_links.sh`. 

`MANIFEST.txt` gives an md5 and byte count for each file, so you can check one unpacked file
against it — a truncated CSV otherwise reads fine and only shows up as wrong numbers later.

| Folder | Size | What it is |
|---|---:|---|
| `ToxFilter_data/` | 7.1 GB | Almost all of it. Train/test splits for 5 seeds, the table they were split from, 50,000 UniRef sequences used as the natural class, designs from BindCraft / BoltzGen / RFdiffusion3, the CAR-T transfer set, and the UMAP files. Every row carries its own 960-number embedding, so the files are very wide. |
| `rescue_inputs/` | 67 MB | Entry points for the rescue pipeline: the three parent structures, the design metadata, stage 04's input FASTA, and both parent lists. `selected_parent_designs.csv` is what `02_select_parent_designs.py` picks (T01A1279/T01A1470); `selected_parent_designs_figure5.csv` is the published set (T01A1011/T01A1470), whose T01A1011 comes from a separate run and so is not returned by automatic selection. |
| `BaseSpace/` | 12 MB | Sequencing reference files, scripts and sample lists. |
| `bits_to_binders_data/` | 5 MB | The label table scripts 04 and 04b join against. |

## Reproducibility

| | |
|---|---|
| **Identical** | Labels from the read counts, predictions from the shipped models, and Figure 4b. |
| **Different by design** | The clustering step has no fixed random seed, so rerunning it splits the data differently. About 4.6% of sequences land in a different cluster, and models retrained on that split come out slightly different. Use the bundled splits to match the paper. |
| **Different** | The rescue pipeline samples sequences at random, and the SHAP analysis has no fixed seed. Top results are stable, the tails reorder. |

## Final check

Two tests. The first says the split is clean, the second says the models still give their
published answers. Both find the bundle through `data_paths`, so neither needs configuring.

**The train/test split is clean.** Run this before you trust any score the models give you.

```bash
python - <<'EOF'
import polars as pl
from data_paths import CANONICAL_SPLITS as S
cols = ["ID", "source_class", "cluster_rep", "split"]
tr = pl.concat([pl.read_csv(S / f"Train_{s}.csv", columns=cols)
                for s in ["bindcraft", "metagenomic", "uniref"]])
te = pl.read_csv(S / "Test_combined.csv", columns=cols)
print("train rows", tr.height, " test rows", te.height)
print("ID overlap          :", len(set(tr["ID"]) & set(te["ID"])))
print("cluster_rep overlap :", len(set(tr["cluster_rep"]) & set(te["cluster_rep"])))
sent = {"t08a0445", "t08a0263", "t08a0152", "t03a0593"}
allids = {i.lower() for i in tr["ID"]} | {i.lower() for i in te["ID"]}
print("sentinels leaked in :", sorted(sent & allids))
EOF
```

**Expect:**

```
train rows 67996  test rows 16938
ID overlap          : 0
cluster_rep overlap : 0
sentinels leaked in : []
```

Zero cluster overlap means no test sequence shares an MMseqs2 cluster with a training
sequence, and clusters are cut at 30% identity over 80% coverage. Anything above zero and the
scores are inflated.

**The models give their published answers.** CPU, about 5 minutes.

```bash
cd ToxSynFilterPipeline
CUDA_VISIBLE_DEVICES="" python inference/03_combined_inference.py \
  --bc-tox-model ../models/ToxSynFilter_5seeds/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/ToxSynFilter_5seeds/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
```

**Expect exactly:**

```
group,n,bindcraft,metagenomic,uniref
double_pass,15340,13,5409,9918
nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

Different counts mean your splits or models are not the ones this project shipped. The
scikit-learn version warning is expected and does not change the answers.

These counts are the plain-argmax naturalness rule. The same run writes a second copy under
`--output-dir-thresh` applying the relaxed rule, which is the tree the published figures read,
so its counts are not the same.

`PROVENANCE.md` maps every input to every output.
