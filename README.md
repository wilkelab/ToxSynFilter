# ToxicityFilter

Double-filter pipeline for screening BindCraft protein binder designs before
in-vitro testing. Classifies designs as (1) toxic/non-toxic (ToxFilter) and
(2) natural-binder–like vs synthetic (NatFilter), using ESMC embeddings → PCA → sklearn model.

## The pipeline at a glance

![ToxicityFilter pipeline: raw FASTQ through NGS trimming and alignment, DESeq2, the toxicity labels, ESMC embedding, MMseqs2 splits, model training, inference and figures](docs/pipeline_flow.svg)

Two things this picture is meant to make obvious. **The red arrow is the only hand step in the
chain** — DESeq2 writes into a timestamped directory and a human lifts the results file out and
renames it, so nothing records which run produced the labels every model is trained on. And
**everything in a dashed box lives outside the repo**: a clone gets you the code, the 16 model
bundles and the labels, but not the 437 MB embedded table, the 623 MB UniRef embeddings or the
1.6 GB-per-seed splits.

**[`PROVENANCE.md`](PROVENANCE.md) is the full version** — every stage with its exact inputs and
outputs, which links have been verified by execution or checksum, and what a third party would
need in order to reproduce this from the read counts.

## Figures

**[`FIGURES.md`](FIGURES.md) maps every manuscript panel, supplemental output, trained
model and wet-lab order-list row to the script that produced it** — including the working
directory each script must be run from, which matters because several use relative output
paths. Start there rather than grepping.

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
# system dependency for step 00: MMseqs2  (https://github.com/soedinglab/MMseqs2)
```

`requirements.txt` lists **direct dependencies only**, and is mostly unpinned on purpose —
that is not an oversight. Transitive packages resolve on their own and are not enumerated.
Two packages *are* pinned, because their versions are load-bearing:

- **`esm`** supplies ESM-C and therefore decides the 960-d embeddings *every* model in
  `models/` was trained on. A different `esm` silently invalidates every bundle — re-run
  `tools/embed_probe.py` if it ever changes, and gate on relative L2, never cosine.
- **`plotnine`** maps `geom_text(size=)` 1:1 to points in 0.15.x; every confusion matrix's
  cell typography depends on that mapping.

All paths in the pipeline are repo-relative, so the repo is self-contained. The one
external input is the NGS splits/embeddings directory (see **Conventions → Splits**);
point the scripts at your copy via their `--splits-dir` argument.

## Canonical run

The five-seed analysis in the paper is driven by **`ToxNatFilterPipeline/orchestrate_seed_sensitivity.py`**
(runs 00→04 per seed, then aggregation). The Quickstart below is a simplified single-run of
steps 1–3 using each script's defaults.

## Pipeline (`ToxNatFilterPipeline/`)

```
00_cluster_and_split.py        MMseqs2 homology-aware train/test split + sentinel holdout
01_train_toxfilter.py          OOF GridSearchCV for BC and meta ToxFilter heads
01b_crosscheck_toxfilter.py    Cross-apply trained heads to both test splits
02_train_natfilter.py          3-class NatFilter (bindcraft / metagenomic / uniref)
03_combined_inference.py       BC-ToxFilter + NatFilter on the test set (Stringent)
04_predict_leah.py             Inference of ToxFilter on Bits-to-Binders sequences
04b_predict_leah_double_filter.py  Inference same as above but with double-filtering
aux_*.py                       Auxiliary plots, seed-sensitivity, supplementary analyses
```

Bird's eye view for end-to-end run. Please see docstring of scripts for more info.

## Quickstart

```bash
cd ToxNatFilterPipeline

python 00_cluster_and_split.py            # writes NGS data splits to ToxFilter_data/
python 01_train_toxfilter.py --head both  # trains BC + meta ToxFilters
python 02_train_natfilter.py              # trains NatFilter
python 03_combined_inference.py           # combined-filter results on test set
```

## Conventions

- **Embeddings**: 960-dim ESMC mean-pool, columns `column_0` … `column_959`
- **Toxicity label**: `0` = nontoxic, `1` = toxic
- **ID prefixes**: `T0*` → bindcraft, `UniRef50_*` → uniref, else metagenomic
- **Splits**: live outside the repo at `/stor/home/dhc837/ToxFilter_data/splits_mfix0611_seed<S>/`, one per canonical seed (5132026–5132030)
- **Models**: canonical five-seed bundles in `models/mfix0611/seed_*/`
- **Outputs**: `outputs_*/` directories (gitignored)

## Reproducibility note

`00_cluster_and_split.py` uses multi-threaded MMseqs2, which is non-deterministic
across runs (different cluster representatives → different train/test partitions).
The script refuses to overwrite an existing splits directory unless `--force`
is passed. Treat the splits directory as a frozen artifact; downstream scripts
are deterministic given fixed splits.

## Repo layout

```
ToxNatFilterPipeline/  Active pipeline (see above)
PropertyAnalysis/              Physicochemical metrics and figures
figures/                       Shared figure style package + panel scripts
R_scripts/                     DESeq2 pipeline, log2FC / read-count plots
validation/                    Monoculture, IVTT, wet-lab order list
tools/                         Utilities + codon-optimization provenance
models/                        Saved .pkl bundles
data/                          DESeq2 CSVs and small reference data
colors.py                      Shared plot palette
```
