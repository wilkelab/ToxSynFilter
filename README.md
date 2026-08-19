# ToxicityFilter

A double filter for screening synthetic protein binder designs (BindCraft and similar)
before you spend bench time on them. Two ESMC-embedding models vote on every sequence:

- **ToxFilter** — does expressing this construct impose a host-fitness burden in *E. coli*?
- **NatFilter** — does this sequence look natural, or obviously designed?

A design "passes" only when both say yes, across all five independently trained seeds.

> **What "toxic" means here.** The labels come from an inducible pooled NGS growth-depletion
> assay in *E. coli*: constructs are grown ~14 generations induced vs uninduced, and depletion
> after induction is the readout. So a toxic call means **induction-dependent host-fitness
> burden**, not intrinsic toxicity and not an expression measurement.
>
> **The assay is asymmetric, and this is the central caveat.** Depletion is strong evidence of
> burden. The *absence* of depletion is **not** evidence of good behaviour — a non-toxic call
> means only "no detected induction-dependent fitness defect". It says nothing about whether
> the sequence expresses, folds, is soluble, binds, or functions. Confirming any of those needs
> an orthogonal protein- or RNA-level assay.

---

## 1. Setup

Python 3.11+. One virtual environment covers everything.

```bash
git clone <this repo> && cd ToxicityFilter_mfix
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

That is the whole install for scoring sequences. A GPU is optional — it only speeds up the
embedding step. MMseqs2 is needed **only** if you plan to rebuild the training splits (§3c).

`requirements.txt` lists direct dependencies only and is mostly unpinned on purpose.
Two packages *are* pinned, because their versions are load-bearing:

- **`esm`** supplies ESM-C and therefore decides the 960-d embeddings *every* model in
  `models/` was trained on. A different `esm` silently invalidates every bundle. If pip ever
  resolves a new one, re-embed a small set and compare — and gate on **relative L2, never
  cosine** (cosine stays at 0.9996 even when the embeddings are wrong; see
  `tools/embeddings_manifest.json`).
- **`plotnine`** maps `geom_text(size=)` 1:1 to points in 0.15.x, which every confusion
  matrix's typography depends on.

---

## 2. Score your own sequences

**This needs nothing but the clone.** The five trained model bundles are committed under
`models/mfix0611/` (82 MB), so there is no data download for inference.

```bash
# put your sequences in inference/input/ , then:
python predict.py --fasta inference/input/my_seqs.fasta

# a CSV works too:
python predict.py --csv my_designs.csv --id design_id --seq sequence

# GPU encode, if you have one:
python predict.py --fasta inference/input/my_seqs.fasta --device cuda:1
```

Results land in `inference/output/predictions.csv`, **sorted worst-first** — the designs the
most seeds flagged are at the top. A bundled `inference/input/example_seqs.fasta` lets you
check the install in about 15 seconds.

| Column | Meaning |
|---|---|
| `toxic` | `YES` only when **all 5** seeds call it toxic |
| `n_seeds_toxic` | 0–5. **This is the decision.** The sort key. |
| `tox_confidence` | `UNANIMOUS_TOXIC` / `MAJORITY_TOXIC` / `MAJORITY_NONTOXIC` / `UNANIMOUS_NONTOXIC` |
| `tox_prob_mean`, `tox_prob_std` | mean ± sd of the 5 per-seed probabilities |
| `tox_prob_seed_<S>` | the raw probability from each seed |
| `natural`, `n_seeds_natural`, `nat_class_seed_<S>` | the NatFilter side |
| `passes_double_filter` | `YES` only when all 5 say non-toxic **and** all 5 say natural |

Two things that trip people up:

- **Never threshold `tox_prob_mean`.** Each seed has its own operating point (0.687–0.832 at
  the 75 %-precision target), so a sequence can sit above the mean and still be voted
  non-toxic by every seed. The votes are the decision; the probability is a ranking aid.
- **`toxic == NO` is weaker than `passes_double_filter == YES`.** The first only means "not
  unanimous"; a 4-of-5 design still reads `NO`. Use `tox_confidence` to see the difference.

---

## 3. Reproduce the paper, or retrain

Everything in this section needs the **data bundle** — the splits, embeddings and consolidated
tables are ~8 GB and cannot live in git.

> **Download: Zenodo DOI — TODO, not yet minted.**
> Until then see [`docs/BUNDLE.md`](docs/BUNDLE.md) for the layout, what is in it, what is
> deliberately left out, and [`docs/VERIFY_BUNDLE.md`](docs/VERIFY_BUNDLE.md) for the checks.

```bash
cd external_data
./setup_links.sh                        # recreates 4 symlinks; needed for Figs 4b and 6a
export TOXFILTER_DATA_ROOT=$PWD/ToxFilter_data
export BITS_TO_BINDERS_DATA=$PWD/bits_to_binders_data
```

Those two variables are the whole configuration — [`data_paths.py`](data_paths.py) derives
every external path from them.

Pick your entry point:

**(a) Re-run the published inference.** Fastest. Uses the shipped models, so it reproduces the
paper's summary tables byte-for-byte.

```bash
python ToxNatFilterPipeline/inference/03_combined_inference.py
python ToxNatFilterPipeline/inference/04_predict_leah.py
```

**(b) Retrain the models from the shipped splits.** Regenerates all 5 seed bundles.

```bash
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py          # all 5 seeds
```

**(c) Rebuild everything from the NGS read counts.** The 30 count CSVs are committed in this
repo, so DESeq2 is a valid starting point without any download.

```bash
cd R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426_7k.R && Rscript DESEQ2_pipeline_080426_30k.R
python promote_deseq2_labels.py                    # compare against the shipped labels
python ToxNatFilterPipeline/data_prep/00_consolidate_data.py --device cuda:1
python ToxNatFilterPipeline/data_prep/00_cluster_and_split.py      # needs MMseqs2
```

**What will and will not reproduce exactly:** DESeq2 → labels reproduces at 100 % label
agreement, and inference from the shipped models is byte-identical. MMseqs2 clustering is
**unseeded**, so re-running the split step gives a different partition (~4.6 % of IDs change
cluster representative) and retrained models will differ slightly. Use the bundled splits to
avoid that. Full detail in [`docs/BUNDLE.md`](docs/BUNDLE.md).

---

## 4. Where things are

| Start here | For |
|---|---|
| [`FIGURES.md`](FIGURES.md) | every manuscript panel, model and order-list row → the script that made it, **and the working directory it must be run from** (several scripts use relative output paths) |
| [`PROVENANCE.md`](PROVENANCE.md) | stage-by-stage inputs and outputs, which links are verified by execution or checksum, and what a third party needs to reproduce from read counts |
| [`docs/BUNDLE.md`](docs/BUNDLE.md) | the external data bundle |
| [`tools/embeddings_manifest.json`](tools/embeddings_manifest.json) | every ESMC embedding artifact, and the `--prepend-m` policy it was built with |

![ToxicityFilter pipeline: raw FASTQ through NGS trimming and alignment, DESeq2, the toxicity labels, ESMC embedding, MMseqs2 splits, model training, inference and figures](docs/pipeline_flow.svg)

Two things this picture is meant to make obvious. **The red arrow is the only hand step in the
chain** — DESeq2 writes into a timestamped directory and a human lifts the results file out and
renames it, so nothing records which run produced the labels every model is trained on. And
**everything in a dashed box lives outside the repo**.

```
predict.py                     public inference entry point (§2)
inference/                     drop your sequences in input/, results appear in output/
ToxNatFilterPipeline/          the pipeline
  data_prep/                   consolidate, split, embed
  train/                       01 ToxFilter, 02 NatFilter
  inference/                   03 combined, 04/04b CAR-T, 05/06 filters
  naturalness_analysis/        UMAP / PCA / lookalike panels
  bindcraft_rescue_pipeline/   toxic-design rescue (00 → 09), Figure 6
  qc/                          seed sensitivity, hyperparameter comparison
PropertyAnalysis/              SHAP PC ↔ property analysis, sequence metrics
figures/                       shared style package + per-figure panel scripts
validation/                    monoculture (Fig 1), IVTT, wet-lab order list
R_scripts/                     DESeq2 pipeline + log2FC / read-count plots
tools/                         embedding manifest + driver, codon-optimization provenance
models/                        the 5 seed bundles (committed) + the 5-class NatFilter
data/                          DESeq2 CSVs and count tables
```

---

## 5. Conventions

- **Embeddings**: 960-d ESMC mean-pool, columns `column_0` … `column_959`. Every embedding in
  the project is produced by `ToxNatFilterPipeline/data_prep/embed_sequences.py` and declared
  in [`tools/embeddings_manifest.json`](tools/embeddings_manifest.json); regenerate with
  `bash tools/embed_all.sh --list` (dry-run by default — read §6 before using `--run`).
- **Toxicity label**: `0` = nontoxic, `1` = toxic. In the DESeq2 CSVs, `log2FoldChange` is
  **not** the label — use the `label` column.
- **ID prefixes**: `T0*` → bindcraft, `UniRef50_*` → uniref, otherwise metagenomic.
- **Models**: five seed bundles (5132026–5132030) in `models/mfix0611/seed_*/`.
- **Outputs**: `outputs_*/` directories, gitignored. Two are **inputs**, not outputs, and must
  not be cleared — see the block at the end of `.gitignore`.
- **Plots** use the shared `figures/` style package and the `colors.py` palette.

## 6. Regenerating embeddings

`bash tools/embed_all.sh --list` shows every embedding artifact; `--run` executes.
**It dry-runs by default, on purpose.** Re-embedding is *not* bit-reproducible: the stored
embeddings came from bfloat16-rounded GPU weights, so any re-embed sits ~5e-3 relative-L2 away
even at identical package versions. Regenerating a published artifact silently moves the
numbers behind a figure. Each target carries a `warning` field; read it before `--force`.
