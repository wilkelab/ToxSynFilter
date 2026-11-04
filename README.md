<img width="1243" height="389" alt="image" src="https://github.com/user-attachments/assets/698ef9a8-7861-4c2b-a83f-fe446373d479" />

# ToxSynFilter

![tests](https://github.com/Doug-Chang/ToxSynFilter/actions/workflows/tests.yml/badge.svg)

ToxSynFilter is a set of two ensembled classifiers, trained via ESM-C transfer learning:

- **ToxFilter** predicts induction-dependent host-fitness burden of designed proteins in *E. coli*.
- **NatFilter** is an optional layer that classifies sequences as designed (represented by BindCraft sequences, which the classifier was trained on) or natural-like (represented as metagenomic- or UniRef-like sequences).

## Run inference

```bash
git clone --depth 1 https://github.com/Doug-Chang/ToxSynFilter.git
cd ToxSynFilter
python -m venv .venv
source .venv/bin/activate
pip install -e .
python predict.py --csv tests/Example_sequences.csv --seq Sequence
```

`--depth 1` is recommended to reduce download size, due to the long repository history.

Encoding requires ESM-C weights, which may need downloading on first use. The encode step uses a GPU when one is visible and falls back to CPU when none is; pass `--device cpu` to force CPU. We recommend
GPU.

**Example sequence prediction notebook:** [`Example_Prediction.ipynb`](Example_Prediction.ipynb) covers sequence embedding to toxicity and naturalness prediction. The input sequences can be changed within the notebook to try your own predictions. `pip install -e ".[notebook]"` adds JupyterLab optionally for CLI-only users. 

**Example CLI run commands:**

```bash
python predict.py --csv designs.csv --id design_id --seq sequence --out predictions.csv
python predict.py --fasta designs.fasta --device cuda:0 --out predictions_gpu.csv
python predict.py --embeddings-csv embeddings.csv --out predictions_cached.csv
```
Inference pre-pends an N-terminal methionine only when absent, by default. Run `python predict.py --help` for all options; `--force` replaces an existing output.

Both ToxFilter and NatFilter were trained on five random-seeded splits, so each is a 5-classifier ensemble filter that ranks toxicity and naturalness based on majority-vote (out of five). The classifiers are in `models/ToxSynFilter_5seeds/`. 

Results default to `predictions.csv` in the working directory, sorted by decreasing toxic-vote count. With the default five seeds:

| Column | Meaning |
|---|---|
| `toxic` | `YES` when all five seeds call toxic; `NO` includes disagreement. |
| `n_seeds_toxic` | Number of toxic votes, from 0 to 5. |
| `tox_confidence` | Unanimous or majority toxic/nontoxic vote category. |
| `tox_prob_mean`, `tox_prob_std` | Mean and SD of per-seed toxicity probabilities. Each seed has its own threshold; do not threshold the mean. |
| `natural`, `n_seeds_natural` | Unanimous natural call and number of natural votes. |
| `nat_prob_mean`, `nat_prob_std` | Mean and SD of P(metagenomic) + P(UniRef). |
| `passes_double_filter` | `YES` only with zero toxic votes and five natural votes. |

Per-seed probabilities and naturalness classes are also included. `--seeds` changes the ensemble.

**NatFilter runs relaxed by default.** A sequence counts as natural when
`P(metagenomic) + P(UniRef50) >= 0.2`, equivalently `P(bindcraft) <= 0.8`. The paper uses this relaxed threshold because the stringent, un-relaxed version can lead to too few designed sequences passing the naturalness requirement.

`--nat-threshold` is based on `P(metagenomic) + P(UniRef50)`, so its default is 0.2. Pass `--nat-threshold 0` to skip the override and keep each seed's own `predict()` call, which is the stringent condition.

## Reproducing results

Every panel in the paper is browsable without running anything:
[main figures](paper/figures/main/) and [supplemental figures](paper/figures/supplemental/).

The repository ships the trained models, the DESeq2 count tables and every figure input
under [paper/data/figure_inputs/](paper/data/figure_inputs/), so 22 of 34
render targets run from a clone alone (`readcounts` also needs `Rscript` on PATH).
`render_all_figures.sh --check` prints the count for your machine. The rest need the
external data bundle: splits,
embeddings and assay inputs. Both archives are deposited at
[doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544):

- **`external_data.tar.gz`** (2.9 GB, 7.2 GB unpacked) — with it, 32 of the 34 default-tier
  targets run. The other two, `vennunan` and `seedsens`, read run outputs that only the
  slow- and heavy-tier targets produce, so no download unblocks them.
- **`NGS_raw_toxicity.tar.gz`** (18.2 GB) — the sequencing stage for all 30 samples, for
  anyone who wants to redo the NGS analysis. No documented result needs it — the processed
  NGS counts are already in `paper/data/`.

See [BUNDLE.md](paper/docs/BUNDLE.md) and [VERIFY_BUNDLE.md](paper/docs/VERIFY_BUNDLE.md).

**Install the package and check the install**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip if you have a GPU
pip install -e .                    # required; -r requirements.txt is not enough
python -m unittest discover tests   # embeds the example sequences, then replays the classifiers
```

**Plot the figures in the paper.** `--check` resolves every target's inputs and runs nothing,
so it answers what this machine can do: a target with a missing input is reported `BLOCKED`
and skipped, and only a target that ran and returned non-zero is `FAILED`. `--list` names
every target, its tier and its working directory, including the two notebooks and three
schematics the runner does not draw; [FIGURES.md](paper/docs/FIGURES.md) records what each
panel reads, and panels 3e and 4b carry the double-filter and naturalness results.

```bash
bash paper/tools/render_all_figures.sh --check --heavy   # what is runnable here
bash paper/tools/render_all_figures.sh --run            # panels from the tracked tables
bash paper/tools/render_all_figures.sh --run --full     # + DESeq2 and 5-seed inference
bash paper/tools/render_all_figures.sh --run --heavy    # + training and re-embedding (hours; use tmux)
python paper/figures/figure3.py                         # or one whole figure at a time
python paper/figures/fig3/panel_3d.py                   # or one panel of it
```

**Point the scripts at the external data.** Unpacked as `external_data/` beside your clone,
that is the default and only `setup_links.sh` is needed:

```bash
(cd ../external_data && ./setup_links.sh)
```

Keeping the bundle somewhere else means naming it. These three override the roots that
otherwise resolve to `external_data/`:

```bash
export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
export TOXFILTER_DATA_ROOT="$TOXFILTER_EXTERNAL_DATA/ToxFilter_data"
export BITS_TO_BINDERS_DATA="$TOXFILTER_EXTERNAL_DATA/bits_to_binders_data"
```

### Rebuilding the inputs

These stages regenerate what the tracked tables already hold. Run them in this order;
each needs the external data bundle.

**Rebuild the toxicity labels from read counts** (needs R and DESeq2)

```bash
(
  cd paper/R_scripts/Deseq2_pipeline
  Rscript DESEQ2_pipeline_080426.R 7k
  Rscript DESEQ2_pipeline_080426.R 30k
  python promote_deseq2_labels.py   # compares label sets; --force replaces them
)
```

**Embed and split** (needs MMseqs2 on `PATH`)

```bash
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
[workflow](ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).

## Repository layout

```
ToxSynFilter/
├── predict.py                      inference entry point
├── Example_Prediction.ipynb        notebook walkthrough: sequences to predictions
├── src/                            installed modules: bundle loader, data paths, palette
├── tests/                          install smoke test and the example sequences
├── models/
│   ├── ToxSynFilter_5seeds/        the five trained seeds behind every published number
│   └── MultiClassNatFilter/        five-class NatFilter that can detect between BC, RF3, BoltzGen
├── ToxSynFilterPipeline/
│   ├── data_prep/                  ESM-C embedding, MMseqs2 clustering, train/test splits
│   ├── train/                      ToxFilter and NatFilter model fitting and cross-checks
│   ├── inference/                  batch scoring and set overlaps for held-out and CAR-T data
│   ├── qc/                         seed-sensitivity and hyperparameter reports, test selection
│   ├── naturalness_analysis/       PCA, UMAP and overlap analyses of the NatFilter space
│   └── bindcraft_rescue_pipeline/  MPNN rescue workflow behind Figure 5
└── paper/
    ├── data/                       DESeq2 count tables and every tracked figure input
    ├── figures/                    one script per manuscript figure, plus shared style
    │   ├── main/                   rendered main-text panels
    │   └── supplemental/           rendered supplemental panels
    ├── docs/                       figure map, provenance, data-bundle instructions
    ├── R_scripts/                  DESeq2 pipeline that turns read counts into labels
    ├── validation/                 monoculture, IVTT and ordered-sequence analyses
    ├── PropertyAnalysis/           SHAP and ESM-C pseudo-likelihood side analyses
    └── tools/                      figure runner and table exporter
```

Embeddings are 960-dimensional ESM-C mean pools. Toxicity labels are `0` = nontoxic and
`1` = toxic; use the `label` column, not `log2FoldChange`.

## Caveats

**Nontoxic predictions only predict lack of phenotypic toxicity.** They do not mean sequences
will be functional or well-expressed and folded well. We recommend adding this filter on top of
pre-existing tools that take into account functional metrics and soluble expression.

**Embedding precision less stable on CPU, GPU encoding recommended.** The models 
were trained on ESM-C weights rounded to bfloat16, so `embed_sequences.py` pins that 
precision rather than letting it depend on whether the host has a GPU. We compare 
embeddings with relative L2 error. Check to see whether embeddings drift substantially
using the [`Example_Prediction.ipynb`](Example_Prediction.ipynb) notebook. 

**Exact reproduction needs the stored train-test splits.** `00_cluster_and_split.py` re-runs MMseqs2
without a fixed seed, so a fresh clustering lands on different partitions, and the
dependencies are not fully pinned. Rebuilding from scratch reproduces the conclusions, not
the exact model fits or image bytes.
