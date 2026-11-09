<img width="1243" height="389" alt="image" src="https://github.com/user-attachments/assets/698ef9a8-7861-4c2b-a83f-fe446373d479" />

# ToxSynFilter

![tests](https://github.com/Doug-Chang/ToxSynFilter/actions/workflows/tests.yml/badge.svg)

ToxSynFilter is a set of two ensembled classifiers, trained via ESM-C transfer learning:

- **ToxFilter** predicts induction-dependent host-fitness burden of designed proteins in *E. coli*.
- **NatFilter** is an optional layer that classifies sequences as designed (represented by BindCraft sequences, which the classifier was trained on) or natural-like (represented as metagenomic- or UniRef-like sequences).

## Run inference

With [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone --depth 1 https://github.com/Doug-Chang/ToxSynFilter.git
cd ToxSynFilter
uv run python predict.py --csv tests/Example_sequences.csv --seq Sequence
```

The first `uv run` builds `.venv` from `uv.lock`, so it installs the exact versions behind
every published number. There is no separate install step and nothing to activate; prefix
any later command with `uv run`. `uv sync` performs the install on its own if you would
rather get the download over with first.

Without uv, pip resolves the dependencies afresh instead of reading the lockfile:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python predict.py --csv tests/Example_sequences.csv --seq Sequence
```

Any Python 3.11 or newer works. `.python-version` pins 3.13 for uv; pyenv and similar
managers read it too, so a pyenv `python3` needs 3.13 installed, or delete the file.

`--depth 1` is recommended to reduce download size, due to the long repository history.

Encoding requires ESM-C weights, which may need downloading on first use. The encode step uses a GPU when one is visible and falls back to CPU when none is; pass `--device cpu` to force CPU. We recommend
GPU.

**Example sequence prediction notebook:** [`Example_Prediction.ipynb`](Example_Prediction.ipynb) covers sequence embedding to toxicity and naturalness prediction. The input sequences can be changed within the notebook to try your own predictions. `uv sync --extra notebook`, or `pip install -e ".[notebook]"` without uv, adds JupyterLab optionally for CLI-only users. 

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
under [paper/data/figure_inputs/](paper/data/figure_inputs/), so most figures are
reproducible off the git clone. The remaining figures require additional Zenodo datasets
that were too large for git, at
[doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544):

- **`ToxSynFilter_large_data.tar.gz`** (2.8 GB, 7.2 GB unpacked) — download this to retrain the
  models and rebuild every figure. It does not cover the two GPU steps below.
- **`NGS_raw_toxicity.tar.gz`** (18.2 GB) — raw sequencing data. Not necessary unless you
  want to reproduce the entire NGS count processing from the FASTQ files.

Two steps need a GPU and their own environments, so they are separate from the figure runner:
ESM-C embedding, and the SolubleMPNN resurfacing pipeline behind Figure 5. The resurfacing
scripts are in this repo and its starting structures ship in the bundle, so it is reproducible
— just not in one command. Its own
[workflow](ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md) has the LigandMPNN and
BindCraft install steps.

See [REPRODUCIBILITY.md](paper/docs/REPRODUCIBILITY.md) in `paper/docs/` for full details.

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
