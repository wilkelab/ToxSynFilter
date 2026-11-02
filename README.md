# ToxSynFilter

![tests](https://github.com/Doug-Chang/ToxSynFilter/actions/workflows/tests.yml/badge.svg)

ToxSynFilter uses ESMC transfer-learning to screen designed protein sequences with two ensembled classifiers:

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

Encoding requires ESM-C weights, which may need downloading on first use. The encode step uses a GPU when one is visible and falls back to CPU when none is; pass `--device cpu` to force CPU.

**Example sequence prediction notebook:** [`Example_Prediction.ipynb`](Example_Prediction.ipynb) covers sequence embedding to toxicity and naturalness prediction. The input sequences can be changed within the notebook to try your own predictions.

**Example CLI run commands:**

```bash
python predict.py --csv designs.csv --id design_id --seq sequence --out predictions.csv
python predict.py --fasta designs.fasta --device cuda:0 --out predictions_gpu.csv
python predict.py --embeddings-csv embeddings.csv --out predictions_cached.csv
```
Inference pre-pends an N-terminal methionine only when absent, by default. Run `python predict.py --help` for all options; `--force` replaces an existing output.

Both ToxFilter and NatFilter were trained on five random-seeded splits, so each is a 5-classifier ensemble filter that ranks toxicity and naturalness based on majority-vote (out of five). The classifiers are in `models/mfix0611/`. 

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
`P(bindcraft) <= 0.8`. Every shipped figure and table uses this rule, because the stringent, un-relaxed version can lead to too few designed sequences passing the naturalness requirement.

If you wish to run NatFilter at its stringent condition, `--nat-threshold 0` should be passed.

## What a prediction does not tell you

Toxicity labels come from a pooled growth-depletion assay. A nontoxic prediction does not establish expression, solubility, folding, binding, or function. Those need to be separately screened for using other conventional methods.

To confirm the install, run `python -m unittest discover tests` from the repository root. It
embeds the eight example sequences with ESM-C, checks those embeddings against the stored
ones on relative L2, and scores them; it then replays the classifiers on the stored
embeddings in `tests/` to verify reproducibility exactly. The first run downloads the
esmc_300m weights (1.33 GB); no HuggingFace account is needed. GitHub Actions runs the same
command on every push to `main` and every pull request.

Embeddings come from ESM-C weights rounded to bfloat16, which is what the models were
trained on, so `embed_sequences.py` pins that precision explicitly rather than letting it
depend on whether the host has a GPU. Compare embeddings with relative L2 error, never
cosine similarity, which stays near 1.0 even for differences large enough to change a call:
under 1e-4 is a match, while roughly 5e-3 means the weights loaded at full float32. GPU
encoding is bit-identical run to run, while multi-threaded CPU encoding varies by up to 2e-6.

## Reproduce analyses and figures

Every panel in the paper is browsable here without running anything:
[main figures](paper/figures/main/) and [supplemental figures](paper/figures/supplemental/).

The repository includes trained models, DESeq2 count tables, and those rendered figure
galleries. Every tracked publication input lives in
[paper/data/figure_inputs/](paper/data/figure_inputs/), so most panels render from a bare
clone; `paper/docs/FIGURES.md` maps each subdirectory to the panels it feeds. Rebuilding
analyses from scratch requires external splits, embeddings, and assay inputs.
The raw sequencing reads and all NGS intermediates are deposited as
`NGS_raw_toxicity.tar.gz` (18.2 GB). The analysis data bundle is not yet uploaded and has no
DOI. See [bundle contents](paper/docs/BUNDLE.md) and
[verification instructions](paper/docs/VERIFY_BUNDLE.md).

`paper/tools/render_all_figures.sh` drives every panel. It dry-runs by default and reports
which targets are blocked by data you do not have, so start there rather than by guessing:

```bash
pip install -e .                                       # required; -r requirements.txt is not enough
python -m unittest discover tests                      # install smoke test, no data needed
bash paper/tools/render_all_figures.sh --check --heavy  # what is blocked on this machine?
bash paper/tools/render_all_figures.sh --run            # panels from the tracked tables
bash paper/tools/render_all_figures.sh --run --full     # + DESeq2 and 5-seed inference
bash paper/tools/render_all_figures.sh --run --heavy    # + training and re-embedding (hours)
```

A target whose declared inputs are absent is reported `BLOCKED` and skipped; only a target
that ran and returned non-zero is `FAILED`, so a missing download never looks like a broken
checkout. Targets that would overwrite a published value need `--allow-destructive`. Run
`--list` for the full table, including the notebooks this script does not run. The `--full`
and `--heavy` tiers outlive a terminal session, so run them under `tmux`.

For the documented two-folder delivery, start at the repository root:

```bash
export TOXFILTER_EXTERNAL_DATA="$(cd ../external_data && pwd)"
(cd "$TOXFILTER_EXTERNAL_DATA" && ./setup_links.sh)
export TOXFILTER_DATA_ROOT="$TOXFILTER_EXTERNAL_DATA/ToxFilter_data"
export BITS_TO_BINDERS_DATA="$TOXFILTER_EXTERNAL_DATA/bits_to_binders_data"
```

[data_paths.py](src/data_paths.py) then finds the reference FASTAs, rescue inputs and UMAP
cache in whichever layout is present, so no edit is needed.
Rescue generation requires separate LigandMPNN and BindCraft environments;
see its [workflow](ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).

**Evaluate the bundled models** on the stored test and CAR-T embeddings:

```bash
python ToxSynFilterPipeline/inference/03_combined_inference.py
python ToxSynFilterPipeline/inference/04_predict_leah.py
```

**Retrain from stored splits.** Inspect the commands first; the orchestrator skips
completed stages and uses all five canonical seeds by default. A stage is skipped when
its output files exist, which is not a freshness check: after changing inputs or
settings, pass `--force` or delete the affected outputs, or the stale run is kept.

```bash
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py
```

**Rebuild labels from read counts.** Install the R dependencies listed in the DESeq2
scripts, then run from the repository root:

```bash
(
  cd paper/R_scripts/Deseq2_pipeline
  Rscript DESEQ2_pipeline_080426.R 7k
  Rscript DESEQ2_pipeline_080426.R 30k
  python promote_deseq2_labels.py
)
```

The promotion script compares toxic-ID sets by default. Use its `--force` option
to replace changed labels and record provenance. To continue through embedding and
splitting, with reference paths configured in `data_paths.py`:

```bash
python ToxSynFilterPipeline/data_prep/00_consolidate_data.py \
  --bindcraft-deseq paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv \
  --metagenomic-deseq paper/data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv \
  --device cpu --output "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
python ToxSynFilterPipeline/data_prep/00_cluster_and_split.py \
  --input "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
```

Splitting needs MMseqs2 on your `PATH`. To replay the published results, use the stored
splits and embeddings: a fresh clustering run can land on different partitions, and
embedding precision varies by device. The dependencies are not fully pinned either, so a
fresh install is not guaranteed to reproduce the model fits or the exact image bytes.

**Regenerate figures.** One script draws one whole manuscript figure, from the repo root,
with no arguments:

```bash
python paper/figures/figure3.py            # the whole of Figure 3
python paper/figures/fig3/panel_3d.py      # or just one panel of it
```

The runner does all five, plus every supplemental panel, and copies the results into the
galleries:

```bash
bash paper/tools/render_all_figures.sh --list   # targets, tiers, working directories
bash paper/tools/render_all_figures.sh          # dry run; execution requires --run
bash paper/tools/render_all_figures.sh --run    # quick set: stored tables and caches only
bash paper/tools/render_all_figures.sh --run --full   # also retrain, re-infer, recompute SHAP
```

The default is a quick run. It skips the targets that retrain models, re-run inference,
recompute SHAP or rewrite the DESeq2 label directory. Those panels are already tracked in
`paper/figures/supplemental/`, so the gallery stays complete either way. Naming a target runs it
whatever its tier. [FIGURES.md](paper/docs/FIGURES.md) lists what every panel reads and which slow
steps have a cached stand-in. Two notebook-backed supplements and the three schematics are
not run by the runner; `--list` names them. `--collect-only` copies existing output without
rendering. [PROVENANCE.md](paper/docs/PROVENANCE.md) records input lineage, verification evidence,
and the gaps that remain.

Figures 1, 3 and 5 open with a schematic panel drawn outside this repo. The composite
supplies every data panel of its figure; the schematic and the panel letters are added
when the page is laid out.

![ToxSynFilter pipeline: raw FASTQ through NGS trimming and alignment, DESeq2, toxicity labels, ESM-C embedding, MMseqs2 splits, model training, inference and figures](paper/docs/pipeline_flow.svg)

Dashed boxes are external data; the red arrow is the one manual step, where DESeq2 output is lifted out of its timestamped run directory and renamed.

## Repository layout

Most people want one of two things, and both are small.

**To screen your own sequences**, you need four things:

| Path | Contents |
|---|---|
| `predict.py` | the command you run |
| `src/toxsynfilter.py` | bundle loader and the NatFilter relaxation rule |
| `ToxSynFilterPipeline/data_prep/embed_runner.py` | ESM-C embedding |
| `models/mfix0611/` | the five trained seeds |
| `tests/` | install smoke test: embeds the eight example sequences, then replays the classifiers on the stored embeddings |

**To rebuild the figures**, you need `paper/figures/` and the stored tables its panels read.
`paper/figures/` holds the shared style package, one composite script per manuscript figure with
its panel modules, the supplemental renderers, and the published galleries —
[main](paper/figures/main/) and [supplemental](paper/figures/supplemental/).
[FIGURES.md](paper/docs/FIGURES.md) says what each panel reads.

**Everything else records how the models and data were made.** None of it is needed for
either task above, and some of it needs software this repository does not install. The
parts that exist only to reproduce the manuscript are collected under `paper/`:

| Path | What it is | Also needs |
|---|---|---|
| `ToxSynFilterPipeline/data_prep/`, `train/`, `orchestrate_seed_sensitivity.py` | rebuild the splits and retrain the five seeds | the external data bundle, MMseqs2 |
| `ToxSynFilterPipeline/inference/`, `qc/` | the pipeline's own batch inference and QC stages | the external data bundle |
| `ToxSynFilterPipeline/bindcraft_rescue_pipeline/` | the MPNN rescue workflow behind Figure 5 | LigandMPNN and BindCraft, installed separately |
| `paper/R_scripts/` | the DESeq2 pipeline that turns read counts into the toxicity labels | R and DESeq2 |
| `paper/validation/` | monoculture and IVTT analysis of the wet-lab plates | — |
| `paper/PropertyAnalysis/` | SHAP and ESM-C pseudo-likelihood side analyses | — |
| `paper/tools/` | figure runner, figure-table exporter, embedding manifest, codon optimization, release packaging | — |

Embeddings are 960-dimensional ESM-C mean pools. Toxicity labels are `0` = nontoxic
and `1` = toxic; use the `label` column, not `log2FoldChange`, as the class label.
The [embedding manifest](paper/tools/embeddings_manifest.json) records preprocessing per
artifact. `bash paper/tools/embed_all.sh --list` lists targets; execution requires `--run`.
