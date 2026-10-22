# ToxSynFilter

ToxSynFilter screens designed protein sequences with two classifiers:

- **ToxFilter** predicts induction-dependent host-fitness burden in *E. coli*.
- **NatFilter** classifies sequences as BindCraft-like, metagenomic-like, or UniRef-like.

The double filter requires unanimous nontoxic and natural predictions across five seed
models. Natural includes both metagenomic and UniRef classes.

**NatFilter runs relaxed by default.** A sequence counts as natural when
`P(bindcraft) <= 0.8`, i.e. the combined metagenomic + UniRef probability carries it, rather
than requiring metagenomic or UniRef to win the plain three-way argmax. Every shipped figure
and table uses this rule, and it is the default of every inference entry point.

Pass `--nat-threshold 0` to any of them for plain per-seed argmax instead. The threshold is
a ratio over both natural classes, so the rule is monotone: relaxing can only move a call
from BindCraft-like to natural, never the reverse. Any pipeline stage run with a threshold
above 0 writes to a directory suffixed `_natrelaxed` (the rescue pipeline's stage 04 puts
the suffix on the output filename instead), so a relaxed run can never overwrite an
argmax one. (`predict.py` writes a single `--out` file and takes no suffix; it prints the rule
it used.)

The one exception is `03_combined_inference.py`, which writes **both** trees on every run —
`outputs_03_threshnat_p75/` (relaxed, what the figures use) and
`outputs_03_DoubleFilter_inference_p75/` (argmax, which no shipped panel reads).
Toxicity labels come from a pooled growth-depletion assay. A nontoxic prediction does
not establish expression, solubility, folding, binding, or function.

## Run inference

From a clone of this repository:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py --fasta inference/input/example_seqs.fasta
```

The trained classifiers are included in `models/mfix0611/`. Encoding requires ESM-C
weights, which may need downloading on first use; the reproduction data bundle is not
needed for new-sequence inference. CPU is the default. Other inputs and devices:

```bash
python predict.py --csv designs.csv --id design_id --seq sequence --out predictions.csv
python predict.py --fasta designs.fasta --device cuda:0 --out predictions_gpu.csv
python predict.py --embeddings-csv embeddings.csv --out predictions_cached.csv
```

Precomputed inputs need `column_0` through `column_959` plus at least one other column; the
first non-embedding column is read as the ID, and `--id` applies to `--csv` only.
Inference prepends an N-terminal methionine only when absent. Run `python predict.py --help`
for all options; `--force` replaces an existing output.

Results default to `inference/output/predictions.csv`, sorted by decreasing toxic-vote
count. With the default five seeds:

| Column | Meaning |
|---|---|
| `toxic` | `YES` when all five seeds call toxic; `NO` includes disagreement. |
| `n_seeds_toxic` | Number of toxic votes, from 0 to 5. |
| `tox_confidence` | Unanimous or majority toxic/nontoxic vote category. |
| `tox_prob_mean`, `tox_prob_std` | Mean and SD of per-seed toxicity probabilities. Each seed has its own threshold; do not threshold the mean. |
| `natural`, `n_seeds_natural` | Unanimous natural call and number of natural votes. |
| `nat_prob_mean`, `nat_prob_std` | Mean and SD of P(metagenomic) + P(UniRef). |
| `passes_double_filter` | `YES` only with zero toxic votes and five natural votes. |

Per-seed probabilities and naturalness classes are also included. `--seeds` changes
the ensemble; unanimity then applies to the selected seeds.

To confirm the install, run `python -m unittest discover tests` from the repository root:
a few seconds on CPU, no ESM-C weights needed. One test scores the 12 stored embeddings in
`tests/` against a committed prediction table; the rest cover the NatFilter relaxation rule,
the embedding cache, and the CAR-T team join. GitHub Actions runs the same command on every
push to `main` and every pull request.

## Reproduce analyses and figures

The repository includes trained models, DESeq2 count tables, and rendered figure
galleries. Rebuilding analyses requires external splits, embeddings, and assay inputs.
The raw sequencing reads and all NGS intermediates are deposited as
`NGS_raw_toxicity.tar.gz` (18.2 GB). The analysis data bundle is not yet uploaded and has no
DOI. See [bundle contents](docs/BUNDLE.md) and
[verification instructions](docs/VERIFY_BUNDLE.md).

For the documented two-folder delivery, start at the repository root:

```bash
export TOXFILTER_EXTERNAL_DATA="$(cd ../external_data && pwd)"
(cd "$TOXFILTER_EXTERNAL_DATA" && ./setup_links.sh)
export TOXFILTER_DATA_ROOT="$TOXFILTER_EXTERNAL_DATA/ToxFilter_data"
export BITS_TO_BINDERS_DATA="$TOXFILTER_EXTERNAL_DATA/bits_to_binders_data"
```

[data_paths.py](data_paths.py) then finds the reference FASTAs, rescue inputs and UMAP
cache in whichever layout is present, so no edit is needed.
Rescue generation requires separate LigandMPNN and BindCraft environments;
see its [workflow](ToxNatFilterPipeline/bindcraft_rescue_pipeline/README.md).

**Evaluate the bundled models** on the stored test and CAR-T embeddings:

```bash
python ToxNatFilterPipeline/inference/03_combined_inference.py
python ToxNatFilterPipeline/inference/04_predict_leah.py
```

**Retrain from stored splits.** Inspect the commands first; the orchestrator skips
completed stages and uses all five canonical seeds by default. A stage is skipped when
its output files exist, which is not a freshness check: after changing inputs or
settings, pass `--force` or delete the affected outputs, or the stale run is kept.

```bash
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py
```

**Rebuild labels from read counts.** Install the R dependencies listed in the DESeq2
scripts, then run from the repository root:

```bash
(
  cd R_scripts/Deseq2_pipeline
  Rscript DESEQ2_pipeline_080426.R 7k
  Rscript DESEQ2_pipeline_080426.R 30k
  python promote_deseq2_labels.py
)
```

The promotion script compares toxic-ID sets by default. Use its `--force` option
to replace changed labels and record provenance. To continue through embedding and
splitting, with reference paths configured in `data_paths.py`:

```bash
python ToxNatFilterPipeline/data_prep/00_consolidate_data.py \
  --bindcraft-deseq data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv \
  --metagenomic-deseq data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv \
  --device cpu --output "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
python ToxNatFilterPipeline/data_prep/00_cluster_and_split.py \
  --input "$TOXFILTER_DATA_ROOT/MMseqs2_output/df_rebuilt.csv"
```

Splitting requires MMseqs2 on `PATH`. Use the stored splits and embeddings for
published-result replay: fresh clustering can change partitions, and embedding
precision can differ by device. Dependencies are not fully locked, so a fresh
installation is not guaranteed to reproduce model fits or image bytes exactly.

**Regenerate figures** with the runner, which renders each panel in its required working
directory and then refreshes the galleries:

```bash
bash tools/render_all_figures.sh --list   # targets, tiers, working directories
bash tools/render_all_figures.sh          # dry run; execution requires --run
bash tools/render_all_figures.sh --run    # quick set: stored tables and caches only
bash tools/render_all_figures.sh --run --full   # also retrain, re-infer, recompute SHAP
```

The default is a quick run. It skips the targets that retrain models, re-run inference,
recompute SHAP or rewrite the DESeq2 label directory; those panels are tracked in
`figures/supplemental/`, so the gallery stays complete either way. Naming a target runs it
regardless of tier. [FIGURES.md](FIGURES.md) maps each panel to its producing script and
records which slow steps have a cached stand-in. Two notebook-backed supplements and the
schematic panels are not run by the runner; `--list` names them. `--collect-only` copies
existing outputs without rendering. [PROVENANCE.md](PROVENANCE.md) records input
lineage, verification evidence, and remaining reproduction gaps.

![ToxSynFilter pipeline: raw FASTQ through NGS trimming and alignment, DESeq2, toxicity labels, ESM-C embedding, MMseqs2 splits, model training, inference and figures](docs/pipeline_flow.svg)

Dashed boxes are external data; the red arrow is the one manual step, where DESeq2 output is lifted out of its timestamped run directory and renamed.

## Scope and limitations

ToxFilter's two heads are fit separately, from 6,751 labeled BindCraft designs and
28,183 labeled metagenomic sequences; NatFilter adds 50,000 UniRef50 sequences, which
carry no toxicity label. Toxic means DESeq2 `padj < 0.05` and `log2FC < -1`, which holds
for 30.1% of those BindCraft and 7.7% of those metagenomic sequences. Both counts are
smaller than the row counts of the shipped DESeq2 tables, mainly because labeling first
drops rows with `baseMean < 5`. Training sequences run 67 to 150 aa; other lengths, and
hosts other than *E. coli*, are untested.
MMseqs2 clusters every sequence at 30% identity and 80% coverage, and both the 80/20
train/test split and the 5-fold cross-validation keep whole clusters together.
`predict.py` runs the BindCraft head at a 75%-precision operating point read from each
seed bundle, and calls a sequence natural when the NatFilter result is metagenomic or
uniref under the relaxed rule described above.

## Repository layout

| Path | Contents |
|---|---|
| `predict.py`, `toxsynfilter.py`, `models/` | Public inference entry point, the shared bundle loader and NatFilter relaxation rule, and the trained classifiers. |
| `ToxNatFilterPipeline/` | Data preparation, training, inference, QC, naturalness, and rescue workflows. |
| `PropertyAnalysis/` | SHAP, sequence properties, and ESM-C pseudo-likelihood. |
| `validation/`, `R_scripts/` | Monoculture, IVTT, DESeq2, and assay plots. |
| `figures/` | Shared styles, panel renderers, and published galleries. |
| `tools/` | Figure runner, figure-table exporter, data utilities, embedding manifest, codon optimization, and release packaging. |
| `tests/` | Install smoke test, plus unit tests for the NatFilter relaxation rule, the embedding cache, and the CAR-T team join. |

Embeddings are 960-dimensional ESM-C mean pools. Toxicity labels are `0` = nontoxic
and `1` = toxic; use the `label` column, not `log2FoldChange`, as the class label.
The [embedding manifest](tools/embeddings_manifest.json) records preprocessing per
artifact. `bash tools/embed_all.sh --list` lists targets; execution requires `--run`.
