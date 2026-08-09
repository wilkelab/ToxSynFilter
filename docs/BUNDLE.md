# ToxicityFilter — reproduction bundle

Everything the pipeline needs that is **not** in the git repository. The repo is
self-contained for code; splits, embeddings, the consolidated table and the raw reads are
far too large to version, so they live here.

Built by `tools/package_for_release.py --no-fastq`. To inspect the manifest:
`python tools/package_for_release.py --dry-run --no-fastq`.

## Setting up

This delivery is **two folders**, not an archive:

    ToxicityFilter_mfix/    the code — a full git clone, including the 16 trained models
    external_data/          everything the code needs that is too large to version

```bash
cd external_data
./setup_links.sh                        # recreates 4 symlinks; needed for Figs 4b and 6a
export TOXFILTER_DATA_ROOT=$PWD/ToxFilter_data
export BITS_TO_BINDERS_DATA=$PWD/bits_to_binders_data

cd ../ToxicityFilter_mfix
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt         # + MMseqs2 on PATH for stage 00
```

`requirements.txt` is the direct dependency list and is deliberately loose — only `esm` and
`plotnine` are pinned, both load-bearing (the header comment in the file says why). Everything
else floats, and transitive packages resolve on their own.

Those two variables are the whole configuration. `data_paths.py` derives every external
path from them, so nothing else needs editing for the training pipeline.

`ToxicityFilter_mfix/` is a real git repository with full history — `git log`, `git branch -a`
and `git tag` all work offline. That matters: several things referenced elsewhere in these
docs exist only in history (the `adaptyv` branch, the `attic-retired` and `scratch-rescue`
tags, and files deleted in later commits). Keep the `.git` directory.

The 16 trained model bundles are inside the repo (`models/mfix0611/`), so inference and every
figure work immediately — `external_data/` is needed only to retrain or to rebuild upstream.

**No raw FASTQ in this delivery.** The earliest entry point is DESeq2, whose inputs (the 30
read-count CSVs) are committed inside the repo. Re-running the NGS alignment is out of scope
here; the scripts and references are included for reference under `BaseSpace/`.

## What is in here

| Directory | Size | What it is |
|---|---:|---|
| `ToxFilter_data/splits_mfix0611_seed*/` | 6.1 GB | the homology-aware train/test splits, 5 seeds. Each row carries its 960-d ESMC embedding inline, which is where the size goes. |
| `ToxFilter_data/MMseqs2_output/` | 0.4 GB | `df_original_mfix0603.csv` — every sequence with label + embedding. The input to the splitter. |
| `ToxFilter_data/Naturalness_classification/embeddings/` | 0.6 GB | `uniref50_sample_embeddings.csv`, the 50,000 UniRef sequences that form the NatFilter's "natural" class. |
| `ToxFilter_data/joint_untested_csvs_BC_BG_RF3/` | 0.4 GB | BindCraft / BoltzGen / RFdiffusion3 designs, embedded (Figures 4d, 4c). |
| `ToxFilter_data/12k_*.csv` | 0.3 GB | the CAR-T / Leah cross-kingdom transfer set (Figure 5). |
| `ToxFilter_data/Property_analysis/raw/` | 8 MB | `uniref50_sample.fasta`, the source the UniRef embeddings were made from. |
| `bits_to_binders_data/` | 5 MB | `12k_all_results.csv`, the label table 04/04b join against. |
| `BaseSpace/FirstToxGSAFrun/` | 12 MB | the NGS stage: reference FASTAs, the two producing shell scripts, adapters, sample lists. |
| `ToxFilter_data/embeddings_PCA_UMAP_mfix/` | 0.3 GB | UMAP class files (Figs 4b, 6a, 5-class CM, neighbours sweep). Run `./setup_links.sh` once to complete it. |
| `rescue_inputs/` | 47 MB | the two parent Accepted complexes, design index, mega-metadata and `umap_cache.npz` — the only route into the rescue pipeline. |
| `supplemental/` | 103 KB | prediction tables for `plot_tox_score_dist.R`. |

## What is deliberately absent

Not oversights — each is either regenerable from what is here, or never read by any code.

| Left out | Size | Why |
|---|---:|---|
| `train.csv`, `test.csv`, `Test_uniref.csv` in every splits dir | 5.7 GB | Written by `00_cluster_and_split.py:345-353` and **read by nothing** — verified by searching every `.py` and `.R` in the repo. `train.csv` is exactly the three `Train_*.csv` concatenated. |
| Raw FASTQ and all NGS byproducts | ~31 GB | Out of scope for this delivery; DESeq2's inputs are committed in the repo. |
| `outputs_model_training_0611/` | 18 GB | All regenerable; the trained models are in the repo. |

## Reproducing, from whichever point you want to start

**From the read counts** (fastest; the counts are already in the repo). The 30 count CSVs are
committed under `R_scripts/Deseq2_pipeline/GSAF_data_{7k,30k}/`, so you can start at DESeq2:

```bash
cd R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426_7k.R
Rscript DESEQ2_pipeline_080426_30k.R
python promote_deseq2_labels.py            # compare against the shipped labels
python promote_deseq2_labels.py --force    # adopt your run, and record which run it was
```

This should reproduce the shipped labels exactly — 7330 rows / 2032 toxic for 7k, 29957 /
2200 for 30k. `promote_deseq2_labels.py` compares at the level of *toxic calls*, not bytes,
because re-running DESeq2 perturbs the last decimal places without moving a single label.

**From the splits** (retrain the models):

```bash
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
```

## What will and will not reproduce exactly

| | |
|---|---|
| **Exact** | DESeq2 → labels (verified 100% label agreement). Inference from the shipped models (byte-identical summary tables). Figure 4c from the committed inputs. |
| **Not exact, by design** | MMseqs2 clustering is unseeded — re-running stage 00 gives a different split (~4.6% of IDs change cluster representative), so retrained models will differ slightly from the shipped ones. Use the splits in this bundle to avoid that. |
| **Not exact** | SolubleMPNN sampling in the rescue pipeline is stochastic; KernelSHAP is not seeded. In both cases the leading result is stable and the tail is noise. |

Step-by-step verification instructions are in `VERIFY_BUNDLE.md`. Full stage-by-stage provenance,
including which links have been verified by execution or
checksum, is in `PROVENANCE.md` in the repo.
