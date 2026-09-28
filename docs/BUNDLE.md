# ToxSynFilter — reproduction data

The repository holds all the code and the 16 trained models. It does not hold the large
data files: the train/test splits, the ESM-C embeddings, and the sequencing reads. Those
are far too big to keep in git, so they are downloaded separately.

You do **not** need any of this to score new sequences. The models are in the repo
(`models/mfix0611/`), and the rendered figures are in `figures/`. You need the data below
only to retrain the models or rebuild a figure from scratch.

## Two downloads

| Download | Size | What it gives you |
|---|---:|---|
| `NGS_raw_toxicity.tar.gz` | 18.2 GB | The whole sequencing stage, 30 samples. Lets you rebuild the toxicity labels from the reads. |
| Analysis data bundle | 7.3 GB | Splits, embeddings, and assay inputs. Lets you retrain models and rebuild figures. |

The sequencing archive is deposited. **The analysis bundle is not uploaded yet, so its DOI
does not exist.** Until it does, that half has to be obtained directly.

Build the analysis bundle with `python tools/package_for_release.py --out-dir <path>`. The
`--no-fastq` flag is the default choice here, because the reads already ship as the archive
above. To see what it would include without building anything, add `--dry-run`.

## Setting up

The analysis bundle unpacks into two folders side by side:

    ToxicityFilter/     your clone of this repo, models included
    external_data/      the large files

Cloning names that first folder after the repo, so it is `ToxicityFilter/` unless you renamed
it. Nothing in the code cares what it is called — the scripts locate the repo by looking for
`data_paths.py` and `colors.py`, not by name. Substitute your own name below if it differs.

```bash
cd external_data
./setup_links.sh                        # makes 4 shortcuts; Figures 4b and 6a need them
export TOXFILTER_DATA_ROOT=$PWD/ToxFilter_data
export BITS_TO_BINDERS_DATA=$PWD/bits_to_binders_data

cd ../ToxicityFilter                    # your clone, whatever it is named
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt         # stage 00 also needs MMseqs2 on your PATH
```

Those two variables are all the configuration there is. `data_paths.py` reads them and finds
everything else on its own, so no file needs editing. A third variable,
`TOXFILTER_EXTERNAL_DATA`, points at the bundle root if you want to set it explicitly.

`requirements.txt` fixes the versions of `esm` and `plotnine` exactly, and keeps
`scikit-learn` and `numpy` inside a tested range, because the saved models were written with
those. Everything else installs at whatever version pip picks.

## What is in the analysis bundle

82 files, 7.3 GB.

| Folder | Size | What it is |
|---|---:|---|
| `ToxFilter_data/` | 7.3 GB | Nearly all of it. The train/test splits for 5 seeds, the table they were split from, the 50,000 UniRef sequences used as the "natural" class, the designs from BindCraft / BoltzGen / RFdiffusion3, the CAR-T transfer set, and the UMAP files. Each row carries its own 960-number embedding, which is where the size comes from. |
| `rescue_inputs/` | 47 MB | The two parent structures and metadata. The only way into the rescue pipeline. |
| `BaseSpace/` | 12 MB | The sequencing reference files, scripts, and sample lists. |
| `bits_to_binders_data/` | 5 MB | The label table that scripts 04 and 04b match against. |
| `supplemental/` | 103 KB | Prediction tables for one supplemental R plot. |

## What is left out

| Left out | Size | Why |
|---|---:|---|
| `train.csv`, `test.csv`, `Test_uniref.csv` in each splits folder | 5.7 GB | Nothing reads them. `train.csv` is just the three `Train_*.csv` files stuck together. |
| `outputs_model_training_0611/` | 18 GB | Rebuilt by rerunning training, and the finished models are in the repo. |

## Where you can start

The sequencing archive contains every intermediate step, so you can join the pipeline
wherever you like: raw reads, trimmed reads, alignments, or the final read counts.

The **read counts are already in the repo** (30 CSV files under
`R_scripts/Deseq2_pipeline/GSAF_data_7k/` and `GSAF_data_30k/`), which makes this the
quickest place to start:

```bash
cd R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426.R 7k
Rscript DESEQ2_pipeline_080426.R 30k
python promote_deseq2_labels.py            # compare your labels against the shipped ones
python promote_deseq2_labels.py --force    # use yours instead, and record that you did
```

You should get 7,330 rows with 2,032 toxic for 7k, and 29,957 with 2,200 for 30k.

To retrain the models from the splits:

```bash
python ToxNatFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
```

## What comes out the same, and what does not

| | |
|---|---|
| **Same every time** | Labels from the read counts. Predictions from the shipped models. Figure 4c. |
| **Different on purpose** | The sequence clustering step has no fixed random seed, so rerunning it splits the data differently (about 4.6% of sequences land in a different cluster) and models retrained on it will differ a little. Use the bundled splits to match the paper. |
| **Different** | The rescue pipeline samples sequences randomly, and the SHAP analysis has no fixed seed. The main result holds; the bottom of each list shuffles. |

`VERIFY_BUNDLE.md` has step-by-step checks. `PROVENANCE.md` in the repo maps every input to
every output.
