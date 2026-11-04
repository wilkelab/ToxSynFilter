# ToxSynFilter — reproduction data

The repo has the code and the 16 trained models. It doesn't have the big data files: the
train/test splits, the ESM-C embeddings, or the sequencing reads. Those are too large for git
and download separately.

You don't need any of it to score new sequences. The models ship in `models/ToxSynFilter_5seeds/` and
the finished figures in `paper/figures/`. The downloads below are for retraining, or for rebuilding
a figure from scratch.

## Two downloads

| Download | Size | Contents |
|---|---:|---|
| `NGS_raw_toxicity.tar.gz` | 18.2 GB | The whole sequencing stage, 30 samples. Rebuild the toxicity labels from the reads. `md5:d2943aa6fb1021b53e362c48d517d1a8`. No documented result depends on it — the DESeq2 stage reproduces from the per-sample counts tracked in `paper/data/` — so it is provenance, not a dependency. |
| Analysis data bundle | 7.2 GB unpacked | Splits, embeddings and assay inputs. Retrain models and rebuild figures. |

The sequencing archive is deposited; the analysis bundle has no public location yet, so for
now you build it yourself with the command below.

To build the analysis bundle yourself:

```bash
python paper/tools/package_for_release.py --out-dir <path> --no-fastq
tar -xzf <path>/external_data.tar.gz -C ..     # unpacks external_data/ beside your clone
```

Pass `--no-fastq`, since the reads already ship as the archive above. Add `--dry-run` to print
what it would include without writing anything. The build stages symlinks, so it needs disk
only for the tarball; extracting costs the full 7.2 GB again. It writes `MANIFEST.txt` with an
md5 per file, which is how you check an unpacked copy.

## Setup

The bundle unpacks next to your clone:

    ToxicityFilter/     your clone, models included
    external_data/      the big files

A plain `git clone` names that folder after the repository, so you'll get `ToxSynFilter/`
unless you rename it. The name doesn't matter to the code: `pip install -e .` records the
path to your clone, and `data_paths.REPO` is derived from where the installed module sits.
Substitute your own folder name in the commands below.

```bash
cd external_data
./setup_links.sh                        # makes 4 shortcuts; Figures 4a and 5b need them

cd ../ToxicityFilter                    # your clone, whatever it is named
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip if you have a GPU
pip install -e .                        # MMseqs2 must also be on your PATH (see below)
```

That is the whole configuration, because `data_paths.py` looks for the two data folders
inside `external_data/` beside the checkout. Put the bundle anywhere else and name it:

```bash
export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
export TOXFILTER_DATA_ROOT=$TOXFILTER_EXTERNAL_DATA/ToxFilter_data
export BITS_TO_BINDERS_DATA=$TOXFILTER_EXTERNAL_DATA/bits_to_binders_data
```

MMseqs2 must be on your PATH for every script that clusters sequences:
`data_prep/00_cluster_and_split.py` (stage 00, which builds the splits),
`train/02_train_natfilter_5class.py`, `naturalness_analysis/umap_before_after_clustering.py`,
`qc/aux_select_for_testing.py` and `paper/tools/cluster_downsample.sh`. Each shells out to `mmseqs`
itself, so a missing binary fails at run time rather than at import.

The DESeq2 step and the other Rscript panels need `Rscript` and the packages in
`paper/R_scripts/requirements-R.txt`; nothing else in the pipeline does.

`requirements.txt` pins `esm` and `plotnine` exactly and holds `scikit-learn` and `numpy` to
a tested range, since the saved models were written under those. Everything else takes
whatever pip resolves.

## What's in the bundle

83 staged files plus three generated helpers and `MANIFEST.txt`, 7.2 GB; 87 files unpacked.

| Folder | Size | What it is |
|---|---:|---|
| `ToxFilter_data/` | 7.1 GB | Almost all of it. Train/test splits for 5 seeds, the table they were split from, 50,000 UniRef sequences used as the natural class, designs from BindCraft / BoltzGen / RFdiffusion3, the CAR-T transfer set, and the UMAP files. Every row carries its own 960-number embedding, so the files are very wide. |
| `rescue_inputs/` | 67 MB | Entry points for the rescue pipeline: the three parent structures, the design metadata, stage 04's input FASTA, and both parent lists. `selected_parent_designs.csv` is what `02_select_parent_designs.py` picks (T01A1279/T01A1470); `selected_parent_designs_figure5.csv` is the published set (T01A1011/T01A1470), whose T01A1011 comes from a separate run and so is not returned by automatic selection. |
| `BaseSpace/` | 12 MB | Sequencing reference files, scripts and sample lists. |
| `bits_to_binders_data/` | 5 MB | The label table scripts 04 and 04b join against. |

## Data sources and attribution

- **UniRef50** supplies the 50,000 sequences of NatFilter's `uniref` class and the derived
  embeddings. UniProt data is released under CC BY 4.0, so any reuse of those rows or the
  embeddings built from them must cite UniProt. Record the UniRef50 release used.
- **The CAR-T transfer measurements** in `bits_to_binders_data/12k_all_results.csv`, and the
  per-seed predictions derived from them, were produced by a collaborator and are included
  with permission.
- **BindCraft parent structures** under `rescue_inputs/parent_structures/` are outputs of
  this project's own design campaign.
- `BaseSpace/.../scripts/count_fasta_occurences.py` comes from a separate lab repository and
  is redistributed here with permission.

Code in the repository is MIT (see `LICENSE`). The data in this bundle is not covered by
that licence; pick and state a data licence on the deposit record before publishing.

## What's not included

| Left out | Size | Why |
|---|---:|---|
| `train.csv`, `test.csv`, `Test_uniref.csv` in each splits folder | 5.7 GB | Nothing reads them. `train.csv` is the three `Train_*.csv` files concatenated. |
| `outputs_model_training_0611/` | 18 GB for a full run | Rerunning training rebuilds it. The metric tables the figures read are tracked under `paper/data/figure_inputs/model_training_0611/`, as are the finished models. |

## Where to start

The sequencing archive has every intermediate, so you can pick up at raw reads, trimmed
reads, alignments, or the final read counts.

The read counts are already in the repo, 30 CSVs under
`paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/` and `GSAF_data_30k/`, which makes them the quickest
starting point:

```bash
cd paper/R_scripts/Deseq2_pipeline
Rscript DESEQ2_pipeline_080426.R 7k
Rscript DESEQ2_pipeline_080426.R 30k
python promote_deseq2_labels.py            # compare your labels against the shipped ones
python promote_deseq2_labels.py --force    # use yours instead, and record that you did
```

You should get 7,330 rows with 2,032 toxic for 7k, and 29,957 with 2,200 for 30k.

To retrain from the splits:

```bash
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --seeds 5132030 --dry-run
```

## Reproducibility

| | |
|---|---|
| **Identical** | Labels from the read counts, predictions from the shipped models, and Figure 4b. |
| **Different by design** | The clustering step has no fixed random seed, so rerunning it splits the data differently. About 4.6% of sequences land in a different cluster, and models retrained on that split come out slightly different. Use the bundled splits to match the paper. |
| **Different** | The rescue pipeline samples sequences at random, and the SHAP analysis has no fixed seed. Top results are stable, the tails reorder. |

`VERIFY_BUNDLE.md` has checks you can run. `PROVENANCE.md` maps every input to every output.
