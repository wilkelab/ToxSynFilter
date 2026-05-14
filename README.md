# ToxicityFilter

Double-filter pipeline for screening BindCraft protein binder designs before
in-vitro testing. Classifies designs as (1) non-toxic (ToxFilter) and
(2) natural-binder–like (NatFilter), using ESMC embeddings → PCA → SVM/MLP.
Paper in preparation.

## Pipeline (`holdoutDoubleFilter_revamped/`)

```
00_cluster_and_split.py        MMseqs2 homology-aware train/test split + sentinel holdout
01_train_toxfilter.py          OOF GridSearchCV for BC and meta ToxFilter heads
01b_crosscheck_toxfilter.py    Cross-apply trained heads to both test splits (sanity check)
02_train_natfilter.py          3-class NatFilter (bindcraft / metagenomic / uniref)
03_combined_inference.py       BC-ToxFilter + NatFilter on the test set
04_predict_leah.py             Apply trained ToxFilter to the Leah-12k embeddings
04b_predict_leah_double_filter.py  Same, but with NatFilter pass requirement
aux_*.py                       Plots, seed-sensitivity, supplementary analyses
```

Each script has a docstring with full usage; below is the minimum to run end-to-end.

## Quickstart

```bash
cd holdoutDoubleFilter_revamped

python 00_cluster_and_split.py            # writes splits to ToxFilter_data/
python 01_train_toxfilter.py --head both  # trains BC + meta ToxFilters
python 02_train_natfilter.py              # trains NatFilter
python 03_combined_inference.py           # combined-filter results on test set
```

## Conventions

- **Embeddings**: 960-dim ESMC mean-pool, columns `column_0` … `column_959`
- **Toxicity label**: `0` = nontoxic, `1` = toxic
- **ID prefixes**: `T0*` → bindcraft, `UniRef50_*` → uniref, else metagenomic
- **Splits**: live outside the repo at `/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513/`
- **Models**: `models/holdoutDoubleFilter_revamped_*/`
- **Outputs**: `outputs_*/` directories (gitignored)

## Reproducibility note

`00_cluster_and_split.py` uses multi-threaded MMseqs2, which is non-deterministic
across runs (different cluster representatives → different train/test partitions).
The script refuses to overwrite an existing splits directory unless `--force`
is passed. Treat the splits directory as a frozen artifact; downstream scripts
are deterministic given fixed splits.

## Repo layout

```
holdoutDoubleFilter_revamped/  Active pipeline (see above)
holdoutDoubleFilter/           Original paper-version pipeline (legacy)
PropertyAnalysis/              Physicochemical metrics and figures
NaturalnessClassification/     UMAP / embedding visualizations
Leah_classifier/               Leah-specific ToxFilter training
models/                        Saved .pkl bundles
data/                          DESeq2 CSVs and small reference data
_archive/                      Superseded scripts and prior runs
colors.py                      Shared plot palette
```
