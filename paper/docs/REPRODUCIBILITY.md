# ToxSynFilter — reproducing the paper

Commands to rebuild the paper's numbers and figures, in the order you would run them.
Nothing here is byte-for-byte reproducible: the clustering step runs MMseqs2 without a fixed
seed, so a fresh run of it splits the data differently. The conclusions reproduce; the exact
model fits and image bytes do not. See [What matches](#what-matches-and-what-does-not).

## 1 · Install

```bash
git clone --depth 1 https://github.com/Doug-Chang/ToxSynFilter.git
cd ToxSynFilter
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Most figures redraw straight from the clone. Everything else needs the data bundle from
Zenodo ([doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544)), unpacked
*beside* the clone, not inside it:

```bash
tar -xzf ToxSynFilter_large_data.tar.gz -C ..        # creates ../ToxSynFilter_large_data/
(cd ../ToxSynFilter_large_data && ./setup_links.sh)  # links the 4 embedding dirs into place
export TOXFILTER_STRICT_BUNDLE=1                     # only once the bundle is unpacked
```

Scripts find the bundle themselves through `src/data_paths.py`; there is nothing else to
configure. `MANIFEST.txt` in the bundle has an md5 and byte count per file — worth checking,
because a truncated CSV reads fine and only shows up later as wrong numbers.

Also needed, depending on how far you go:

- `mmseqs` on `PATH` for anything that clusters sequences. Each script shells out to it, so a
  missing binary fails partway through the run rather than at import.
- `Rscript` plus `paper/R_scripts/requirements-R.txt` for the DESeq2 labels and the R panels.
- A GPU only for ESM-C embedding and the resurfacing pipeline. Everything else is CPU.

## 2 · Check your copy before trusting any number

**The train/test split is clean** — no test sequence shares an MMseqs2 cluster with a
training sequence (clusters cut at 30% identity over 80% coverage). Anything but zero here
means the scores are inflated.

```bash
python - <<'EOF'
import polars as pl
from data_paths import CANONICAL_SPLITS as S
cols = ["ID", "source_class", "cluster_rep", "split"]
tr = pl.concat([pl.read_csv(S / f"Train_{s}.csv", columns=cols)
                for s in ["bindcraft", "metagenomic", "uniref"]])
te = pl.read_csv(S / "Test_combined.csv", columns=cols)
print("train rows", tr.height, " test rows", te.height)
print("ID overlap          :", len(set(tr["ID"]) & set(te["ID"])))
print("cluster_rep overlap :", len(set(tr["cluster_rep"]) & set(te["cluster_rep"])))
sent = {"t08a0445", "t08a0263", "t08a0152", "t03a0593"}
allids = {i.lower() for i in tr["ID"]} | {i.lower() for i in te["ID"]}
print("sentinels leaked in :", sorted(sent & allids))
EOF
# train rows 67996  test rows 16938
# ID overlap          : 0
# cluster_rep overlap : 0
# sentinels leaked in : []
```

**The models give their published answers** — CPU, about 5 minutes.

```bash
cd ToxSynFilterPipeline
CUDA_VISIBLE_DEVICES="" python inference/03_combined_inference.py \
  --bc-tox-model ../models/ToxSynFilter_5seeds/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/ToxSynFilter_5seeds/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
# group,n,bindcraft,metagenomic,uniref
# double_pass,15340,13,5409,9918
# nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

Different counts mean your splits or models are not the ones this project shipped. The
scikit-learn version warning is expected and changes no answer.

Compare the CSV, not the console. These counts use the plain-argmax naturalness rule, while
the same run writes a second copy under `--output-dir-thresh` using the relaxed rule that the
published figures read. The last summary block printed to the terminal is that relaxed copy,
so its numbers differ from the file above.

## 3 · Rebuild the figures

One script does all of it. Pick how much it recomputes; you do not have to run the cheaper
ones first.

```bash
# What can run on this machine? Executes nothing.
bash paper/tools/render_all_figures.sh --check --heavy

# Minutes. Redraws every panel from the tables already in the repo. Recomputes nothing.
# Without the bundle, the panels that read the external splits, embeddings or rescue caches
# report BLOCKED and keep their tracked copies; the rest still redraw.
bash paper/tools/render_all_figures.sh --run

# Hours, needs the bundle. Adds the 30k DESeq2 labels and 5-seed inference.
bash paper/tools/render_all_figures.sh --run --full

# Hours, needs the bundle, run it under tmux. Adds model training and the hyperparameter
# ablation, so its panels will not match the paper exactly.
bash paper/tools/render_all_figures.sh --run --heavy
```

The script calls each step it can run a **target**, and `--list` prints all of them with the
directory each one runs in. Naming a target runs just that one, however expensive it is:

```bash
bash paper/tools/render_all_figures.sh --run ablation
```

Things worth knowing before you read the output:

- `BLOCKED` means a missing input file, usually the bundle. `FAILED` means the step ran and
  returned non-zero. `vennunan` and `seedsens` report `NEEDS RUN` on a fresh clone, because
  they read another step's output rather than anything you can download; neither draws a
  published panel.
- Six targets would overwrite a published value, so they print `SKIPPED` unless you pass
  `--allow-destructive`: `cluster_split`, `natfilter_5class`, `umapsweep_full`, `1c`,
  `shap_full`, `4a_cache`. Re-clustering is the one that actually moves the paper's numbers.
- Panels that nothing rebuilds stay as the tracked copies in `paper/figures/supplemental/`,
  so the gallery is complete either way.
- A `--run` copies finished panels into the galleries at the end. `--collect-only` copies
  without re-running anything, and
  `python paper/figures/scripts/collect_figures.py --check` reports staleness and copies
  nothing.

Nothing above re-embeds sequences (see [From scratch](#4--from-scratch-gpu)) or re-runs the
SolubleMPNN resurfacing behind Figure 5. The rescue targets only redraw that pipeline's stored
output, so those Figure 5 panels always plot the published run. Resurfacing has its own
instructions:
[bindcraft_rescue_pipeline/README.md](../../ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).

Single figures and single panels run directly:

```bash
python paper/figures/figure3.py         # one whole figure
python paper/figures/fig3/panel_3d.py   # one panel of it
```

[FIGURES.md](FIGURES.md) maps each panel to its script, its input and the directory it must
run from. Panels 3e and 4b carry the double-filter and naturalness results.

## 4 · From scratch (GPU)

Starting from sequences instead of stored embeddings. Steps 2 and 3 need a GPU; the rest is
CPU. Resurfacing is out of scope — see the rescue README above.

```bash
# 1 · DESeq2 on the read counts, which is what labels a sequence toxic.
(cd paper/R_scripts/Deseq2_pipeline && Rscript DESEQ2_pipeline_080426.R 7k \
  && Rscript DESEQ2_pipeline_080426.R 30k && python promote_deseq2_labels.py --force)
# Expect 7,330 rows with 2,032 toxic (7k) and 29,957 with 2,200 (30k).

# 2 · Join labels to sequences and embed with ESM-C. The output is datestamped, so put it
#     where the downstream scripts look, keeping the shipped file alongside.
M=$(python -c 'from data_paths import DF_ORIGINAL; print(DF_ORIGINAL.parent)')
STAMP=$(date +%Y%m%d)
python ToxSynFilterPipeline/data_prep/00_consolidate_data.py --device cuda:0
mv -n "$M/df_original_mfix0603.csv" "$M/df_original_mfix0603.shipped.csv"
mv "$M/df_original_$STAMP.csv" "$M/df_original_mfix0603.csv"

# 3 · Re-embed the other sequence sets the pipeline reads.
bash paper/tools/embed_all.sh --run --force --device cuda:0 \
  uniref joint_bindcraft joint_boltzgen joint_rfdiffusion3
python ToxSynFilterPipeline/data_prep/prepare_leah_embeddings.py --device cuda:0 --force

# 4 · Cluster, split and train all five seeds. --n-jobs defaults to 48, where the
#     orchestrator estimates ~1.5 h; each fit holds ~2 GB, so peak memory is n_jobs x 2 GB.
#     --force overwrites the Zenodo-versioned splits; drop it to train on the shipped ones.
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --force --n-jobs 32

# 5 · The 5-class NatFilter and the UMAP analyses. Needs mmseqs on PATH. Both are unseeded
#     by design — they rebuild the analysis, not the published coordinates.
python ToxSynFilterPipeline/data_prep/aux_build_5class_embeddings_mfix.py
bash paper/tools/render_all_figures.sh --run --allow-destructive \
  natfilter_5class umapsweep_full 4a_cache umapclust natgen

# 6 · Inference and panels (may run overnight), then publish your run's tables and redraw
#     from them. The second render is panels only, so it takes minutes.
bash paper/tools/render_all_figures.sh --run --heavy
python paper/tools/export_figure_tables.py --panel all
bash paper/tools/render_all_figures.sh --run
```

**Do not skip the `export_figure_tables.py` line in step 6.** Every panel reads a tracked
table under `paper/data/figure_inputs/`, and that script is the only thing that refreshes
them. Skip it and the figures redraw the shipped tables: a full retrain changes nothing on
the page and nothing warns you. It has to run between the two renders, because two of the
inputs it reads (`untested_full` and `suppnomp`) are only produced by the `--heavy` pass,
and the panels then have to be redrawn from the tables it wrote. `--panel training` covers
the 25 per-seed tables behind panels 3b, 3c and the two training-curve supplementals;
`--panel all` covers those and the rest. It names any stage you have not re-run rather than
leaving it silently stale.

To sanity-check your own embeddings rather than replace the shipped ones, embed one file and
compare against the shipped copy on relative L2 error: below 1e-4 is a match, ~2e-6 is just
multi-threaded CPU summation order, and ~5e-3 means the ESM-C weights loaded at full float32
instead of the bfloat16 rounding `embed_sequences.py` pins.

## 5 · Running one stage by hand

The commands above already cover these. This is the by-hand version for when you want a
single stage. Every intermediate is in the sequencing archive, so you can start from raw
reads, trimmed reads, alignments or final read counts — but the read counts are already in
the repo, as 30 CSVs under `paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/` and
`GSAF_data_30k/`, which makes them the quickest starting point.

```bash
# Toxicity labels from the read counts. Needs R and DESeq2.
(cd paper/R_scripts/Deseq2_pipeline \
  && Rscript DESEQ2_pipeline_080426.R 7k \
  && Rscript DESEQ2_pipeline_080426.R 30k \
  && python promote_deseq2_labels.py)   # compares label sets; --force replaces them

# Inference on the stored test and CAR-T embeddings.
python ToxSynFilterPipeline/inference/03_combined_inference.py
python ToxSynFilterPipeline/inference/04_predict_leah.py

# Training. Run under tmux. The orchestrator skips a stage whose output files exist, which
# is not a freshness check: after changing inputs or settings, pass --force.
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py
```

Embedding and splitting are in [From scratch](#4--from-scratch-gpu). The orchestrator splits
the data itself, so the only reason to call `00_cluster_and_split.py` directly is to inspect a
split without disturbing the one training uses: run alone it writes to
`data_paths.STANDALONE_SPLITS_SINK` (`splits_standalone_run/`), which nothing else reads.

## What's in the bundle

89 files, 7.2 GB unpacked: 87 data files, `MANIFEST.txt` and `setup_links.sh`.

| Folder | Size | What it is |
|---|---:|---|
| `ToxFilter_data/` | 7.1 GB | Almost all of it. Train/test splits for 5 seeds, the table they were split from, 50,000 UniRef sequences used as the natural class, designs from BindCraft / BoltzGen / RFdiffusion3, the CAR-T transfer set, and the UMAP files. Every row carries its own 960-number embedding, so the files are very wide. |
| `rescue_inputs/` | 67 MB | Entry points for the rescue pipeline: the three parent structures, the design metadata, stage 04's input FASTA, and both parent lists. `selected_parent_designs.csv` is what `02_select_parent_designs.py` picks (T01A1279/T01A1470); `selected_parent_designs_figure5.csv` is the published set (T01A1011/T01A1470), whose T01A1011 comes from a separate run and so is not returned by automatic selection. |
| `BaseSpace/` | 12 MB | Sequencing reference files, scripts and sample lists. |
| `bits_to_binders_data/` | 5 MB | The label table scripts 04 and 04b join against. |

## What matches and what does not

| | |
|---|---|
| **Identical** | Labels from the read counts, predictions from the shipped models, and Figure 4b. |
| **Different by design** | The clustering step has no fixed random seed, so rerunning it splits the data differently. About 4.6% of sequences land in a different cluster, and models retrained on that split come out slightly different. Use the bundled splits to match the paper. |
| **Different** | The rescue pipeline samples sequences at random, and the SHAP analysis has no fixed seed. Top results are stable, the tails reorder. |

`PROVENANCE.md` maps every input to every output.
