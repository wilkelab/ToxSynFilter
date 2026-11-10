# ToxSynFilter — reproducing the paper

This document contains instructions to reproduce results and figures from the paper. Not all is reproducible byte-by-byte, because some steps include non-deterministic processes such as unseeded mmseqs2. Most will be the same, and some variability could exist. See [What matches](#what-matches-and-what-does-not).

## 1 · Install

```bash
# If you haven't done already, run the below code
git clone --depth 1 https://github.com/Doug-Chang/ToxSynFilter.git
cd ToxSynFilter
uv sync
```

[uv](https://docs.astral.sh/uv/getting-started/installation/) installs the exact versions in
`uv.lock`, which is the closest this repository gets to the environment the numbers came from,
so prefer it for reproduction and prefix the commands below with `uv run`. Without uv, pip
resolves afresh and may land on newer releases than the ones that produced the figures:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Any Python 3.11 or newer works. `.python-version` pins 3.13 for uv; pyenv and similar
managers read it too, so a pyenv `python3` needs 3.13 installed, or delete the file.

Most figures redraw straight from the clone. Everything else needs the data bundle from
Zenodo ([doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544)), unpacked
*beside* the clone, not inside it:

```bash
#assuming you're in ToxSynFilter/
tar -xzf ../ToxSynFilter_large_data.tar.gz -C ..        # creates ../ToxSynFilter_large_data/
(cd ../ToxSynFilter_large_data && ./setup_links.sh)  # links the 4 embedding dirs into place
export TOXFILTER_STRICT_BUNDLE=1                     # only once the bundle is unpacked
```

Scripts find the bundle themselves through `src/data_paths.py`; for everything in this
document there is nothing else to configure. The rescue pipeline is the exception: it
writes run output, and takes two external tools, so it has its own environment variables.
They are listed in its README, linked from step 3.

Also needed, depending on how far you reproduce the pipeline:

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

One script does all of it. You can pick how much it recomputes and you do not have to run the cheaper ones first.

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
That README is laid out in three tiers: redraw the panels from a bare clone, re-run the double
filter over the published variants from the bundle on CPU, or install LigandMPNN and BindCraft and
run the resurfacing, AF2 re-folding and PyRosetta scoring yourself. Only the third needs a GPU.

Single figures and single panels run directly:

```bash
python paper/figures/figure3.py         # one whole figure
python paper/figures/fig3/panel_3d.py   # one panel of it
```

[FIGURES.md](FIGURES.md) maps each panel to its script, its input and the directory it must
run from. Panels 3e and 4b carry the double-filter and naturalness results.

## 4 · From scratch (GPU)

Starting from sequences instead of stored embeddings. Steps 2 and 3 need a GPU, the rest is
CPU. Resurfacing is out of scope — see the rescue README above. Steps 4 and 5 are unseeded
(MMseqs2 clustering, the 5-class matrix, the UMAP sweep caches, SHAP), so they move the
published values rather than reproduce them.

```bash
# 1 · toxicity labels from the read counts
(cd paper/R_scripts/Deseq2_pipeline && Rscript DESEQ2_pipeline_080426.R 7k \
  && Rscript DESEQ2_pipeline_080426.R 30k && python promote_deseq2_labels.py --force)

# 2 · join labels to sequences and embed; --output pins the name downstream scripts read.
#     The script unlinks that output first, so back it up or a crash mid-run loses DF_ORIGINAL.
M=$(python -c 'from data_paths import DF_ORIGINAL; print(DF_ORIGINAL)')
cp -pn "$M" "${M%.csv}.shipped.csv" && \
python ToxSynFilterPipeline/data_prep/00_consolidate_data.py --device cuda:0 --output "$M"

# 3 · re-embed the remaining datasets
bash paper/tools/embed_all.sh --run --force --device cuda:0 \
  uniref joint_bindcraft joint_boltzgen joint_rfdiffusion3
python ToxSynFilterPipeline/data_prep/prepare_leah_embeddings.py --device cuda:0 --force

# 4 · split and train all five seeds, ~24 h at 32 cores. --force re-clusters, overwriting the
#     bundle's shipped splits; add --skip-step 00_cluster_and_split to train on those instead.
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --force --n-jobs 32

# 5 · the 5-class NatFilter and the UMAP arm. Needs MMseqs2 on PATH.
python ToxSynFilterPipeline/data_prep/aux_build_5class_embeddings_mfix.py
bash paper/tools/render_all_figures.sh --run --allow-destructive \
  natfilter_5class umapsweep_full 4a_cache umapclust natgen

# 6 · inference (may run overnight), then publish your run's tables and redraw from them
#     (panels only, minutes). The order matters — see the warning below. --heavy re-invokes
#     step 4's orchestrator, but every output is already on disk, so it skips instead of retraining.
#     The new work here is the inference targets and the hyperparameter ablation.
bash paper/tools/render_all_figures.sh --run --heavy
python paper/tools/export_figure_tables.py --panel all
bash paper/tools/render_all_figures.sh --run

# 7 · the four producers no target runs. FIGURES.md lists them, their panels, and which copy
#     of a script belongs to which plate.

# 7a · monoculture tidy chain. These overwrite TRACKED tables, so the git diff is the check.
cd paper/validation/monoculture/Plotting_monoculture
python tidy_monoculture_od.py                        # metagenomic trial 2
python RFD3/tidy_monoculture_od.py                   # RFd3
python RFD3/tidy_monoculture_od.py --od "BC/bc trial 1 2.csv" --outdir BC --prefix bc_monoculture_od
python RFD3/tidy_monoculture_od.py --od "BoltzGen/boltzgen trial 1 2 toxfilter.csv" --outdir BoltzGen --prefix boltzgen_monoculture_od
python RFD3/tidy_monoculture_od.py --od "LEAH/LEAH trial 1 2.csv" --outdir LEAH --prefix leah_monoculture_od
python combine_trials.py        # also reads the trial-1 table, which no script produces
cd ../../../..
git diff --stat paper/validation/monoculture         # expect empty; any diff is a real difference

# 7b · UMAP lookalikes
python ToxSynFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py --report-only
for S in 0 1 2 3 4 5 6 7 8 9; do
  python ToxSynFilterPipeline/naturalness_analysis/summarize_overlap_report.py \
    --report-csv "ToxSynFilterPipeline/outputs/neighbors_sweep/umap_overlap_report_nn15_rs${S}.csv" \
    --out-suffix "_nn15_rs${S}"
done
python ToxSynFilterPipeline/naturalness_analysis/analyze_lookalike_toxicity.py

# 7c/7d · open each notebook and run every cell. CPU: the pll_*.csv scores are tracked, so the
#         GPU scoring is skippable. esmc_pll_vs_natfilter MUST follow step 6 — it reads that
#         run's predictions_per_seed.csv, and without it raises partway, writing no panel.
#   paper/PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb
#   paper/PropertyAnalysis/esmc_pll_vs_natfilter.ipynb

# 8 · the only check that reports a panel nobody rebuilt
python paper/figures/scripts/collect_figures.py --check
```

**Do not skip `export_figure_tables.py`.** It is the only thing that refreshes the tracked
tables under `paper/data/figure_inputs/` that every panel renders from: skip it and a full
retrain changes nothing on the page, with no warning. It has to sit between the two renders,
because two of the inputs it reads (`untested_full`, `suppnomp`) exist only after `--heavy`.

**Step 7 is not optional for a full reproduction.** `render_all_figures.sh` reports on targets,
not panels, so nothing flags those four producers; step 8 is the audit.

To check your own embeddings rather than replace the shipped ones, embed one file and compare
with the shipped copy on relative L2 error: below 1e-4 is a match, ~2e-6 is multi-threaded CPU
summation order, ~5e-3 means ESM-C loaded at full float32 instead of the bfloat16 rounding
`embed_sequences.py` pins.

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
| `rescue_inputs/` | 67 MB | Entry points for the rescue pipeline: the three parent structures, the design metadata, stage 04's input FASTA, and both parent lists. `selected_parent_designs.csv` is what `02_select_parent_designs.py --top-n` picks (T01A1279/T01A1470); `selected_parent_designs_figure5.csv` is the published set (T01A1011/T01A1470), which a bare stage-02 run now writes — its T01A1011 comes from a separate run and so is not returned by automatic selection. |
| `BaseSpace/` | 12 MB | Sequencing reference files, scripts and sample lists. |
| `bits_to_binders_data/` | 5 MB | The label table scripts 04 and 04b join against. |

## What matches and what does not

| | |
|---|---|
| **Identical** | Labels from the read counts, predictions from the shipped models, and Figure 4b. |
| **Different by design** | The clustering step has no fixed random seed, so rerunning it splits the data differently. |
| **Different** | The rescue pipeline samples sequences at random, and the SHAP analysis has no fixed seed. Top results are stable, the tails reorder. |

`PROVENANCE.md` maps every input to every output.
