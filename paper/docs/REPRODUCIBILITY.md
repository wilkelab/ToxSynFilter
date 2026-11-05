# ToxSynFilter — reproducing the paper

This document contains instructions to reproduce results and figures from the paper. Not all is reproducible byte-by-byte, because some steps include non-deterministic processes such as unseeded mmseqs2. Most will be the same, and some variability could exist.

After accessing the Zenodo datasets [doi:10.5281/zenodo.21842544](https://doi.org/10.5281/zenodo.21842544):

Only `ToxSynFilter_large_data.tar.gz` is needed to rebuild the figures; download it and unpack it beside your clone:

```bash
tar -xzf ToxSynFilter_large_data.tar.gz -C ..     # unpacks ToxSynFilter_large_data/ beside your clone
```

so that

    ToxSynFilter/                 repo, models included
    ToxSynFilter_large_data/      larger files

## Setup

**Following steps assume that the repo is installed first.** 

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                     
```

**Point the scripts at the Zenodo data.**

```bash
(cd ../ToxSynFilter_large_data && ./setup_links.sh)   # 4 shortcuts into embeddings_PCA_UMAP_mfix/
[ -d ../ToxSynFilter_large_data ] \
  && export TOXFILTER_STRICT_BUNDLE=1                 # only with a bundle unpacked
```

Nine paths carry a second location, on the machine that built the bundle.
`TOXFILTER_STRICT_BUNDLE=1` switches that fallback off, so a missing file names the bundle
entry you are short of rather than a path in a stranger's home directory. The guard matters:
set it with no bundle unpacked and all nine point at a directory that does not exist, which
reads as missing data rather than a missing bundle.

Do not skip `setup_links.sh`. Figure 4a and the UMAP sweep read that directory by name, but
`02_train_natfilter_5class.py:255` **globs** it — `sorted(emb_dir.glob("*.csv"))`. Without the
links only 2 of its 6 class files are present, so the 5-class model trains on 2 classes and
exits 0. Nothing downstream can tell.

**MMseqs2 must be on your PATH for every script that clusters sequences:**
`data_prep/00_cluster_and_split.py` (stage 00, which builds the splits),
`train/02_train_natfilter_5class.py`, `naturalness_analysis/umap_before_after_clustering.py`,
`qc/aux_select_for_testing.py` and `paper/tools/cluster_downsample.sh`. Each shells out to `mmseqs`
itself, so a missing binary fails at run time rather than at import.

The DESeq2 step and the other Rscript panels need `Rscript` and the packages in
`paper/R_scripts/requirements-R.txt`.

## How deep do you want to go

Three depths. Pick one; you do not need to run the shallower ones first.

| | Recomputes | Needs | Roughly |
|---|---|---|---|
| **1 · Panels** | nothing; draws the stored tables | the clone; the bundle only for panels 2a and 5b | minutes |
| **2 · Analysis** | the 30k DESeq2 labels and 5-seed inference | the bundle | hours |
| **3 · Models** | training and the hyperparameter ablation | the bundle | hours, and **it will not match the paper exactly** |

One script covers all three; the flags are the depth:

```bash
bash paper/tools/render_all_figures.sh --check --heavy   # runs nothing; what is possible here
bash paper/tools/render_all_figures.sh --run             # 1 · panels from the stored tables
bash paper/tools/render_all_figures.sh --run --full      # 2 · + 30k DESeq2 and 5-seed inference
bash paper/tools/render_all_figures.sh --run --heavy     # 3 · + training (use tmux)
```

46 targets: 34 selected at depth 1, 38 at depth 2, 44 at depth 3 (`--heavy` implies `--full`).
Naming a target runs it whatever its tier.

**No depth re-embeds nor run the SolubleMPNN resurfacing pipeline.**

- **Embeddings** If you want to freshly embed ESM-C embeddings, follow the **"From scratch"** section below.

- **Resurfacing** (SolubleMPNN variant generation, then AlphaFold2 and PyRosetta validation)
  is a separate workflow with its own instructions:
  [bindcraft_rescue_pipeline/README.md](../../ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).
  The runner's rescue targets only redraw its stored output, so the Figure 5 panels you get
  are plots of the published run, whatever else you rebuild.

## From scratch

Starting from sequences rather than from stored embeddings. Steps 2 and 3 need a GPU; the
rest is CPU. The SolubleMPNN resurfacing pipeline is the only thing out of scope — see
[the rescue README](../../ToxSynFilterPipeline/bindcraft_rescue_pipeline/README.md).

```bash
# 1 · labels — optional, the tracked copies already ship. promote_deseq2_labels.py only
#     COMPARES without --force, so step 2 would consume the shipped labels either way.
#     Both targets are tracked, so --force is recoverable with git restore.
(cd paper/R_scripts/Deseq2_pipeline && Rscript DESEQ2_pipeline_080426.R 7k \
  && Rscript DESEQ2_pipeline_080426.R 30k && python promote_deseq2_labels.py --force)

# 2 · the training table: consolidate, then embed as the last step. It writes
#     df_original_<YYYYMMDD>.csv and step 4 reads the fixed name, so adopt your run — but
#     set the shipped table aside first. It is outside git; only the bundle has a copy.
#     Capture STAMP before the run: the script stamps at start, and a run crossing
#     midnight would leave the mv looking for a file that was never written.
M=$(python -c 'from data_paths import DF_ORIGINAL; print(DF_ORIGINAL.parent)')
STAMP=$(date +%Y%m%d)
python ToxSynFilterPipeline/data_prep/00_consolidate_data.py --device cuda:0
mv -n "$M/df_original_mfix0603.csv" "$M/df_original_mfix0603.shipped.csv"
mv "$M/df_original_$STAMP.csv" "$M/df_original_mfix0603.csv"

# 3 · re-embed the four sets the pipeline consumes. Name them: --all also selects
#     rescue_variants, whose shipped embeddings are authoritative and are deliberately
#     NOT in the bundle, so --force would delete them unrecoverably. uniref is a
#     training input here, not an inference set — 00_cluster_and_split splits it.
#     The 12k CAR-T set has its own producer: embed_all cannot do the mpnn_used split.
bash paper/tools/embed_all.sh --run --force --device cuda:0 \
  uniref joint_bindcraft joint_boltzgen joint_rfdiffusion3
python ToxSynFilterPipeline/data_prep/prepare_leah_embeddings.py --device cuda:0 --force

# 4 · split and train all five seeds. --n-jobs defaults to 48 and each parallel fit
#     holds a ~2 GB cache, so 48 wants ~96 GB. Pick your free cores deliberately;
#     ~1.5 h at 48, longer below that.
NJ=16
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --force --n-jobs "$NJ"

# 5 · the 5-class NatFilter and the UMAP arm. Needs MMseqs2 on PATH. Check the builder
#     FIRST: it has no flags, and reads two files from an archive path hardcoded at its
#     line 25. It rewrites GSAF_bindcraft.csv BEFORE linking, so a missing source leaves
#     embeddings_PCA_UMAP_mfix/ half-rebuilt and exits 1 — and the next command then
#     trains on mixed vintages without complaining. Stop if this one fails.
sed -n 25p ToxSynFilterPipeline/data_prep/aux_build_5class_embeddings_mfix.py
python ToxSynFilterPipeline/data_prep/aux_build_5class_embeddings_mfix.py
bash paper/tools/render_all_figures.sh --run --allow-destructive \
  natfilter_5class umapsweep_full 4a_cache umapclust natgen

# 6 · inference and panels (may run overnight), then publish your run's tables and
#     redraw from them. The second pass is the cheap tier: panels only, minutes.
bash paper/tools/render_all_figures.sh --run --heavy
python paper/tools/export_figure_tables.py --panel all
bash paper/tools/render_all_figures.sh --run
```

Step 2 datestamps its output, so the script never overwrites the shipped table — but the
rename above does, which is why it sets the original aside as `df_original_mfix0603.shipped.csv`
first. `mv -n` refuses to clobber, so a second run leaves that backup untouched. Step 4 reads the fixed
name `df_original_mfix0603.csv` and **nothing checks which table it read**, so without the
rename above you would train on the old one and see no warning. Step 4 runs
`00_cluster_and_split.py` itself, once per seed — you never call the split step by hand.

Step 4 also runs inference: `03_combined_inference`, `04_predict_leah` and
`04b_predict_leah_double_filter`, once per seed
([orchestrate_seed_sensitivity.py:352-386](../../ToxSynFilterPipeline/orchestrate_seed_sensitivity.py)).
You never call those by hand.

**Step 5 is unseeded in two places, by design.** `natfilter_5class` calls `mmseqs easy-cluster`
inside the trainer and `umapsweep_full` refits every UMAP in the sweep, so neither reproduces
the published coordinates — they rebuild the analysis, not the figure. `4a_cache` is seeded and
does reproduce, but it fits only on a first-ever run and then prefers its cache with no
freshness check, so delete `umap_coords_cache.csv` to force a refit.

**Step 6 publishes in the middle for a reason.** Most of what `export_figure_tables.py`
reads comes from step 4, but two slow-tier targets only run in the `--heavy` pass:
`untested_full` feeds `--panel untested`, and `suppnomp` writes the `04_LEAH_no_mpnn`
table inside `--panel training`. So the publisher cannot run first, and the panels have to
be redrawn afterwards from the tables it wrote. Every panel reads a tracked table under
`paper/data/figure_inputs/`, and `export_figure_tables.py` is the only thing that refreshes
them. `--panel training` republishes the 25 per-seed tables behind panels 3b, 3c and the two
training-curve supplementals; `--panel all` covers those and the rest. Skip this step and the
figures redraw the shipped tables, so a full retrain changes nothing on the page and nothing
warns you. The publisher names any stage you have not re-run instead of leaving it silently
stale.

**Step 4 with `--force` overwrites the bundled splits** at
`$TOXFILTER_DATA_ROOT/splits_mfix0611_seed<seed>`, and those live outside the repo, so git
cannot bring them back — only another download can. Drop `--force` to train on the splits as
shipped.

To check your own embeddings rather than replace them, re-embed one artifact and compare on
**relative L2, never cosine**: under 1e-4 is a match, ~2e-6 is multi-threaded CPU reduction
order, and ~5e-3 means the weights loaded at full float32 instead of the bfloat16 rounding
`embed_sequences.py` pins.

## What the runner leaves alone

Six targets would overwrite a published value, so whenever a depth selects one it prints
`SKIPPED` instead of running, unless you add `--allow-destructive`: `cluster_split`,
`natfilter_5class`, `umapsweep_full`, `1c`, `shap_full`, `4a_cache`. Depth 2 reaches `1c` and
`4a_cache`, which is why it rebuilds only the 30k labels — `1c` is the 7k arm. Depth 3 reaches
the rest, so it does not re-cluster. Embedding is not a target at all — see
[From scratch](#from-scratch).

Re-clustering is the one step that moves the paper's numbers, because MMseqs2 runs unseeded;
the train/test partition itself is seeded (`00_cluster_and_split.py:20`). Stay on the bundled
splits to match the paper.

`vennunan` and `seedsens` print `NEEDS RUN`: QC targets that read another target's output, so
no download satisfies them. Expected on a fresh clone, and neither draws a published panel.

Panels no depth rebuilds stay as the tracked copies in `paper/figures/supplemental/`, so the
gallery is complete either way.

## Reading the report

`BLOCKED` is a missing input; `FAILED` is a target that ran and returned non-zero. `--list`
gives every target's tier and `cwd`, and ends with what the runner does not draw: three
schematics, two notebooks and the UMAP lookalike chain.

A `--run` collects panels into the galleries when it ends. `--collect-only` collects without
re-running a producer; `python paper/figures/scripts/collect_figures.py --check` reports
staleness and copies nothing.

```bash
python paper/figures/figure3.py         # one whole figure
python paper/figures/fig3/panel_3d.py   # one panel of it
```

[FIGURES.md](FIGURES.md) maps each panel to its script, input and `cwd`. Panels 3e and 4b
carry the double-filter and naturalness results.

## 2 and 3 · One stage at a time

The runner flags above already run these stages. The commands here are the by-hand version,
for when you want a single stage rather than a whole depth. Each is labelled with the target
that covers it.

The sequencing archive has every intermediate, so you can pick up at raw reads, trimmed
reads, alignments, or the final read counts. The read counts are already in the repo,
30 CSVs under `paper/R_scripts/Deseq2_pipeline/GSAF_data_7k/` and `GSAF_data_30k/`, which
makes them the quickest starting point.

**Rebuild the toxicity labels from read counts** — depth 2, targets `1c` (7k) and `deseq30k`
(30k). Needs R and DESeq2. Only the 30k arm runs at depth 2; `1c` is on the destructive list.

```bash
(
  cd paper/R_scripts/Deseq2_pipeline
  Rscript DESEQ2_pipeline_080426.R 7k
  Rscript DESEQ2_pipeline_080426.R 30k
  python promote_deseq2_labels.py   # compares label sets; --force replaces them
)
```

You should get 7,330 rows with 2,032 toxic for 7k, and 29,957 with 2,200 for 30k.

**Run inference** on the stored test and CAR-T embeddings. Target `suppke` covers
`04_predict_leah.py`; no target runs `03_combined_inference.py`.

```bash
python ToxSynFilterPipeline/inference/03_combined_inference.py
python ToxSynFilterPipeline/inference/04_predict_leah.py
```

**Embed and split** — see [From scratch](#from-scratch) above. The orchestrator in step 4
runs the split step itself, so the only reason to call `00_cluster_and_split.py` directly is
to inspect a split without touching the one training uses: run alone it writes to
`data_paths.STANDALONE_SPLITS_SINK`, i.e. `splits_standalone_run/`, and nothing reads that.

**Train the five seed-classifiers** — depth 3, targets `train_all` and `natfilter_5class`.
The orchestrator skips a stage when its output files exist, which is not a freshness check:
after changing inputs or settings, pass `--force` or delete the affected outputs. Run it
under `tmux`.

```bash
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py --dry-run
python ToxSynFilterPipeline/orchestrate_seed_sensitivity.py
```

## Checking your copy

Two tests. The first says the split is clean, the second says the models still give their
published answers. Both find the bundle through `data_paths`, so neither needs configuring.

**The train/test split is clean.** Run this before you trust any score the models give you.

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
```

**Expect:**

```
train rows 67996  test rows 16938
ID overlap          : 0
cluster_rep overlap : 0
sentinels leaked in : []
```

Zero cluster overlap means no test sequence shares an MMseqs2 cluster with a training
sequence, and clusters are cut at 30% identity over 80% coverage. Anything above zero and the
scores are inflated.

**The models give their published answers.** CPU, about 5 minutes.

```bash
cd ToxSynFilterPipeline
CUDA_VISIBLE_DEVICES="" python inference/03_combined_inference.py \
  --bc-tox-model ../models/ToxSynFilter_5seeds/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl \
  --nat-model    ../models/ToxSynFilter_5seeds/seed_5132030/natfilter_pca20.pkl \
  --output-dir /tmp/verify_03 --output-dir-thresh /tmp/verify_03/thresh
cat /tmp/verify_03/summary_counts.csv
```

**Expect exactly:**

```
group,n,bindcraft,metagenomic,uniref
double_pass,15340,13,5409,9918
nontoxic_bc_natfilter_bindcraft,1362,1289,53,20
```

Different counts mean your splits or models are not the ones this project shipped. The
scikit-learn version warning is expected and does not change the answers.

These counts are the plain-argmax naturalness rule. The same run writes a second copy under
`--output-dir-thresh` applying the relaxed rule, which is the tree the published figures read,
so its counts are not the same. The console's last summary block is that relaxed copy, not the
file `cat` prints — compare the CSV, not the terminal.

## What's in the bundle

89 files, 7.2 GB unpacked: 87 data files, `MANIFEST.txt` and `setup_links.sh`.

`MANIFEST.txt` gives an md5 and byte count for each file, so you can check one unpacked file
against it — a truncated CSV otherwise reads fine and only shows up as wrong numbers later.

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
