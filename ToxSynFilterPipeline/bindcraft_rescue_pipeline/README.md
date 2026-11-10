# BindCraft toxic-design rescue (resurfacing)

**Some BindCraft binder designs deplete from the pooled NGS assay when induced; this pipeline
tries to rescue them.** Keep the backbone and the binding interface, re-surface the sequence with
SolubleMPNN, drop every variant that ToxSynFilter rejects (run at relaxed threshold), then re-fold the survivors with AlphaFold2 to check the binder still co-folds with the original target protein. LigandMPNN and BindCraft are not included in ToxSynFilter repo; they both need separate installs(below). 

**Run every command below from this directory**, not from the repo root that the
[root README](../../README.md) uses: the commands name their scripts by bare filename, and
`paper/tools/render_all_figures.sh` launches these stages with this working directory.

## Pick your depth first

The three routes need very different things. Start at the shallowest one that answers your
question; each is self-contained, and nothing in Tier 0 or Tier 1 needs a GPU.

| | What you get | What you need |
|---|---|---|
| **[Tier 0](#tier-0--redraw-the-published-panels)** | The published Figure 5 panels, redrawn | A clone. No bundle, no GPU |
| **[Tier 1](#tier-1--re-run-the-double-filter-from-the-bundle)** | The double filter re-run on the published variants, and the funnel it feeds | The data bundle. CPU only |
| **[Tier 2](#tier-2--run-the-external-tools-yourself)** | SolubleMPNN resurfacing, AF2 re-folding and PyRosetta scoring, run by you | Your own LigandMPNN and BindCraft installs, and a GPU |

Tiers 1 and 2 both work at **T=0.7**, the temperature the published rescue rests on, and both end
at `10_compare_to_published_funnel.py`, which says whether your numbers match Figure 5c's T=0.7
row. Tier 1 reproduces the filter columns; Tier 2 adds AF2 and PyRosetta on top — read
[How much you actually fold](#how-much-you-actually-fold) before you spend the GPU.

## Prerequisites

Tier 0 needs only the clone and an environment: `uv sync` installs the versions pinned in
`uv.lock`, which is what the paper's numbers came from, and `pip install -e .` resolves afresh
if you have no uv — [REPRODUCIBILITY.md](../../paper/docs/REPRODUCIBILITY.md) covers both. Either
way, run the commands below with the environment active (`source .venv/bin/activate`) or prefix
each with `uv run`. Tiers 1 and 2 read the data bundle, so export these first. Every path below
is built from them, so nothing in this file needs editing by hand.

```bash
export TOXFILTER_EXTERNAL_DATA=/abs/path/to/ToxSynFilter_large_data  # the unpacked bundle
export TOXFILTER_STRICT_BUNDLE=1                                     # refuse local fallbacks
export TOXFILTER_RESCUE_OUT=/abs/path/to/your/scratch/rescue_run     # where YOUR output goes

# Tier 2 only, for the external tools:
export BINDCRAFT_FOLDER=/abs/path/to/BindCraft                       # AF2 weights + filters
export TOXFILTER_CONDA_BASE=/abs/path/to/conda                       # holds the BindCraft env
export LIGANDMPNN_RUN=/abs/path/to/LigandMPNN/run.py                 # SolubleMPNN entry point
```

| Variable | Used by | What it is |
|---|---|---|
| `TOXFILTER_EXTERNAL_DATA` | all | The unpacked bundle. Defaults to `ToxSynFilter_large_data/` beside the clone, so you can skip it if you unpacked it there |
| `TOXFILTER_STRICT_BUNDLE` | all | `1` this is more for bookkeeping to test reproducibility in the author (Doug)'s machine |
| `TOXFILTER_RESCUE_OUT` | 02–08 | **Must be set.** Left unset it resolves under `TOXFILTER_EXTERNAL_DATA`, and the stages then write into the bundle you just unpacked! |
| `BINDCRAFT_FOLDER` | 05, 05b, 07 | Your BindCraft checkout. The AF2 weights, `dalphaball` and `settings_filters/default_filters.json` are all resolved underneath it |
| `TOXFILTER_CONDA_BASE` | 03, 05 | Your conda prefix, holding the `BindCraft` and `ligandmpnn_env` environments. Also supplies each GPU subprocess's `LD_LIBRARY_PATH`. Stage 05b reads nothing from it, but the Tier-2 command below uses it to name that interpreter |
| `LIGANDMPNN_RUN` | 03 | Your LigandMPNN `run.py` |

Each of the last three also has a flag (`--bindcraft-folder`, `--bindcraft-python` /
`--ligandmpnn-python`, `--ligandmpnn-run`) if you would rather pass it per run.

## Tier 0 — redraw the published panels

The three panel commands work from a bare clone: they read tracked tables under
`paper/data/figure_inputs/`. The UMAP below replots from a cache the bundle ships, so it needs
`TOXFILTER_EXTERNAL_DATA` set.

```bash
python 09_plot_rescue_temperature_panels.py --panel bars
python 09_plot_rescue_temperature_panels.py --panel violin
python 09_plot_rescue_temperature_panels.py --panel aa_grouped
```
**Output lands in `./outputs_rescue_figure/` beside this script**
whatever your working directory is; `--out-dir` is the only way to move it.
For Figure 5b's UMAP:

```bash
python 07b_plot_temp_panels_umap_grouped.py --palette damped --parent all
```

## Tier 1 — re-run the double filter from the bundle
We show T=0.7 as an example. This is because it yielded the most sequences that passed all the filtering steps, as shown in the ToxSynFilter paper. 
Pass `--temperature` to stage 03b to re-run the filter at any of 0.3, 0.5, 0.7, 1.0, 10 or 100.

Stage 03 needs LigandMPNN, so stage 03b rebuilds its output for one temperature from the
combined table the bundle ships:

```bash
R="$TOXFILTER_RESCUE_OUT"
D="$R/T0p7_mpnn_variants"

python 03b_extract_variant_slice.py --temperature 0.7
python 04_predict_doublefilter_from_fasta.py \
    --fasta          "$D/mpnn_variants.fasta" \
    --meta-csv       "$D/mpnn_variants_metadata.csv" \
    --embeddings-csv "$D/mpnn_variants_embeddings.csv" \
    --out-csv        "$R/doublefilter_predictions.csv"
python 06_summarize_rescue_funnel.py \
    --mpnn-meta "$D/mpnn_variants_metadata.csv" \
    --out-dir "$R/summary" --merged-out "$R/summary"
``` 

**Check your run against the paper.** Stage 10 does it for you, comparing
`$R/summary/funnel_per_temperature.csv` to the tracked published table and exiting non-zero if a
filter column drifts:

```bash
python 10_compare_to_published_funnel.py                    # T=0.7 by default
python 10_compare_to_published_funnel.py --temperature all  # every temperature you ran
```

The expected T=0.7 result:

```
T01A1011  T=0.7  generated 1000   toxfilter_pass 944   naturalness_pass 607   doublefilter_pass 598
T01A1470  T=0.7  generated 1000   toxfilter_pass 956   naturalness_pass 514   doublefilter_pass 508
```

T01A1470 may come out one higher on the two naturalness columns: many variants sit close to a
per-seed decision threshold, where a difference in the last digits of an embedding is enough to
move one vote. Stage 10's default `--tolerance 5` allows that — a few sequences is agreement,
tens is a real problem.

The `n_af2_*` and `n_tier2_*` columns stay 0 until you run Tier 2 yourself. **Stage 06 logs a
missing input and counts it as zero**, so a 0 can mean the file was absent rather than that
nothing passed.

## Tier 2 — run the external tools yourself

### Install the two external tools

They conflict with each other and with this repo's `.venv`; so must keep all three separate, unfortunately. 

**BindCraft** (AF2 + PyRosetta, stages 05 and 05b) from
<https://github.com/martinpacesa/BindCraft>. Needs a GPU, the AF2 weights, and a PyRosetta licence
(free for academics, <https://els2.comotion.uw.edu/product/pyrosetta>). Point `BINDCRAFT_FOLDER`
at the checkout and `TOXFILTER_CONDA_BASE` at the conda prefix holding its environment.

**LigandMPNN / SolubleMPNN** (stage 03) from <https://github.com/dauparas/LigandMPNN>. Run its
weight-download script; this pipeline calls `run.py --model_type soluble_mpnn`. Point
`LIGANDMPNN_RUN` at that `run.py`. Stage 04 encodes with ESM-C from this repo's `.venv`.

### The versions these numbers came from

Neither external tool is pinned by this repo's `uv.lock`, so a Tier-2 mismatch is otherwise hard
to localise. What produced the numbers in this file:

| | Version |
|---|---|
| BindCraft checkout | commit `b971db4` |
| BindCraft env | python 3.10, jax / jaxlib 0.6.0 (`jax-cuda12-plugin` 0.6.0), colabdesign 1.1.3, pyrosetta 2026.3+releasequarterly.5e498f1409, numpy 1.26.4, pandas 2.3.3, scipy 1.15.2, dm-haiku 0.0.16, chex 0.1.90 |
| LigandMPNN checkout | commit `091ab1ff` (main) |
| LigandMPNN env | python 3.10, torch 2.2.1, numpy 1.23.5, scipy 1.12.0, ProDy 2.4.1 |
| AF2 settings | `configs/bindcraft_advanced_rescue.json`: `predict_initial_guess=true`, `num_recycles_validation=3`, `sample_models=true` |
| AF2 weights / filters | resolved under `BINDCRAFT_FOLDER`; keep `settings_filters/default_filters.json` pinned |

**SolubleMPNN output is reproducible, as it runs deterministically.** Stage 03 passes `--seed 42` on every call.

AF2 is not reproducible to the same standard: the GPU, the JAX build and the XLA version can all move the last digits of a confidence metric.

### How much you actually fold

**The default folds 30 sequences per parent — 60 in all — as a smoke test, not a smaller
reproduction.** Stage 05's `--af2-budget` defaults to 30, so of the ~1100 T=0.7 double-filter
survivors only the 30 lowest-toxicity ones per parent reach AF2 — the cleanest end of the
distribution, so the pass rate reads high. That is enough to prove your BindCraft install,
AF2 weights and PyRosetta scoring work end to end, and it finishes in about an hour on one GPU.

To recreate the published result you need every survivor folded, at every temperature. Stage 10
labels the AF2 columns `indicative` until you do, and compares them as rates rather than counts.

To reproduce the AF2 and Tier-2 columns properly, raise the budget and run the rest unchanged:

```bash
python 05_run_bindcraft_af2_validation.py \
    --parents-csv "$TOXFILTER_RESCUE_OUT/selected_parent_designs.csv" \
    --af2-budget 1000 --run        # every survivor; days of GPU, not an hour
```

### The chain

```bash
R="$TOXFILTER_RESCUE_OUT"

# defaults to the Figure 5 pair, T01A1011 + T01A1470; --top-n 5 runs the
# automatic all-5-seeds rule instead, which returns T01A1279 + T01A1470
python 02_select_parent_designs.py

python 03_generate_mpnn_variants.py --parents-csv "$R/selected_parent_designs.csv" --temps 0.7  #dry-run
python 03_generate_mpnn_variants.py --parents-csv "$R/selected_parent_designs.csv" --temps 0.7 --run

python 04_predict_doublefilter_from_fasta.py            # writes *_natrelaxed.csv

python 05_run_bindcraft_af2_validation.py --parents-csv "$R/selected_parent_designs.csv"        #dry-run
python 05_run_bindcraft_af2_validation.py --parents-csv "$R/selected_parent_designs.csv" --run

# 05b needs the BindCraft interpreter (pyrosetta), and importing BindCraft chdirs into
# BINDCRAFT_FOLDER before any path is opened, so any path you pass it must be ABSOLUTE.
# Give it the same --filters-json stage 05 used, or Tier 1 and Tier 2 are not comparable.
"$TOXFILTER_CONDA_BASE/envs/BindCraft/bin/python" 05b_bindcraft_tier2_scoring.py

python 06_summarize_rescue_funnel.py
python 10_compare_to_published_funnel.py                # does it match the paper?
python 08_export_rescue_candidates.py
```

## The BindCraft funnel explained - Tier 1 and Tier 2

Two different gates exist, post ToxSynFilter filtering. **Tier 1** (`pass_af2_filters`, stage 05) gates AF2
prediction-confidence metrics only. **Tier 2** (`pass_all_filters`, stage 05b) adds the PyRosetta
interface physics and geometry terms. Both read their thresholds from BindCraft's
`settings_filters/default_filters.json`, which you must keep pinned to reproduce the reported
acceptance rates. Two consequences: `08_export_rescue_candidates.py` exports only rows passing
Tier 2 **and** `toxfilter_pass` **and** `naturalness_pass`; and the survival panel's `Tox+Nat+AF2`
bar is `n_af2_pass / n_generated`, i.e. Tier 1 only, not the final Tier-2 yield.

## Inputs

- **Models** — `models/ToxSynFilter_5seeds/seed_*/`, in this repo.
- **Parent structures** — the bundle's `rescue_inputs/parent_structures/`, so you can enter at
  stage 02 without running a design campaign. The parent lists record the campaign paths, which
  you will not have; `rescue_lib.resolve_parent_pdb` falls back to this mirror automatically.
- **Toxic-design list** — `paper/data/figure_inputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv`,
  tracked here: designs called toxic by all 5 seeds *and* experimentally depleted. Substitute your
  own with `--toxic-csv`.

## Caveats

- **Stages 00 and 01 are input into the pipeline.** They read the BindCraft design campaign, which is not in the bundle. Their
  output ships instead, as `rescue_inputs/mega_metadata_final_design_stats.csv` and
  `rescue_inputs/bindcraft_accepted_design_index.csv`, already wired in as the next stage's
  default. Reproducers start at stage 02. Pass `--workbook` and `--bindcraft-roots` to run them
  over a campaign of your own.
- **`predict_initial_guess: true`** in `configs/bindcraft_advanced_rescue.json` seeds AF2 with the
  parent complex, so Tier 1 is a template re-scoring, not independent de-novo docking: the right
  test for "did this mutation break the fold", the wrong one for "would this bind if I had never
  seen the parent". `configs/bindcraft_denovo.json` is the stricter alternative.
- **`_bindcraft_af2_driver.py` reproduces BindCraft's validation path by calling `colabdesign`
  directly**, against one revision of its interface. The `mk_afdesign_model` and
  `predict_binder_complex` signatures and the AF2 weights directory have to match your BindCraft
  checkout.
- **A non-toxic call is not evidence of good behaviour.** The assay measures host-fitness burden,
  so lack of depletion does not mean a variant expresses, folds or binds. AF2 co-folding is a
  structural check, not a binding measurement.

## Stages

| Stage | Script | Compute | Reads |
|---|---|---|---|
| 00 | `00_make_mega_metadata_final_design_stats.py` | CPU | the BindCraft design campaign — **not in the bundle**, output ships instead |
| 01 | `01_build_bindcraft_design_index.py` | CPU | `Accepted/` PDB trees — **not in the bundle**, output ships instead |
| 02 | `02_select_parent_designs.py` | CPU | bundle design index, the tracked toxic list, and the tracked per-seed call table |
| 03 | `03_generate_mpnn_variants.py` | **GPU** (LigandMPNN) | a parent list from stage 02 or the bundle, and the bundle parent structures |
| 03b | `03b_extract_variant_slice.py` | CPU | the bundle's combined predictions table; writes one temperature back out as a stage-04 input |
| 04 | `04_predict_doublefilter_from_fasta.py` | GPU encode when available, CPU filter | 03's or 03b's FASTA, or any protein FASTA |
| 05 | `05_run_bindcraft_af2_validation.py` + `_bindcraft_af2_driver.py` | **GPU** (BindCraft) | 04's predictions |
| 05b | `05b_bindcraft_tier2_scoring.py` | **GPU** + PyRosetta | 05's per-parent output |
| 06 | `06_summarize_rescue_funnel.py` | CPU | 04, 05 and 05b outputs |
| 07 | `07_plot_rescue_umap.py` (fits the UMAP, writes the cache); `07b_plot_temp_panels_umap_grouped.py` (replots from it) | CPU | 04's embeddings; the shipped cache |
| 08 | `08_export_rescue_candidates.py` | CPU | 06's merged table |
| 09 | `09_plot_rescue_temperature_panels.py` | CPU | the tracked funnel table, and the tracked slim tables under `paper/data/figure_inputs/figure_tables/` for the violin and AA panels |
| 10 | `10_compare_to_published_funnel.py` | CPU | 06's per-temperature funnel and the tracked published one; exits non-zero on a filter-column mismatch |
