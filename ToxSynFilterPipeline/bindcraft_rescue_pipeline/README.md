# BindCraft toxic-design rescue (resurfacing)

**Some BindCraft binder designs deplete from the pooled NGS assay when induced; this pipeline
tries to rescue them.** Keep the backbone and the binding interface, re-surface the sequence with
SolubleMPNN, drop every variant that ToxSynFilter rejects (run at relaxed threshold), then re-fold the survivors with AlphaFold2 to check the binder still co-folds with the original target protein. LigandMPNN and BindCraft are not included in ToxSynFilter repo; they both need separate installs(below). 

**Run every command below from this directory**, not from the repo root that the
[root README](../../README.md) uses: the commands name their scripts by bare filename, and
`paper/tools/render_all_figures.sh` launches these stages with this working directory.

## The BindCraft funnel - Tier 1 and Tier 2

Two different gates exist, post ToxSynFilter filtering. **Tier 1** (`pass_af2_filters`, stage 05) gates AF2
prediction-confidence metrics only. **Tier 2** (`pass_all_filters`, stage 05b) adds the PyRosetta
interface physics and geometry terms. Both read their thresholds from BindCraft's
`settings_filters/default_filters.json`, which you must keep pinned to reproduce the reported
acceptance rates. Two consequences: `08_export_rescue_candidates.py` exports only rows passing
Tier 2 **and** `toxfilter_pass` **and** `naturalness_pass`; and the survival panel's `Tox+Nat+AF2`
bar is `n_af2_pass / n_generated`, i.e. Tier 1 only, not the final Tier-2 yield.

## Install the two external tools

They conflict with each other and with this repo's `.venv`; so must keep all three separate, unfortunately. 

**BindCraft** (AF2 + PyRosetta, stages 05 and 05b) from
<https://github.com/martinpacesa/BindCraft>. Needs a GPU, the AF2 weights, and a PyRosetta licence
(free for academics, <https://els2.comotion.uw.edu/product/pyrosetta>). Select it with
`--bindcraft-python` and `--filters-json`; both defaults are this lab's absolute paths, and stage
05 also builds its subprocess `LD_LIBRARY_PATH` from a hardcoded conda prefix you must edit.

**LigandMPNN / SolubleMPNN** (stage 03) from <https://github.com/dauparas/LigandMPNN>. Run its
weight-download script; this pipeline calls `run.py --model_type soluble_mpnn`. Select it with
`--ligandmpnn-python` and `--ligandmpnn-run`. Stage 04 encodes with ESM-C from this repo's `.venv`.

## Inputs

- **Models** — `models/ToxSynFilter_5seeds/seed_*/`, in this repo.
- **Parent structures** — the bundle's `rescue_inputs/parent_structures/`, so you can enter at
  stage 02 without running a design campaign. For your own designs, point
  `01_build_bindcraft_design_index.py` at your `Accepted/` trees with `--bindcraft-roots`.
- **Toxic-design list** — `paper/data/figure_inputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv`,
  tracked here: designs called toxic by all 5 seeds *and* experimentally depleted. Substitute your
  own with `--toxic-csv`.

**In the paper we highlight T01A1011 and T01A1470, while stage 02's automatic selection returns
T01A1279 and T01A1470.** T01A1011 comes from a separate run where ToxSynFilter predicted 4/5 toxic initially. It was selected because of its high phenotypic toxicity despite the weaker toxicity prediction. See the paper Supplemental Methods for more information. Also see: 
[REPRODUCIBILITY.md](../../paper/docs/REPRODUCIBILITY.md) for its layout and
[the root README](../../README.md) for its environment variables.

## Running it

There is no global `--out-dir`. The stage defaults chain through one run root outside the repo, so
pass each stage its own inputs and outputs when you work anywhere else. **Stages 03 and 05 dry-run
by default**, writing their command and selection files without launching a GPU job; `--run`
launches it. Stage 04 runs immediately and encodes if its embedding cache is missing (`--device
cpu` by default; name a CUDA device for GPU encoding).

Double-filter the bundle's stage-04 input, then redraw the survival panel — both CPU-only:

```bash
B="$TOXFILTER_EXTERNAL_DATA/rescue_inputs"
python 04_predict_doublefilter_from_fasta.py \
    --fasta    "$B/T10_mpnn_variants/mpnn_variants.fasta" \
    --meta-csv "$B/T10_mpnn_variants/mpnn_variants_metadata.csv" \
    --out-csv  /your/scratch/rescue/doublefilter_predictions.csv
python 09_plot_rescue_temperature_panels.py --panel bars
```

Stage 09 reads the tracked
`paper/data/figure_inputs/rescue_funnel/funnel_per_temperature_canonical.csv` (its `FUNNELS`
default); `_base.csv` and `_relaxed_meta.csv` sit alongside for the three-way rule comparison and
are selected with `--funnels`.

Stage 06 merges the AF2 and Tier-2 tables, which exist only after stages 05 and 05b. **It logs a
missing input and counts it as zero**, so a 0 in the funnel can mean the file was absent rather
than that nothing passed. With no stage output at all it exits instead.

The full chain for your own designs, on the stage defaults:

```bash
export TOXFILTER_EXTERNAL_DATA=/path/to/ToxSynFilter_large_data
export TOXFILTER_DATA_ROOT="$TOXFILTER_EXTERNAL_DATA/ToxFilter_data"
R="$TOXFILTER_DATA_ROOT/bindcraft_rescue_mfix"

python 00_make_mega_metadata_final_design_stats.py
python 01_build_bindcraft_design_index.py
python 02_select_parent_designs.py --top-n 5
python 03_generate_mpnn_variants.py --parents-csv "$R/selected_parent_designs.csv"   # dry run
python 03_generate_mpnn_variants.py --parents-csv "$R/selected_parent_designs.csv" --run
python 04_predict_doublefilter_from_fasta.py            # writes *_natrelaxed.csv
python 05_run_bindcraft_af2_validation.py --pred-csv "$R/doublefilter_predictions_natrelaxed.csv"
python 05_run_bindcraft_af2_validation.py --pred-csv "$R/doublefilter_predictions_natrelaxed.csv" --run
/path/to/envs/BindCraft/bin/python 05b_bindcraft_tier2_scoring.py \
    --bindcraft-folder /path/to/BindCraft   # must run under that interpreter: it imports pyrosetta
python 06_summarize_rescue_funnel.py --pred-csv "$R/doublefilter_predictions_natrelaxed.csv"
python 08_export_rescue_candidates.py
```

## Caveats

- **`predict_initial_guess: true`** in `configs/bindcraft_advanced_rescue.json` seeds AF2 with the
  parent complex, so Tier 1 is a template re-scoring, not independent de-novo docking: the right
  test for "did this mutation break the fold", the wrong one for "would this bind if I had never
  seen the parent". `configs/bindcraft_denovo.json` is the stricter alternative.
- **`_bindcraft_af2_driver.py` reproduces BindCraft's validation path by calling `colabdesign`
  directly**, against one revision of its interface. The `mk_afdesign_model` and
  `predict_binder_complex` signatures and the AF2 weights directory have to match your BindCraft
  checkout.
- **The Figure 5b UMAP cache ships pre-built in the bundle.** The driver that assembled its
  combined inputs lives outside this repo, so that cache is not rebuildable from a clone.

## Stages

| Stage | Script | Compute | Reads |
|---|---|---|---|
| 00 | `00_make_mega_metadata_final_design_stats.py` | CPU | the BindCraft design campaign |
| 01 | `01_build_bindcraft_design_index.py` | CPU | `Accepted/` PDB trees |
| 02 | `02_select_parent_designs.py` | CPU | bundle design index + the tracked toxic list |
| 03 | `03_generate_mpnn_variants.py` | **GPU** (LigandMPNN) | the bundle's parent list once it is unpacked — pass `--parents-csv` to use stage 02's own output — and the bundle parent structures |
| 04 | `04_predict_doublefilter_from_fasta.py` | GPU encode + CPU filter | 03's FASTA, or any protein FASTA |
| 05 | `05_run_bindcraft_af2_validation.py` + `_bindcraft_af2_driver.py` | **GPU** (BindCraft) | 04's predictions |
| 05b | `05b_bindcraft_tier2_scoring.py` | **GPU** + PyRosetta | 05's per-parent output |
| 06 | `06_summarize_rescue_funnel.py` | CPU | 04, 05 and 05b outputs |
| 07 | `07_plot_rescue_umap.py` (fits the UMAP, writes the cache); `07b_plot_temp_panels_umap_grouped.py` (replots from it) | CPU | 04's embeddings; the shipped cache |
| 08 | `08_export_rescue_candidates.py` | CPU | 06's merged table |
| 09 | `09_plot_rescue_temperature_panels.py` | CPU | the tracked funnel table, and the tracked slim tables under `paper/data/figure_inputs/figure_tables/` for the violin and AA panels |

Stage 04 is standalone: point it at any protein FASTA for 5-seed double-filter predictions. It
embeds through `data_prep/embed_runner.py` with `prepend_m="m_conditional"`, so a start Met is
prepended only to sequences that do not already begin with one. Prepending unconditionally gives
a sequence that already starts with Met a second one, which is not what the models were trained
on. `rescue_lib.py` holds PDB chain parsing and provenance-id handling,
and re-exports the model-bundle loader and the NatFilter rule from `src/toxsynfilter.py`.
[FIGURES.md](../../paper/docs/FIGURES.md) records which script draws which published panel, and
the working directory each one needs.

To refit the Figure 5b UMAP instead of loading the shipped cache, delete the `--umap-cache` file
and pass the combined inputs from every rescue run:

```bash
python 07_plot_rescue_umap.py \
  --rescue-embeddings <combined>/combined_embeddings.csv \
  --doublefilter-csv  <combined>/doublefilter_predictions.csv \
  --af2-merged-csv    <combined>/rescue_final_design_stats.csv \
  --tier2-csv         <combined>/tier2_interface_stats.csv \
  --out-dir <combined> --umap-cache <combined>/umap_cache.npz --no-final-figure
```
