# BindCraft Toxic-Design Rescue Pipeline

Computationally "rescue" BindCraft binder designs that are **both predicted toxic**
(ESMC double-filter) **and experimentally toxic** (NGS depletion): diversify them with
SolubleMPNN, re-screen on sequence, and AF2-revalidate the survivors.

Modular stages — run them in order; each writes to a shared `--out-dir`
(default `/stor/home/dhc837/ToxFilter_data/bindcraft_rescue_mfix/`, kept out of the repo
because the tables are large). Defaults are documented in `configs/rescue_default.yaml`.
The pre-M-fix run that used `bindcraft_rescue/` was archived on 2026-08-04 to
`ToxicityFilter_archive/ToxFilter_data_archive/`.

## Compute & safety

| Stage | Script | Compute | Notes |
|------|--------|---------|------|
| 1 | `00_make_mega_metadata_final_design_stats.py` | CPU | merge all `final_design_stats.csv` onto the workbook |
| 2 | `01_build_bindcraft_design_index.py` | CPU | Design → Accepted PDB + binder/target chains + fixed/redesignable positions |
| 3 | `02_select_parent_designs.py` | CPU | predicted ∩ actual toxic, with a structure, ranked by log2FoldChange |
| 4 | `03_generate_mpnn_variants.py` | **GPU** | SolubleMPNN (`ligandmpnn_env`); **defaults to dry-run**, pass `--run` |
| 5 | `04_predict_doublefilter_from_fasta.py` | **GPU encode** + CPU filter | ESMC (`ESMC` env) then 5-seed double-filter; supply `--embeddings-csv` to skip the GPU encode |
| 6 | `05_run_bindcraft_af2_validation.py` (+ `_bindcraft_af2_driver.py`) | **GPU** | AF2 Tier-1 revalidation (`BindCraft` env); **defaults to dry-run**, pass `--run` |
| 6b | `05b_bindcraft_tier2_scoring.py` | **GPU** + CPU | Tier-2 PyRosetta interface scoring (dG, ShapeComplementarity, clashes, RMSDs, hbonds, SS); restartable with per-design cache; `--recompute` to force |
| 7 | `06_summarize_rescue_funnel.py`, `07_plot_rescue_umap.py` | CPU | funnel stats; UMAP with two panels: left=temperature coloring, right=funnel-stage (not passed / Tier-1 AF2 / Tier-2 all-filters) |
| 8 | `08_export_rescue_candidates.py` | CPU | apply BindCraft filters inline → FASTA + summary CSV; `--copy-to-accepted` copies best-model PDB (highest `1_i_pTM` vs `2_i_pTM`) to `Accepted/` |

**GPU rule (this project):** GPU stages run as separate `conda run -n <env>` subprocesses,
**one at a time**, never wrapped in joblib/multiprocessing. The CUDA-touching code
(`rescue_lib.esmc_embed`, LigandMPNN, the AF2 driver) is gated behind `--run` or an absent
`--embeddings-csv`, so CPU-only nodes can run everything except the heavy steps.

`rescue_lib.py` holds the shared helpers: PDB chain parsing, the double-filter bundle
helpers (copied from `05_predict_general_DF_inference_multiseed.py`), and `esmc_embed`
(replicates `NaturalnessClassification/embedFASTA.py`: esmc_300m, mean-pool tokens [1:-1],
`column_0..959`).

## Run order

Strictly linear — no going back to a prior stage.

```bash
cd ToxNatFilterPipeline/bindcraft_rescue_pipeline

# 1. authoritative metadata (CPU)
python 00_make_mega_metadata_final_design_stats.py

# 2. accepted-design index (CPU)
python 01_build_bindcraft_design_index.py

# 3. select parents (CPU) — top 3 SpCas9 by depletion
python 02_select_parent_designs.py --top-n 3

# 4. MPNN variants — DRY-RUN first, then --run on a GPU node
python 03_generate_mpnn_variants.py                 # prints commands, writes nothing
python 03_generate_mpnn_variants.py --run           # pilot: 1000/parent/temp (GPU)
#   collate parses LigandMPNN .fa -> mpnn_variants.fasta + mpnn_variants_metadata.csv

# 5. ESMC + double-filter (GPU encode + CPU filter)
python 04_predict_doublefilter_from_fasta.py \
    --fasta .../mpnn_variants.fasta \
    --meta-csv .../mpnn_variants_metadata.csv \
    --embeddings-csv .../mpnn_variants_embeddings.csv   # caches embeddings for restart/UMAP

# 6. AF2 Tier-1 revalidation — DRY-RUN first, then --run inside the BindCraft env on a GPU node
python 05_run_bindcraft_af2_validation.py           # prints driver commands
python 05_run_bindcraft_af2_validation.py --run     # launches _bindcraft_af2_driver.py
#   writes per-parent final_design_stats.csv (pass_af2_filters) to af2_validation/<parent>/

# 6b. Tier-2 PyRosetta + interface scoring (BindCraft env, GPU node)
#   Applies BindCraft check_filters by default → writes pass_all_filters/filter_failures
#   Use --recompute to force re-score (required if re-running from a fresh GPU pass)
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
LD_LIBRARY_PATH=/stor/work/Ellington/drg3433/Global_Conda/lib \
/stor/work/Ellington/drg3433/Global_Conda/envs/BindCraft/bin/python \
    05b_bindcraft_tier2_scoring.py [--af2-validation-dir ...] [--recompute]

# 7. Merge all stages + funnel stats (CPU, any env)
#   Builds rescue_final_design_stats.csv (everything: Tier-1 + tox + Tier-2 + pass columns)
#   Also writes tier1_design_passers.csv and funnel_*.csv
python 06_summarize_rescue_funnel.py
python 07_plot_rescue_umap.py --rescue-embeddings .../mpnn_variants_embeddings.csv
#   outputs: umap_rescue_funnel.png/html

# 8. export final candidates (CPU, any env)
#   Reads tier2_interface_stats.csv; selects pass_all_filters == True (from 05b check_filters)
python 08_export_rescue_candidates.py                  # FASTA + summary CSV
python 08_export_rescue_candidates.py --copy-to-accepted  # also copies best-model PDB to Accepted/
```

## Known issues & fixes

**`05b` i_pTM/pTM/pAE/i_pAE were NaN in tier2_interface_stats.csv** (fixed 2026-06-01).
The Tier-1 AF2 driver wrote these metrics to `final_design_stats.csv` as `model1_i_pTM` etc.,
but `05b`'s PyRosetta scoring loop never read them back — so the corresponding `1_i_pTM` /
`Average_i_pTM` columns were always null. Fix: `05b:223–235` now seeds `per_model[n]` from
`final_design_stats.csv` before the PyRosetta loop. Existing CSVs can be backfilled without
rerunning PyRosetta (the values are already in `final_design_stats.csv`); see the inline
backfill script pattern in the git history.

## Reusing only the FASTA → ESMC → double-filter step (other pipelines)

`04_predict_doublefilter_from_fasta.py` is standalone and not rescue-specific. For any
FASTA of protein sequences:

```bash
python 04_predict_doublefilter_from_fasta.py --fasta my_designs.fasta --out-csv preds.csv
# or skip GPU encode if you already have ESMC embeddings (id col + column_0..959):
python 04_predict_doublefilter_from_fasta.py --embeddings-csv my_emb.csv --out-csv preds.csv
```
It emits `bc_tox_prob_seed_*`, `bc_tox_prob_mean/std`, and `toxfilter_pass /
naturalness_pass / doublefilter_pass`.

## Dry-run / small test

Stages 4 and 6 are dry-run by default — they print exact commands without launching GPU.
For a tiny pilot, run Stage 3 with `--top-n 1` and Stage 4 with `--n-per-temp 20
--batch-size 10 --temps 0.5` to estimate the double-filter pass rate before scaling up.

## Current scope & caveats

- **Only the SpCas9 toxic designs have on-disk structures.** Of 137 toxic designs, 5
  (all SpCas9) have Accepted PDBs; the user selected the **top 3** by depletion. The other
  nucleases' BindCraft outputs were cleaned from the tree (stats CSVs remain). Point Stage 1/2
  at additional `--bindcraft-roots` to fold in more if/when those PDBs surface.
- The workbook `file` column is unreliable (paths reorganized) — everything joins on `Design`.
- **`_bindcraft_af2_driver.py` is a scaffold** mirroring `bindcraft.py`'s validation path; it
  could not be executed in the dev env (no GPU/colabdesign/PyRosetta). Confirm `af_params_dir`
  (AF2 weights) in `--advanced-json` and the `mk_afdesign_model`/`predict_binder_complex`
  signatures against your BindCraft revision before trusting outputs.