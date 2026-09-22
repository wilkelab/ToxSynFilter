# Agent / developer notes — bindcraft_rescue_pipeline

Machine-facing companion to `README.md`. The README is written for a person reproducing the
workflow; everything here is implementation detail, environment specifics for *this* machine, and
traps that have already cost debugging time.

## Two gates named similarly — do not conflate

| Column | Written by | Means |
|---|---|---|
| `pass_af2_filters` | `_bindcraft_af2_driver.py` (Tier 1) | AF2 confidence only: `model{1,2}_{pLDDT,pTM,i_pTM,pAE,i_pAE}`. The Tier-1 `final_design_stats.csv` has **16 columns** and contains no PyRosetta terms, so no physics threshold can gate here. |
| `pass_all_filters` | `05b_bindcraft_tier2_scoring.py:481-483` via BindCraft `check_filters` | Full 54-threshold set including PyRosetta `dG`, `ShapeComplementarity`, `dSASA`, hbonds, RMSDs. |

`06_summarize_rescue_funnel.py` surfaces both as `n_af2_pass` and `n_tier2_allfilters_pass`.
**Figure 6c (`09_plot_rescue_temperature_panels.py`, `build_funnel`) uses `n_af2_pass` — Tier 1.**
**`08_export_rescue_candidates.py` uses `pass_all_filters` — Tier 2.** In the historical
`bindcraft_rescue_mfix` 5/5 reconstruction, 499 Tier-1 passers yielded 20 Tier-2 candidates.
Any statement of the form "N variants were rescued" must identify the run and gate.

Two traps in `06` that only bite on a re-run, both fixed 2026-08-16 — do not undo them:
- `build_merged` globs `af2_dir/*/final_design_stats.csv`. A run dir accumulates `*_refold` /
  `*_rest` / resumed subdirs over time, so the same `seq_id` appears more than once and the
  Tier-2 join fans out one row per copy. It now collapses duplicates (run 1: 3,610 → 3,551).
  Without that, run 1 reports 43 Tier-2 passers instead of 27.
- The AF2/Tier-2 tables record what was submitted under the vote rule **in force at run time**.
  Rebuilding the funnel under a stricter rule must intersect them with today's survivors
  (`_restrict_to_survivors`), or the stricter rule gets credited with structures only the looser
  rule ever submitted. No-op in the forward pipeline.

## Vote rules (`04_predict_doublefilter_from_fasta.py:59-61`, `:153-155`)

```python
toxfilter_pass    = n_nontoxic_seeds >= 5     # --min-nontoxic-seeds
naturalness_pass  = n_natural_seeds  >= 5     # --min-natural-seeds
doublefilter_pass = n_double_seeds   >= 5     # --min-double-seeds
```

**Changed 2026-08-16** from `4 / 3 / 3` to unanimous `5 / 5 / 5`. Anything comparing against
numbers published before that date (funnel counts, Tier-2 candidate totals, Fig 6c bar heights)
must say which rule it used. The per-seed counts `n_nontoxic_seeds` / `n_natural_seeds` /
`n_double_seeds` are stored in every `doublefilter_predictions.csv`, so either rule can be
recovered from the stored vote counts without re-scoring. A fresh stage-04 run can also
use `--min-*-seeds` to reproduce the old rule. Figure 6c now defaults to the three
`summary_unan5/funnel_per_temperature.csv` inputs; ordinary `summary/` tables retain
historical rules.

`n_double_seeds` counts seeds where `nontoxic & natural` hold **simultaneously in that seed**
(`04:145`). At 5/5 the aggregate conjunction happens to coincide, but at looser thresholds
it need not. Keep the per-seed count rather than replacing it with the aggregate conjunction.

Per-seed: `pred_tox = bc_prob >= threshold_from_bundle(bundle, 0.75)` — the threshold is read from
each bundle and varies by seed. `natural = nat_argmax in {META_IDX, UNIREF_IDX}`; plain argmax, the
ratio-0.2 override used for Figure 3d/e is deliberately **not** applied.

## Hardcoded paths that break on any other machine

| File | Line | Constant |
|---|---|---|
| `05_run_bindcraft_af2_validation.py` | 52 | `DEFAULT_BC_PYTHON`; override with `--bindcraft-python` |
| `05_run_bindcraft_af2_validation.py` | 61 | `DEFAULT_FILTERS`; override with `--filters-json` |
| `05_run_bindcraft_af2_validation.py` | 197 | `CONDA_BASE/lib` is inserted in the subprocess `LD_LIBRARY_PATH`; adapt to the target installation |
| `03_generate_mpnn_variants.py` | 46–49 | interpreter + `LigandMPNN/run.py`; override with `--ligandmpnn-python` / `--ligandmpnn-run` |
| `02_select_parent_designs.py` | 26 | `DEFAULT_TOXIC` is repo-relative and tracked; override with `--toxic-csv` |

External interpreter/tool defaults still depend on this machine. Data and parent-structure
paths have `data_paths.py` mappings; inspect the relevant setting rather than assuming the
entire rescue tree is hardcoded.

## GPU discipline (project rule)

GPU stages launch as subprocesses using the selected environment's Python, **one at a time**, never inside
joblib/multiprocessing. `nvidia-smi` has been hung twice on this shared box by violating that.
LigandMPNN and AF2 launches are gated by `--run`. Stage 04 has no dry-run flag: it loads a
provided embedding cache or encodes immediately (`--device cpu` by default), then runs
CPU inference. Use an explicit CUDA device only in a GPU environment.

## Known traps

- **`predict_initial_guess = True`** (`configs/bindcraft_advanced_rescue.json`) — Tier 1 is a
  template re-scoring seeded from the parent complex, not independent de-novo docking. Use
  `configs/bindcraft_denovo.json` for the stricter test.
- **`configs/rescue_default.yaml` is documentation only.** No script reads it; they take CLI args.
- **`_bindcraft_af2_driver.py` mirrors `bindcraft.py`'s validation path** and depends on its
  revision. Historical AF2 outputs exist, but they do not establish compatibility with a new
  checkout. Verify `mk_afdesign_model` / `predict_binder_complex` signatures and `af_params_dir`
  before a large run.
- **Ragged `final_design_stats.csv`** — the driver appends with `mode="a"`; a crashed run leaves a
  partial row that breaks stage 06. This bit once (fixed 2026-06-30); if 06 raises a parser error,
  check the tail of the per-parent CSV first.
- **`05b` i_pTM/pTM/pAE/i_pAE were NaN** before 2026-06-01. Tier 1 wrote them as `model1_i_pTM`,
  but 05b never read them back. Fixed at `05b:223-235`, which seeds `per_model[n]` from
  `final_design_stats.csv`. Old CSVs can be backfilled without re-running PyRosetta.
- **The workbook `file` column is unreliable** (paths reorganised). Join on `Design`.
- **Fig 6b replay uses the existing `RESCUE_UMAP_CACHE`.** Run
  `07d_plot_temp_panels_viridis_variants.py --variants damped --parent all` to drive 07c
  with the adopted palette. `07b`/`07c` ask for external `combine_final_umap.sh` only when
  the cache is absent; that historical script lives in `ToxFilter_data/bindcraft_rescue_mfix_T10/`
  and its saved command is stale. See `FIGURES.md` for rebuild limitations. Fig 6c and the
  funnel do not depend on the cache.
- **Current automatic parent selection has 83 input designs and two structure-bearing
  candidates**, `T01A1279` and `T01A1470` (checked 2026-09-07). Figure 6 instead uses
  `T01A1011` and `T01A1470`. `T01A1011` is experimentally depleted but absent from the current
  unanimous-toxic list; its separate run must be retained to reproduce the figure. The old
  “5 of 137” inventory is no longer the current input.

## Reproducibility status

MPNN sampling is seeded: stage 03 defaults `--seed` to 42 and forwards it to LigandMPNN.
Exact replay also depends on the upstream revision, weights, inputs and execution environment;
use stored variants/embeddings for downstream figure replay. The historical `bindcraft_rescue_mfix`
run (`T01A1279`/`T01A1470`) under 4/3/3 gave:
10,002 → 9,999 unique → 8,937 tox → 3,884 nat → 3,873 double → 3,594 submitted → 601 Tier 1 → 27
Tier 2. Its stored `summary_unan5/` reconstruction gives 8,373 tox, 3,599 nat, 3,553 double,
3,248 submitted, 499 Tier 1 and 20 Tier 2. Both candidate lists are entirely `T01A1470`.
These historical run totals are not the combined `T01A1011`/`T01A1470` Figure 6 dataset.
