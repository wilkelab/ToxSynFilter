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
**Figure 6c (`09_plot_rescue_temperature_panels.py:400`) uses `n_af2_pass` — Tier 1.**
**`08_export_rescue_candidates.py` uses `pass_all_filters` — Tier 2.** They differ ~25×
(499 → 20). Any statement of the form "N variants were rescued" must say which gate it means.

Two traps in `06` that only bite on a re-run, both fixed 2026-08-16 — do not undo them:
- `build_merged` globs `af2_dir/*/final_design_stats.csv`. A run dir accumulates `*_refold` /
  `*_rest` / resumed subdirs over time, so the same `seq_id` appears more than once and the
  Tier-2 join fans out one row per copy. It now collapses duplicates (run 1: 3,610 → 3,551).
  Without that, run 1 reports 43 Tier-2 passers instead of 27.
- The AF2/Tier-2 tables record what was submitted under the vote rule **in force at run time**.
  Rebuilding the funnel under a stricter rule must intersect them with today's survivors
  (`_restrict_to_survivors`), or the stricter rule gets credited with structures only the looser
  rule ever submitted. No-op in the forward pipeline.

## Vote rules (`04_predict_doublefilter_from_fasta.py:159-161`)

```python
toxfilter_pass    = n_nontoxic_seeds >= 5     # --min-nontoxic-seeds
naturalness_pass  = n_natural_seeds  >= 5     # --min-natural-seeds
doublefilter_pass = n_double_seeds   >= 5     # --min-double-seeds
```

**Changed 2026-08-16** from `4 / 3 / 3` to unanimous `5 / 5 / 5`. Anything comparing against
numbers published before that date (funnel counts, Tier-2 candidate totals, Fig 6c bar heights)
must say which rule it used. The per-seed counts `n_nontoxic_seeds` / `n_natural_seeds` /
`n_double_seeds` are stored in every `doublefilter_predictions.csv`, so either rule can be
recovered from an existing run without re-scoring — pass `--min-*-seeds` to reproduce the old
behaviour.

`n_double_seeds` counts seeds where `nontoxic & natural` hold **simultaneously in that seed**
(line 151). It is not `toxfilter_pass & naturalness_pass`. Do not "simplify" it to the conjunction.

Per-seed: `pred_tox = bc_prob >= threshold_from_bundle(bundle, 0.75)` — the threshold is read from
each bundle and varies by seed. `natural = nat_argmax in {META_IDX, UNIREF_IDX}`; plain argmax, the
0.15 ratio override is deliberately **not** applied.

## Hardcoded paths that break on any other machine

| File | Line | Constant |
|---|---|---|
| `05_run_bindcraft_af2_validation.py` | 48 | `DEFAULT_BC_PYTHON` → `Global_Conda/envs/BindCraft/bin/python` |
| `05_run_bindcraft_af2_validation.py` | 57 | `DEFAULT_FILTERS` → `DougC/BindCraft/settings_filters/default_filters.json` |
| `03_generate_mpnn_variants.py` | — | `ligandmpnn_env` interpreter + `drg3433/LigandMPNN/run.py` |
| `02_select_parent_designs.py` | 35 | `DEFAULT_TOXIC` → `ToxNatFilterPipeline/outputs/unanimous_tox_BC_GSAF/removed_unanimous_toxic.csv` (repo-relative, tracked — safe) |

These are *not* routed through `data_paths.py` yet; the root-level refactor covered the
orchestrated training pipeline only.

## GPU discipline (project rule)

GPU stages launch as separate `conda run -n <env>` subprocesses, **one at a time**, never inside
joblib/multiprocessing. `nvidia-smi` has been hung twice on this shared box by violating that.
CUDA-touching code (the `embed_sequences.py` subprocess stage 04 spawns, LigandMPNN, the AF2 driver) sits behind `--run` or an
absent `--embeddings-csv`, so CPU-only nodes can execute every other stage.

## Known traps

- **`predict_initial_guess = True`** (`configs/bindcraft_advanced_rescue.json`) — Tier 1 is a
  template re-scoring seeded from the parent complex, not independent de-novo docking. Use
  `configs/bindcraft_denovo.json` for the stricter test.
- **`configs/rescue_default.yaml` is documentation only.** No script reads it; they take CLI args.
- **`_bindcraft_af2_driver.py` is a scaffold** mirroring `bindcraft.py`'s validation path, written
  against one BindCraft revision and never executed in the dev env. Verify `mk_afdesign_model` /
  `predict_binder_complex` signatures and `af_params_dir` before a large run.
- **Ragged `final_design_stats.csv`** — the driver appends with `mode="a"`; a crashed run leaves a
  partial row that breaks stage 06. This bit once (fixed 2026-06-30); if 06 raises a parser error,
  check the tail of the per-parent CSV first.
- **`05b` i_pTM/pTM/pAE/i_pAE were NaN** before 2026-06-01. Tier 1 wrote them as `model1_i_pTM`,
  but 05b never read them back. Fixed at `05b:223-235`, which seeds `per_model[n]` from
  `final_design_stats.csv`. Old CSVs can be backfilled without re-running PyRosetta.
- **The workbook `file` column is unreliable** (paths reorganised). Join on `Design`.
- **Fig 6b needs `combine_final_umap.sh`**, which lives untracked in
  `ToxFilter_data/bindcraft_rescue_mfix_T10/` — not in this repo. `07b`/`07c` error out demanding
  it. Fig 6c and the funnel do not depend on it.
- **Only 5 of 137 toxic designs (all SpCas9) have Accepted PDBs**; the other nucleases' BindCraft
  outputs were cleaned from the tree. Parent selection is limited by structure availability, not
  by toxicity ranking.

## Reproducibility status

MPNN sampling is unseeded — variant sequences are not reproducible run to run, by design. What
should reproduce is the funnel shape and the temperature monotonicity. The mfix run:
10,002 → 9,999 unique → 8,937 tox → 3,884 nat → 3,873 double → 3,594 submitted → 601 Tier 1 → 27
Tier 2, all 27 from `T01A1470` (`T01A1279` produced 67 Tier-1 passers and zero Tier-2).
