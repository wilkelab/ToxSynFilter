# Development notes

Design decisions and defect history harvested from source comments during the
public-release comment cleanup. Nothing here is needed to *run* the pipeline — it is
kept so the reasoning behind a few non-obvious choices is not lost. For how to
reproduce a panel see [`../FIGURES.md`](../FIGURES.md); for input → output provenance see
[`../PROVENANCE.md`](../PROVENANCE.md).

Dates are when the change landed.

## Confusion-matrix counts were once hardcoded literals

`figures/scripts/render_confusion_matrices.py` drew two panels from arrays pasted into the
source instead of reading the shipped tables.

- **Fig 3d (nattest)** — counts were a literal array until **2026-10-14**. Because nothing
  read a table, the panel could not respond to a rule change at all: its UniRef50 column
  stayed frozen at the base-rule value under every threshold.
- **Fig 4d (leah)** — counts were `np.array([[4020, 13], [4723, 205]])` until
  **2026-10-18**, the same defect. The table was already tracked for 4e, so the fix cost no
  new data, and the derived matrix is identical to the retired literal (verified, 8,961 rows).

Both now read tracked tables. `tools/natfilter_cm_tables.py` regenerates them.

## The UniRef50 column was frozen for two independent reasons

Fixed **2026-10-14** in `tools/natfilter_cm_tables.py`:

- **Fig 4b** — the naturalness override labelled every admitted row `METAGENOMIC`
  regardless of which natural class the model actually preferred.
  `rescue_lib.apply_nat_ratio` now routes the canonical arm to
  `argmax(metagenomic, uniref)`.
- **Fig 3d** — see above; its counts were a literal in the renderer.

**Three copies of the naturalness rule existed before 2026-10-14.** It is now imported from
`rescue_lib`, which is the single source of truth. Do not add another copy.

`tools/natfilter_cm_tables.py` also resolved its input through a literal
`/stor/home/dhc837/...` path until **2026-10-18**, which broke the 3d/4b regenerator on
every machine but the authoring lab even when all input files were present. It now resolves
through `data_paths`.

Its `--check` mode was pinned to the retired meta-arm matrix
`[[1322,22,0],[27,4678,905],[10,2360,7614]]`, so under the natural arm every cell differed
and the check could never pass. A check that always fails is one people learn to ignore.

## One missing input used to take down four panels

Both renderers looped over panel keys and let an exception escape:

- `render_confusion_matrices.py` — until **2026-10-18**, a missing `TOX_CSV` raised straight
  out of the loop and took 3d, 4b, 4d and nat5 with it: four main panels lost to one absent
  file. (`tox` is first in `RENDER`.)
- `09_plot_rescue_temperature_panels.py` — until **2026-10-19**, a bare `--panel all` died on
  the violin's missing embeddings/slim tables and took the fully reproducible Fig 5c bars
  with it.

Both now report and continue, and exit non-zero so a broken input is never silently skipped.

## Two producers wrote into the read-only input bundle

- `07b_plot_temp_panels_umap_grouped.py` wrote panels to `CACHE.parent` until **2026-10-19**.
  Under a bundle layout that is the read-only `rescue_inputs/` tree, so a recipient could not
  render Fig 5b at all. Panels now land beside the script.
- `collect_figures.py`'s Fig 5b entry read from the same location.

## Fig 5c funnel input

`09_plot_rescue_temperature_panels.py` defaulted to three `ToxFilter_data` `summary_unan5`
directories
(`bindcraft_rescue_mfix{_T01A1011,,_T10}/summary_unan5/funnel_per_temperature.csv`). Those
are dated **2026-08** and predate both the **2026-09-03** naturalness fix and the
**2026-10-15** canonical switch, so running the documented command rebuilt a figure that
matched nothing shipped. The canonical funnel has been tracked in the repo since
**2026-10-18**; `--funnels` still selects another rule.

## 5-class confusion matrix could not be refreshed from a clone

`collect_figures.py` pointed at the PNG inside the gitignored 5class tree until
**2026-10-18**, so this was the one CM a clone could never refresh even after its counts
table was tracked. It now reads the renderer's output like the other four.

## Score-distribution supplemental

`figures/scripts/panel_untested_score_dist.py` replaced, on **2026-10-15**, the three
separate single-library densities that stage 05b used to emit.

## Release bundle contents

`tools/package_for_release.py`:

- The `_no_mpnn` CAR-T arm was missing while the `_mpnn` arm shipped twice.
- `12k_mpnn_global_id_sequence_embeddings.csv` was dropped **2026-10-19**. It was a second
  copy (182 MiB) carrying the same 9,156 `global_id`s as `_mpnn` but with the
  always-prepend-M sequences the M-fix retired (rel L2 0.105 from `_mpnn`), and nothing in
  the repo produces or reads it.

## Renamed scripts

- `07b_plot_temp_panels_umap_grouped.py` was `07c_plot_temp_panels_viridis_variants.py`
  until **2026-09-24**.

## Retired naturalness arm

`outputs_03_thresh_p75/` is the retired metagenomic-only tree. A default stage-03 run writes
`outputs_03_threshnat_p75/` instead (`--nat-arm natural`, the default).

- `aux_seed_sensitivity_report.py` read the retired tree, so the seed-sensitivity report was
  describing a rule current runs no longer even write.
- `collate_seed_predictions.py` — any `collated/` table produced before **2026-10-19** came
  from the retired tree, under the legacy rule. *(This warning is still live and is retained
  in the source.)*

## Monoculture plate numbering

`validation/monoculture/Plotting_monoculture/Rescue/tidy_monoculture_od.py`: the contaminated
second physical run was dropped, so `trial` 2 refers to `"Rescue trial 3.csv"`. Every plate is
corrected by its own blanks; there is deliberately no way to import another plate's baseline,
because the one plate that needed it (the trial-2 run, all of whose blanks were contaminated)
is no longer in `PLATES`. *(Both facts are load-bearing for reading the data and are retained
in the source.)*

## The NatFilter trainer carried the retired metagenomic-only override

`02_train_natfilter.py` built its second evaluation tree with
`P(meta) / [P(meta) + P(bc)] >= 0.2` until **2026-10-19**, long after every downstream
consumer moved to the canonical relaxed rule — naturalness is metagenomic ∪ uniref, so the
ratio is taken over both and reduces to `P(bc) <= 0.80`. Its QC tables therefore described a
rule the pipeline no longer runs, and it was the last metagenomic-only copy under `train/`.

Measured before the switch, seed 5132030 on the 16,938-row `Test_combined`: 12 labels and
**8** naturalness flags move, every one in the permissive direction and none lost, which is
the monotonicity the rule claims. Four of the eight are BindCraft designs (22 → 26 of 1,344
called natural). Nothing reads that tree, so no shipped artifact moved.

The same run confirmed the trainer is **bit-reproducible**: retraining at a fixed seed on
fixed splits reproduced the shipped bundle to 4.4e-13 max |Δproba| with zero prediction
disagreements. Changing the *seed* is a different matter — it reselects the class downsample,
and two seeds share only 24% (metagenomic) and 13% (uniref) of their kept training rows,
because the minority bindcraft class forces those two down to 24% and 13.5% of their rows.

Its output directory was `outputs_02_natfilter_thresh_unused`, renamed to
`outputs_02_natfilter_threshnat` to match stage 03. The bundles still pickle a `threshold`
key; shipped copies hold **0.15**, a snapshot of a module default that diverged from
inference for 95 days. Nothing reads it to make a decision — all six `threshold_from_bundle`
call sites are passed the BC toxicity bundle — so it survives only as provenance.

## ToxFilter Stage-2 grid reductions

The reasoning behind `01_train_toxfilter.py`'s per-head Stage-2 narrowing, removed from the
source **2026-10-19**:

- `colsample_bytree` is not swept because PCA features are already decorrelated.
- `learning_rate` 0.01 was dropped as too slow to converge within Stage 2.
- The two widest MLP nets, `(256,128)` and `(128,64,32)`, are offered to the metagenomic head
  only; the bindcraft head has roughly a quarter of the data.

The split sizes quoted in those comments had drifted. Measured across all five canonical
seeds: `Train_bindcraft` 5,359–5,407 and `Train_metagenomic` 22,436–22,573, against the
`~4.7k` and `~20k` claimed. A `~940 samples per 5-fold` figure was dropped rather than
refreshed: it was the held-out fold size under the old total, not the ~4.3k rows an estimator
actually fits on per fold, so it understated the training data roughly fourfold and the
overfitting argument it supported rested on the wrong quantity.
