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
  `apply_nat_ratio` now routes the canonical arm to
  `argmax(metagenomic, uniref)`.
- **Fig 3d** — see above; its counts were a literal in the renderer.

**Three copies of the naturalness rule existed before 2026-10-14.** It now lives in
`toxsynfilter.py` — see "The shared layer left the rescue pipeline" below. Do not add another.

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
`outputs_03_threshnat_p75/` instead; the rename is unconditional, and the `--nat-arm` flag
that used to select it was removed with the meta arm.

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

## The shared layer left the rescue pipeline

Until **2026-10-19** the NatFilter decision rule and the CPU model-bundle helpers lived in
`ToxNatFilterPipeline/bindcraft_rescue_pipeline/rescue_lib.py`, and nine things upstream of
that pipeline imported them from there: `predict.py` (the public entry point), stages 03, 05,
06, 04b and `eval_natfilter_3class_on_generated`, `tools/natfilter_cm_tables.py`, the
NatFilter trainer, and `tests/test_nat_ratio.py` (since retired). Each did it by inserting the rescue
directory onto `sys.path`.

They now import `toxsynfilter.py` at the repo root, which depends on nothing else in the repo
(pickle, pathlib, numpy) so any stage can take it. `rescue_lib` re-exports every moved name,
so the six rescue-internal scripts were not touched — including `_bindcraft_af2_driver.py`,
which runs in the separate BindCraft conda env and still needs nothing beyond numpy.

What moved: `MODELS_ROOT_DEFAULT`, `N_EMBED_DIMS`, `NAT_CLASSES`, `BC_IDX`/`META_IDX`/
`UNIREF_IDX`, `BC_PRECISION_TARGET_DEFAULT`, `SEED_DIRS`, `ALL_SEEDS`, `NAT_RATIO_DEFAULT`,
`load_bundle`, `predict_class`, `predict_scores`, `predict_proba_class`,
`threshold_from_bundle`, `resolve_seed_paths`, `_glob_single`, `apply_nat_ratio`,
`nat_out_suffix`. What stayed: `AA3TO1`, `parse_seq_id`, `safe_design_name`,
`resolve_parent_pdb`, `parse_pdb_chains`. Verified behaviour-identical — the whole suite, 18
tests at the time, passed and `predict.py` reproduced `tests/expected_predictions.csv` byte
for byte.

One semantic change came with it. The NatFilter trainer's own copy of the rule had **no
zero-guard**, so `--threshold 0` made `ratio >= 0` trivially true and promoted *every*
bindcraft call to natural. The shared function starts with `if not threshold or threshold
<= 0: return base_pred`, so `--threshold 0` now disables the override, which is what 0 means
everywhere else in the repo. At the 0.2 default and any positive value the two are
bit-identical, and the orchestrator passes no `--threshold`, so no shipped artifact moved.

## Three panels stopped coming from a retired experiment's dump

Until **2026-10-20**, Fig 3d, Fig 4b and the supplemental `untested_score_dist` rendered from
gzipped intermediate tables written by `tools/natfilter_rule_sensitivity.py` — a one-off
2026-10-13 analysis (`240992f`) whose own deliverable,
`docs/NATFILTER_RELAXED_SENSITIVITY.md`, was untracked two days later in `1980011` and is
recoverable only with `git show 240992f:docs/NATFILTER_RELAXED_SENSITIVITY.md`. The script
outlived its report and four consumers latched onto its output.

Every one of those tables already had a native producer:

- **Fig 3d** is a `crosstab(source_class, pred_nat)` of stage 03's own
  `outputs_03_threshnat_p75/test_combined_all_predictions.csv`. Single seed (5132030) by
  design — the per-seed test splits are near-disjoint, pairwise Jaccard 0.108–0.117, so a
  five-seed mean would average over different evaluation sets.
- **Fig 4b** is written by `inference/eval_natfilter_3class_on_generated.py` itself. Its
  output was already byte-identical to the derived table; the derived copy was a four-day
  stopgap from 2026-10-15, when that stage still had no relaxed rule.
- **`untested_score_dist`** needs no probability matrix at all. The three class probabilities
  sum to 1, so the override reduces exactly to `P(bindcraft) <= 1 - threshold`, and stage 05
  already stores that per seed as `bc_nat_prob__<seed>`.

`tools/export_figure_tables.py` now publishes all three tracked tables from those producers,
verified byte-identical, and the panel became a pure plotter — its base-rule self-check went
with the dump, since there is no longer a second derivation to check against. Deleted:
`natfilter_rule_sensitivity.py`, `natfilter_cm_tables.py`, `rescue_tier2_counts.py` and the
orphaned `figure_tables/untested_probs.csv.gz`.

Nothing in the dump was irreplaceable: re-scoring any stable embedding CSV through the shipped
bundles reproduces it with **0 prediction disagreements over 269,088 row-seeds**, max |Δproba|
3.9e-13. The much-repeated "rescue embeddings don't reproduce their stored predictions" caveat
is about the **ToxFilter** head in the run-1 tree, not NatFilter — all 10,002 run-1 rows ×
5 seeds re-score exactly. Do not re-score Fig 5c's toxicity half, though: 13 of 12,000
variants move the 5/5 gate, and the AF2 / Tier-2 verdicts are unrecomputable.

`rescue_tier2_counts.py` never fed Fig 5c. The panel reads the tracked
`outputs/rescue_funnel/funnel_per_temperature_canonical.csv`, whose Tier-2 column is populated
(161 passes over 7 of 12 rows) because `06_summarize_rescue_funnel.py` was re-run with
`--tier2-csv`. Stage 09's two `sys.exit` guards now name that re-run rather than the retired
pooling workaround.

**Each published table now carries a `provenance.json`** naming the producer, the source file,
the naturalness rule and threshold, and the repo commit. It has no timestamp, so re-publishing
an unchanged table leaves the working tree clean. This exists because nothing inside these
CSVs records which rule produced them and the two stage-03 trees differ by four characters —
a question that had cost repeated archaeology.

## The metagenomic-only arm was removed from the shared rule

`apply_nat_ratio` carried an `arm` parameter until **2026-10-19**: `"natural"` (metagenomic ∪
uniref) and `"meta"`, the metagenomic-only numerator retained to reproduce
`outputs_03_thresh_p75`. The meta arm was the same conceptual error that was removed from the
pass/fail rule on 2026-09-03 — uniref is a natural class — surviving one layer down in the
override. It is gone, along with the `arm` parameter itself; `dest` remains, with `"auto"`
now simply meaning `"argmax"`.

What that cost: `outputs_03_thresh_p75` can no longer be regenerated from the shared rule,
and the test that existed to pin it byte-for-byte went with it. Defensible because the
relaxed rule has been the shipped default since 2026-10-15 with every panel republished,
`collate_seed_predictions` reads the relaxed tree, and `tools/natfilter_rule_sensitivity.py`
still implements the old numerator itself in order to verify the already-shipped tree.

Knock-ons, all behaviour-preserving: stage 03 lost its one-choice `--nat-arm` flag and the
always-true branch behind it, the orchestrator stopped passing it, and the three places that
printed `arm=` were reworded. `tools/natfilter_cm_tables.py` lost its `--arm meta` choice.
`tests/test_nat_ratio.py` lost the cases that only compared arms. The `dest` parameter, which
could collapse both natural classes onto metagenomic, was removed on **2026-10-22** once it
was clear no caller passed it — that collapse is what froze the UniRef50 column of Fig 3d
and Fig 4b.

**The single-source claim now holds for the decision rule**, with one deliberate exception.
`tools/natfilter_rule_sensitivity.py` keeps a hardcoded metagenomic-only copy, labelled as
such. It is not wrong where it is consumed: every downstream reader re-derives the canonical
rule from the stored `p_bc` / `p_meta` / `p_uniref` columns, `tools/export_figure_tables.py`
drops the rule-derived columns from the tracked slim tables entirely, and
`tools/rescue_tier2_counts.py` uses the legacy column only as a monotonicity assertion. No
figure number depends on it.

Stage 03 still keeps its own `load_bundle` / `predict_class` / `predict_scores` /
`threshold_from_bundle`. Do not mechanically swap it onto the shared `threshold_from_bundle`:
03's local version takes a third `explicit_threshold` argument and returns a
`(threshold, source)` tuple, so it honours `--bc-tox-threshold`, while the shared one takes
two arguments and returns a bare float.

Stages 05 and 06 each carried a private `resolve_seed_paths` that shadowed the shared one and
differed from it by two things: a `[Platt] using calibrated BC bundle: <name>` stdout line and
a multi-match `sys.exit` that listed the conflicting paths. The local copies were deleted
**without** porting either improvement into the shared function, so both were lost: no script
now records which BC bundle a run loaded, and the shared function silently prefers an
`AP-based_BC_platt/` bundle over `AP-based_BC/`. Dormant in the current tree — no
`AP-based_BC_platt` directory exists — but `--models-root` is user-settable on both stages,
so a run against a Platt-bearing tree substitutes a recalibrated model with no record of it.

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

## The unit-test suite narrowed to predict.py

Removed **2026-10-30**: `tests/test_nat_ratio.py`, `tests/test_cart_teams.py` and
`tests/test_embed_cache.py`. The code they pinned is all still live — `apply_nat_ratio` in
`toxsynfilter.py`, `resolve_teams` in `figures/cart_teams.py`, `load_cache_dir` in
`ToxNatFilterPipeline/data_prep/embed_sequences.py` — and the asserts are recoverable with
`git show 078bc07:tests/test_nat_ratio.py`. The `resolve_teams` cases are the ones worth
knowing went away: merging `team` into a table that already carries it collides into
`team_x`/`team_y`, every sequence then forms its own cluster, and the Fig 4e bootstrap CI
collapses while the plotted recovery rate does not move, so the panel renders *more*
confident than the data with nothing visibly wrong.

`tests/test_predict.py` took on the encode step in exchange. Its default case runs
`predict.py --fasta inference/input/example_seqs.fasta`, which puts ESM-C on the test path;
the first run anywhere downloads the esmc_300m weights (1.33 GB, public HuggingFace repo, no
account or token). That case compares probabilities at `atol=0.02` and deliberately ignores
`toxic`, `n_seeds_toxic`, `tox_confidence` and `passes_double_filter`, because a CPU re-embed
sits ~3e-3 relative L2 from the stored GPU embeddings and that is enough to carry one of the
12 sequences across a seed's toxicity threshold. The exact `rtol=1e-6` comparison against
`tests/expected_predictions.csv` stays, reading `tests/example_embeddings.csv`, where the
embedding is fixed and there is no drift to tolerate.
