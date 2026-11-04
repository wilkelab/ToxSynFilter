# FIGURES.md — panel → script → working directory → input

The map a reproducer needs to rebuild one panel. [`PROVENANCE.md`](PROVENANCE.md) covers the
pipeline upstream of the figures; the [repo-root README](../../README.md) covers install and
the external data bundle.

## Regenerate

```bash
bash paper/tools/render_all_figures.sh --list   # every target: name, tier, cwd, note
bash paper/tools/render_all_figures.sh          # dry run of the quick set — touches nothing
bash paper/tools/render_all_figures.sh --run    # quick set (32 of 45 targets), then collect
```

`--full` swaps the 2 quick stand-ins for the 6 slow targets that re-run inference or DESeq2
(36 total); `--heavy` adds the 7 that retrain, re-embed or recompute SHAP (43 total). Naming
a target runs it whatever its tier; `--help` for the rest. A `--run` collects when it
finishes; `--collect-only` copies existing renders without re-running a producer, and
`python paper/figures/scripts/collect_figures.py --check` reports gallery staleness and
copies nothing. Six targets rewrite a published
value and print `SKIPPED` without `--allow-destructive`: `cluster_split`,
`natfilter_5class`, `umapsweep_full`, `1c`, `shap_full`, `4a_cache`. Panels the quick set
skips stay as the tracked copies in `paper/figures/supplemental/`, so a quick run still
leaves the gallery complete.

## Conventions

**`cwd` is load-bearing** — several producers write to relative paths, so launching one from
the wrong directory puts its output somewhere the collector never looks. `root` = repo root,
`own` = the script's own directory, `any` = repo-anchored and cwd-independent. Path
shorthand: `PIPE/` = `ToxSynFilterPipeline/`, `FI/` = `paper/data/figure_inputs/`, `MONO/` =
`paper/validation/monoculture/Plotting_monoculture/`. Representative seed for single-seed
panels: **5132030**.

## Main

| Figure | Panels | Script |
|---|---|---|
| 1 | C–D | `paper/figures/figure1.py` — 1b renders on its own and Figure 1 is assembled by hand |
| 2 | A–B | `paper/figures/figure2.py` |
| 3 | B–E | `paper/figures/figure3.py` |
| 4 | A–E | `paper/figures/figure4.py` |
| 5 | B–D | `paper/figures/figure5.py` |

All five run from the repo root with no arguments and write to `paper/figures/_renders/`; a
panel module run alone writes under `outputs_std_explore/` instead. Panels 1a, 3a and 5a are
schematics drawn outside this repo — nothing here produces them, and they are placed beside
the composite when the page is laid out.

### What each panel reads

Two main panels need the external bundle: **2a**, which reads the seed-5132026 split CSVs,
and **5b**, which reads the stored rescue `umap_cache.npz`. Every other main panel reads a
tracked file under `FI/` and renders from a bare clone, so `figure2.py` and `figure5.py` are
the only composites that cannot. Rebuilding a tracked input is a separate question — the
producer targets for 2b and 4a do need external data even though the panels do not.

| Panel | Module | Reads |
|---|---|---|
| 1b | `fig1/supp_dist_log2fc.py` | both `paper/data/T2_M1_vs_M2_DESeq2_shrunken_{7k,30k}.csv`; one run writes Figure 1b from the 7k table and the supplemental `dist_log2FC_meta` from the 30k |
| 1c | `fig1/panel_1c.py` | `paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv` |
| 1d | `fig1/panel_1d.py` | `MONO/monoculture_od_combined_tidy.csv`, trial 2, induced arm only |
| 2a | `fig2/panel_2a.py` | the seed-5132026 split CSVs (external), train and test pooled |
| 2b | `fig2/panel_2b.py` | `FI/Fig2_PCA_embeddings/pca_coords.csv` + `pca_meta.csv`. Target `2b_coords` rebuilds them from the seed-5132026 splits into `PIPE/outputs/Fig2_PCA_embeddings/`, from which they are copied in |
| 3b | `fig3/panel_3b.py` | `FI/model_training_0611/seed_5132030/01b_crosscheck_toxfilters/crosscheck_predictions.csv`. Tracked, so the panel renders from a bare clone; target `3b` (`train/01b_crosscheck_toxfilter.py`) is its only producer |
| 3c | `fig3/panel_3c.py` | the same file, BC head on the bindcraft split |
| 3d | `fig3/panel_3d.py` | `FI/natfilter_test_cm/nattest_cm_counts_canonical.csv`, published by `paper/tools/export_figure_tables.py --panel 3d` |
| 3e | `fig3/panel_3e.py` | `FI/figure_tables/funnel_seed_*.csv`, published by `--panel 3e` |
| 4a | `fig4/panel_a.py` | `FI/PCA_UMAP/umap_coords_cache.csv`. The loader prefers the cache with no freshness check, so a refit over a changed row set silently moves the published coordinates |
| 4b | `fig4/panel_b.py` | `FI/eval_natfilter_3class_on_generated/confusion_matrix_summary_canonical.csv`, published by `--panel 4b` |
| 4c | `fig4/panel_c.py` | the three `*_od_tidy.csv` under `MONO/`, trial 1, induced arm only |
| 4d | `fig4/panel_d.py` | `FI/figure_tables/leah_canonical/predictions.csv` |
| 4e | `fig4/panel_e.py` | the same file; a sequence passes when it is nontoxic and called metagenomic or uniref |
| 5b | `fig5/panel_5b.py` | the stored `umap_cache.npz` (`data_paths.RESCUE_UMAP_CACHE`, external) |
| 5c | `fig5/panel_5c.py` | `FI/rescue_funnel/funnel_per_temperature_canonical.csv`. Draws T=0.3 through T=10 and leaves out the T=100 rows the table also holds, so it shows one fewer temperature than 5b |
| 5d | `fig5/panel_5d.py` | `MONO/Rescue/pooled/rescue_pooled_tidy.csv`, written by `tidy_monoculture_od.py` |

## Supplemental

`--list` prints every target's name, tier, `cwd` and note, but not the command it runs. The
rows below add what those notes leave out. Three targets print no note at all: `seedsens` runs
`PIPE/qc/aux_seed_sensitivity_report.py`, `vennoverlap` runs
`PIPE/inference/05c_venn_testset_overlap.py`, and `natalone` runs
`paper/figures/scripts/natfilter_alone_enrichment.py`.

| Target | Invocation detail | cwd |
|---|---|---|
| `natgen` | `inference/eval_natfilter_3class_on_generated.py` — cwd **must** be `PIPE/`; its `OUTPUT_DIR` is cwd-relative | `PIPE/` |
| `untested_full` | `05_predict_general_DF_inference_multiseed.py` **requires `--embeddings` and `--output-dir`** (a bare run exits with an argparse error naming both; `--config` can supply them instead), once per arm over `<data-root>/joint_untested_csvs_BC_BG_RF3/{bindcraft,boltzgen,rfdiffusion3}_joint_embeddings.csv` into `PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}`, then `05b_venn_unanimous_per_seed.py`. **`--nat-threshold 0` is required**: any value above 0 suffixes the output dir `_natrelaxed`, which `vennunan` does not read, and the 0 makes `double_pass__<seed>` the base-rule group the panel draws as its baseline — the relaxed group comes from the stored `bc_nat_prob__<seed>`, so one base-rule run supplies both. Follow with `export_figure_tables.py --panel untested`. Run it via the target, not by hand | root |
| `shapbees` | `09_shap_pc_property_analysis.py --from-slices --out-dir paper/data/figure_inputs/shap_pc_property_0611 --filters BC` (and again with `--filters NAT --svm-decision-function`). Without `--out-dir` it globs the gitignored default tree and finds nothing. `--from-slices` reads the tracked `_shap_slices/shap_*.npy` and skips KernelSHAP, which is why it reproduces the shipped beeswarms and `shap_full` does **not** — KernelSHAP is unseeded | root |
| `suppnomp` | `04_predict_leah.py --embeddings <data-root>/12k_esmc_embeddings_no_mpnn.csv --output-dir PIPE/outputs_model_training_0611/seed_5132030/outputs_04_LEAH_no_mpnn`; every other flag stays default. The output directory name **must** contain `no_mpnn` — the script reads it to place the ROC legend | root |
| `ablation` | `aux_matched_hyperparam_comparison.py --seed <S> --splits-dir <data-root>/splits_mfix0611_seed<S> --output-dir PIPE/outputs_model_training_0611/seed_<S>/outputs_dataset_ablation_QC`. The target runs seed 5132030 only; repeat per seed for the full supplemental | root |
| `readcounts`, `1c`, `deseq30k` | `Rscript PlotDistribution.R`; `Rscript DESEQ2_pipeline_080426.R {7k,30k}` | `paper/R_scripts/`, `paper/R_scripts/Deseq2_pipeline/` |
| `rescueumap_each`, `rescuepanels`, `5d` | the rescue and rescue-monoculture plotters read relative paths | `own` |
| `sentinel`, `suppmono`, `monobytrial` | the monoculture plotters take `--tidy`/`--outdir` relative to their own directory | `MONO/`, `MONO/RFD3/` |
| `volcanometa` | `scripts/supp_volcano_meta.py` calls Figure 1c's `draw()` on the 30k table, so the supplemental and the manuscript panel cannot drift apart in style | root |
| `natpred` | `natpred_contrast/03_plot_distributions.py --rule canonical --rank-by d`; reads the tracked `FI/natpred_contrast/` tables, so it redraws from a bare clone | root |
| UMAP lookalikes | not a target: `umap_neighbors_sweep.py --report-only` → `summarize_overlap_report.py --report-csv ... --out-suffix _nn15_rs<S>` (per replicate seed) → `analyze_lookalike_toxicity.py` | `any` |
| ESM-C pLL | not a target: `paper/PropertyAnalysis/esmc_pll_vs_natfilter.ipynb`, run top to bottom — both panels in one run. See "ESM-C pLL run order" below | `any` |
| K+E cross-paper comparison | not a target: `paper/PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb`, run top to bottom. Writes to a gitignored directory, so `collect_figures.py --check` reports it MISSING until run | `any` |

## Monoculture tidy chain — the step no target runs

Every monoculture target consumes a `*_od_tidy.csv` that no target produces.

1. **Per plate** — `tidy_monoculture_od.py` blank-corrects one plate export and writes
   `monoculture_od<prefix>trial2_tidy.csv`. Three copies exist and they are **not**
   interchangeable: `MONO/tidy_monoculture_od.py` (metagenomic plate),
   `MONO/RFD3/tidy_monoculture_od.py` (RFd3 / BC / BoltzGen / LEAH plates) and
   `MONO/Rescue/tidy_monoculture_od.py` (rescue plate — the only one a target runs, in `5d`).
   Overwrite hazard: a bare run writes `monoculture_odtrial2_tidy.csv` into its own
   directory, which is the tracked table step 2 reads.
2. **Pool the two trials** — `MONO/combine_trials.py` reads `monoculture_od_tidy.csv`
   (trial 1) and `monoculture_odtrial2_tidy.csv` (trial 2), drops the known-bad trial-1
   samples in its `EXCLUDE_PER_TRIAL`, adds `well_uid` / `replicate_uid` and writes
   `monoculture_od_combined_tidy.csv`. It applies no trial-offset correction, so form ratios
   within a trial before pooling. It is in no target and has to be run by hand.

## ESM-C pLL run order

One notebook run writes both panels, `pll_auroc_and_roc.png` and
`pll_auroc_by_generator.png`. **Steps 1–2 can be skipped** — the tables they produce are
tracked in `FI/esmc_pll/`, so the notebook runs on CPU in a few minutes. Recomputing them
wants a GPU: the score is one masked forward pass per residue.

**Step 3 alone is still not enough on a fresh clone.** The notebook reads
`PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}/predictions_per_seed.csv` for its
`bc_nat_prob__5132030` column. That is step-05 output and gitignored, and the tracked
`figure_tables/` slim copies are **not** a stand-in — no cell reads them. Run target
`untested_full` first, or the notebook raises partway and writes neither panel.

1. `python paper/PropertyAnalysis/build_pll_inputs.py` — writes
   `_input_bindcraft_labelled.csv`, `_input_natural_gpu{0,1}.csv`,
   `_input_uniref_test_sh{0..7}.csv` and `_natural_manifest.csv` from
   `splits_mfix0611_seed5132030/`. There is no `Test_uniref.csv`: the held-out uniref rows
   come out of `Test_combined.csv` where `source_class == "uniref"`. The manifest is the only
   thing labelling a scored row uniref or metagenomic — the pLL score files carry no source class.
2. `compute_esmc_pll.py` once per set, plus `validate_esmc_pll_shuffle.py` for the control.
   Every `--output` lands in `paper/PropertyAnalysis/outputs_esmc_pll/`; copy the resulting
   `pll_*.csv` into `FI/esmc_pll/`, which is where the notebook reads them from:

   | `--input` | `--id-col` / `--seq-col` | `--output` |
   |---|---|---|
   | `outputs_esmc_pll/_input_natural_gpu{0,1}.csv` | `ID` / `sequence` | `pll_natural_gpu{0,1}.csv` → `FI/esmc_pll/` |
   | `outputs_esmc_pll/_input_uniref_test_sh{0..7}.csv` | `ID` / `sequence` | `pll_uniref_test_sh{0..7}.csv` → `FI/esmc_pll/` |
   | `outputs_esmc_pll/_input_bindcraft_labelled.csv` | `ID` / `sequence` | `pll_labelled_bindcraft.csv` → `FI/esmc_pll/` |
   | `PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}/predictions_per_seed.csv` | `design_id` / `sequence` | `pll_untested_{bindcraft,boltzgen,rfd3}.csv` |

   `validate_esmc_pll_shuffle.py` takes no input path — it reads seed 5132030's
   `Test_combined.csv` itself, keeps `--n` metagenomic and `--n` uniref rows, and writes
   `pll_shuffle_control.csv`, which the notebook refuses to run without.
3. Run the notebook top to bottom, then
   `python paper/figures/scripts/collect_figures.py --only supplemental`.

Keep all eight `pll_uniref_test_sh*.csv` in place. The notebook collects them with a glob, so
if they go missing it matches nothing and the natural group silently falls back to 68,199 rows
instead of 78,183 with no error, dropping the held-out uniref sequences from every pooled
number. PLL is per sequence, so which shard a sequence lands in changes nothing; a CPU
re-score lands ~8e-4 from the stored GPU values, enough to flip only a vote-boundary sequence.

Other inputs: `models/ToxSynFilter_5seeds/seed_5132030/natfilter_pca20.pkl`,
`paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv`, the seed-5132030 splits (external).

## Figure inputs under `FI/`

| Dir under `FI/` | Feeds |
|---|---|
| `model_training_0611/seed_<S>/` | Fig 3b, 3c, the OOF curve panels, the seed-sensitivity report |
| `eval_natfilter_3class_on_generated/` | Fig 4b (`render_confusion_matrices.py` key `natgen`) |
| `unanimous_tox_BC_GSAF/` | Fig 5 rescue parents |
| `natfilter_test_cm/` | Fig 3d (key `nattest`) |
| `rescue_funnel/` | Fig 5c survival bars |
| `figure_tables/` | Fig 3e funnel, Fig 4d, 4e, supp `untested_score_dist` |
| `5class/` | supp 5-class NatFilter CM (key `nat5`) |
| `neighbors_sweep/` | supp UMAP neighbours sweep + UMAP lookalikes |
| `PCA_UMAP/` | supp UMAP before/after clustering + Fig 4a's coordinate cache |
| `esmc_pll/` | the ESM-C pseudo-likelihood notebook and its two supplementals |
| `shap_pc_property_0611/seed_<S>/` | the SHAP beeswarms and PC-property heatmaps |
| `Fig2_PCA_embeddings/` | Fig 2b |
| `untested/` | a tracked copy of stage 05's output; no script reads it from here. Copy `<Set>_predictions_per_seed.csv` to `PIPE/outputs/untested_<Set>/predictions_per_seed.csv` to satisfy the `vennunan` arms and the pLL notebook without re-running stage 05 |

Three of these cannot be reproduced by re-running, so the stored file *is* the figure:

| File | Why |
|---|---|
| `5class/confusion_matrix.csv` | the trainer calls `mmseqs easy-cluster`, which picks representatives unseeded |
| `neighbors_sweep/umap_sweep_cache/coords_*.npy` | the sweep fits pass no `random_state` |
| `natpred_contrast/` | supp `natpred_distributions_canonical_byd`; `natpred_metrics.csv.gz` is the per-design metric table with the sequences dropped |
| `shap_pc_property_0611/**/_shap_slices/*.npy` | KernelSHAP's perturbation sampling takes no seed, so `shap_full` does not reproduce them — `--from-slices` redraws the shipped beeswarms |

Two more are reproducible but easy to lose. The `PCA_UMAP/` fits are seeded
(`random_state=1282026`), so a refit over the *same* rows lands on the same coordinates —
over a changed row set it silently moves every published point, because
`umap_coords_cache.csv` is preferred with no freshness check. In
`umap_coords_before_after_clustering.csv` only the UMAP is seeded: which representatives the
"after" panel plots comes from unseeded `mmseqs easy-cluster`. The
`*_lookalikes_nn15_rs*.csv` are fully reproducible — that report fit is seeded, replicate
seeds 0–9.
