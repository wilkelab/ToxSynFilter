# FIGURES.md — which script made which figure

Upstream of the figures: [`PROVENANCE.md`](PROVENANCE.md).

**To regenerate every figure, run:**

```bash
bash paper/tools/render_all_figures.sh --list    # targets, tiers, working dirs
bash paper/tools/render_all_figures.sh           # dry run of the quick set — touches nothing
bash paper/tools/render_all_figures.sh --run     # quick set (32 targets), then collect + --check
bash paper/tools/render_all_figures.sh --run --full      # everything (39), hours
bash paper/tools/render_all_figures.sh --run ablation    # one slow target by name
bash paper/tools/render_all_figures.sh --run fig3        # one whole manuscript figure
```

It runs each script below in its required working directory, then copies the results into
`paper/figures/main/` and `paper/figures/supplemental/`. A main figure arrives as one image; the
supplementals arrive as single panels.

**The default is a quick run**: every panel rebuildable from a stored table or a coordinate
cache. It skips the slow-tier targets — the ones that retrain, re-run inference, recompute
SHAP, refit UMAPs or rewrite the DESeq2 label directory; `--list` prints each target's tier.
Those panels are already tracked in `paper/figures/supplemental/`, so
a quick run still leaves the gallery complete — the collector will list them as
stale/absent, which is expected. Naming a target runs it regardless of tier.

What the slow steps cost, and what stands in for them on a quick run:

| Slow target | Why it is slow | Quick stand-in |
|---|---|---|
| `shap_full` | recomputes SHAP over the SVM | `shap` → `09c_regenerate_heatmaps.py`, heatmaps from the stored `pc_property_correlations.csv`. The beeswarms rebuild separately from the tracked `_shap_slices/shap_*.npy` with `09_shap_pc_property_analysis.py --from-slices` (seed 5132030, `BC/` and `NAT_dscore/`), which skips KernelSHAP entirely. KernelSHAP is unseeded, so the stored slices — not a fresh recompute — are what reproduces the shipped panels |
| `umapsweep_full` | refits every UMAP; unseeded, so it moves published coordinates | `umapsweep` → `--replot`, draws from `umap_sweep_cache` and fits nothing |
| `untested_full` | 5-seed inference over three design sets | `suppscore` → `panel_untested_score_dist.py`, from the tracked `figure_tables/` slim copies |
| `ablation` | the only target that genuinely refits models (`pipe.fit`) | none |
| `3b` | full inference over the external splits | none — `01b_crosscheck_toxfilter.py` is the only producer of `crosscheck_predictions.csv`, which panels 3b and 3c both read |
| `suppke` | 12k CAR-T inference | none |
| `suppnomp` | the no-MPNN CAR-T arm — only ~1 min, but needs the external embeddings | none |
| `1b`, `deseq30k` | DESeq2 (~1 min each) — but `1b` rewrites the toxicity-label directory | none |

`4a_cache`, `5b`, `5c`, `curves01`, `natauroc` and `umapclust` are already cache- or
stored-table-backed, so they sit in the quick set and never refit anything.

Collecting on its own (the collector copies, it does not render):

```bash
bash paper/tools/render_all_figures.sh --collect-only
python paper/figures/scripts/collect_figures.py --check   # staleness only
```

**`cwd` is important** — several scripts write to relative paths. `root` = repo root,
`own` = the script's own directory, `any` = repo-anchored, cwd-independent.

Path shorthand: `PIPE/` = `ToxSynFilterPipeline/`, `MONO/` = `paper/validation/monoculture/Plotting_monoculture/`,
`FI/` = `paper/data/figure_inputs/` — every tracked publication input, so each panel below
renders from a bare clone unless its Reads column names an external path.
Representative seed for single-seed panels: **5132030**. The three `*a` schematics are drawn
outside this repo and have no producer.

## Main

One script draws one whole figure. All five run from the repo root and need no arguments.

| Figure | Panels | Script |
|---|---|---|
| 1 | B–C | `paper/figures/figure1.py` |
| 2 | A–B | `paper/figures/figure2.py` |
| 3 | B–E | `paper/figures/figure3.py` |
| 4 | A–E | `paper/figures/figure4.py` |
| 5 | B–D | `paper/figures/figure5.py` |

Panels 1a, 3a and 5a are schematics drawn outside this repo. Nothing here produces them;
they are placed beside the composite when the page is laid out, along with panel letters.

To render a single panel instead of a whole figure, run its module directly — for example
`python paper/figures/fig3/panel_3d.py`. The panel writes a standalone PNG into
`paper/figures/_renders/` and uses the same `draw()` the composite calls, so the two cannot
disagree.

### What each panel reads

Nothing here trains, predicts or embeds; every panel replays a stored table or cache.

| Panel | Module | Reads |
|---|---|---|
| 1b | `fig1/panel_1b.py` | `paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv` |
| 1c | `fig1/panel_1c.py` | `MONO/monoculture_od_combined_tidy.csv`, trial 2, induced arm only |
| 2a | `fig2/panel_2a.py` | the five seed-5132026 split CSVs, train and test pooled |
| 2b | `fig2/panel_2b.py` | `FI/Fig2_PCA_embeddings/pca_coords.csv`. Tracked, so the panel needs no external data; `aux_compute_PCA_embeddings.py` rebuilds it from the seed-5132026 splits and writes to `PIPE/outputs/`, from which it is copied in |
| 3b | `fig3/panel_3b.py` | `crosscheck_predictions.csv`, written by `train/01b_crosscheck_toxfilter.py` |
| 3c | `fig3/panel_3c.py` | the same file, BC head on the Bindcraft split |
| 3d | `fig3/panel_3d.py` | `FI/natfilter_test_cm/`, published by `paper/tools/export_figure_tables.py --panel 3d` |
| 3e | `fig3/panel_3e.py` | `FI/figure_tables/funnel_seed_*.csv` — the canonical `outputs_03_threshnat_p75` tree |
| 4a | `fig4/panel_a.py` | `FI/PCA_UMAP/umap_coords_cache.csv`. Cached on purpose: the loader prefers it with no freshness check, so a refit over a changed row set silently moves the published coordinates |
| 4b | `fig4/panel_b.py` | `FI/eval_natfilter_3class_on_generated/`, published by `--panel 4b` |
| 4c | `fig4/panel_c.py` | the three `*_od_tidy.csv` under `MONO/`, trial 1, induced arm only |
| 4d | `fig4/panel_d.py` | `FI/figure_tables/leah_canonical/predictions.csv` |
| 4e | `fig4/panel_e.py` | the same file; a sequence passes when it is nontoxic and called metagenomic or uniref |
| 5b | `fig5/panel_5b.py` | the stored `umap_cache.npz`; never refits |
| 5c | `fig5/panel_5c.py` | `FI/rescue_funnel/funnel_per_temperature_canonical.csv`. Draws T=0.3 through T=10 and leaves out the T=100 rows the table also holds, so this panel shows one fewer temperature than panel 5b |
| 5d | `fig5/panel_5d.py` | `MONO/Rescue/pooled/rescue_pooled_tidy.csv`, written by `tidy_monoculture_od.py` |

The old per-panel producers still exist and still make the supplemental panels listed
below. They no longer feed `paper/figures/main/`.

## Supplemental

| Output | Script | cwd |
|---|---|---|
| Per-seed PR curves, seed-sensitivity report | `PIPE/qc/aux_seed_sensitivity_report.py` | root |
| Step-01 PR / AUROC curves | `paper/figures/scripts/replot_01_curves.py` (re-render only) | root |
| Dataset-ablation QC | `PIPE/qc/aux_matched_hyperparam_comparison.py --seed <S> --splits-dir <data-root>/splits_mfix0611_seed<S> --output-dir PIPE/outputs_model_training_0611/seed_<S>/outputs_dataset_ablation_QC` | root |
| 5-seed test-set overlap Venn | `PIPE/inference/05c_venn_testset_overlap.py` | root |
| Untested-design predictions (BC / BoltzGen / RFd3) | `PIPE/inference/05_predict_general_DF_inference_multiseed.py` → `05b_venn_unanimous_per_seed.py` (Venns + unanimous CSVs). **05 requires `--embeddings` and `--output-dir`** — once per arm, over `<data-root>/joint_untested_csvs_BC_BG_RF3/{bindcraft,boltzgen,rfdiffusion3}_joint_embeddings.csv` into `PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}`. Run `bash paper/tools/render_all_figures.sh --run untested_full` rather than assembling it by hand. The target passes **`--nat-threshold 0`**, which makes `double_pass__<seed>` the base-rule group; the panel adds the relaxed group from the stored `bc_nat_prob__<seed>`, so one base-rule run supplies both. Follow it with `paper/tools/export_figure_tables.py --panel untested` to refresh the tracked copies | root |
| `untested_score_dist` — mean BC score dist, all 3 untested sets | `paper/figures/scripts/panel_untested_score_dist.py` | root |
| 5-class NatFilter CM | `paper/figures/scripts/render_confusion_matrices.py` → key `nat5` (re-render only) | root |
| 3-class NatFilter on generated designs | `PIPE/inference/eval_natfilter_3class_on_generated.py` | `PIPE/` |
| SHAP PC↔property analysis | `paper/PropertyAnalysis/09_shap_pc_property_analysis.py` (NatFilter: `--filters NAT --svm-decision-function`); re-render `09c_regenerate_heatmaps.py` | root |
| `shap_BC_beeswarm_top10_PCs` + `shap_NAT_beeswarm_top10_PCs` | `09_shap_pc_property_analysis.py --from-slices`, then again with `--from-slices --filters NAT --svm-decision-function`. Target `shapbees` (always tier). `--from-slices` reads the tracked `_shap_slices/shap_*.npy`, so it needs no GPU and no KernelSHAP — which is why it reproduces the shipped beeswarms and `shap_full` does **not** (KernelSHAP is unseeded) | root |
| `rescue_umap_T01A1011` + `rescue_umap_T01A1470` — per-parent temp-grid UMAPs | `PIPE/bindcraft_rescue_pipeline/07b_plot_temp_panels_umap_grouped.py --palette damped --parent each`. Target `rescueumap_each`. Same cached `umap_cache.npz` and damped palette as 5b, one grid per parent instead of pooled | own |
| `rescue_prob_shift_violin` + `rescue_aa_composition_grouped` | `PIPE/bindcraft_rescue_pipeline/09_plot_rescue_temperature_panels.py --panel violin`, then `--panel aa_grouped`. Target `rescuepanels`. Renders stored counts; no inference | own |
| NatFilter BC-vs-natural ROC | `paper/figures/scripts/replot_natfilter_auroc.py` (re-render only) | root |
| UMAP neighbours sweep | `PIPE/naturalness_analysis/umap_neighbors_sweep.py` | any |
| UMAP lookalikes | `umap_neighbors_sweep.py --report-only` → `summarize_overlap_report.py --report-csv ... --out-suffix _nn15_rs{S}` (per seed) → `analyze_lookalike_toxicity.py` | any |
| ESM-C pLL baseline — `pll_auroc_and_roc` + `pll_auroc_by_generator` | `paper/PropertyAnalysis/esmc_pll_vs_natfilter.ipynb`, run top to bottom — both panels, one run. Scores from `compute_esmc_pll.py`, control from `validate_esmc_pll_shuffle.py`; see "ESM-C pLL run order" below | any |
| UMAP before/after clustering | `PIPE/naturalness_analysis/umap_before_after_clustering.py` | any |
| `fig1a_log2fold-toxic-nontoxic_BC_GSAF` — the copy used in main Fig 1a | kept render, no producer run. `paper/figures/fig1/supp_dist_log2fc.py` draws the same data to Figure 1's panel spec, so it reproduces the plot but not these bytes; the entry is registered EXTERNAL in the collector and `--check` never reports it stale | — |
| log2FC densities (`dist_log2FC_BC` + `dist_log2FC_meta`) | `paper/figures/fig1/supp_dist_log2fc.py` (no arguments — writes **both** panels, 7k and 30k) | root |
| Read-count distributions | `Rscript paper/R_scripts/PlotDistribution.R` | `paper/R_scripts/` |
| Replicate scatter + 3-panel volcano, both libs | `Rscript paper/R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426.R {7k,30k}` | `paper/R_scripts/Deseq2_pipeline/` |
| IVTT toxicity vs NGS log2FC | `paper/validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py` (no model, no prediction) | root |
| Leah PR/ROC, MPNN arm | `PIPE/inference/04_predict_leah.py` (no arguments) | root |
| `ke_toxic_vs_nontoxic` — K+E, predicted toxic vs not | `PIPE/inference/04_predict_leah.py` (same run as the row above) | root |
| `leah_no_mpnn_cm_BC`, `leah_no_mpnn_roc` — CAR-T no-MPNN control arm | `PIPE/inference/04_predict_leah.py --embeddings $TOXFILTER_DATA_ROOT/12k_esmc_embeddings_no_mpnn.csv --output-dir PIPE/outputs_model_training_0611/seed_5132030/outputs_04_LEAH_no_mpnn` — every other flag stays default (Twist filter on, label `leah_12k_detected`, META threshold from the bundle). The output directory **must** contain `no_mpnn` — `04_predict_leah.py` reads the directory name to place the ROC legend. n=2835, ~1 min | root |
| `leah_monoculture` — Leah monoculture, 0–12 h | `MONO/RFD3/plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv --outdir ../LEAH --stem leah_monoculture_to12h_purple --tmax 12 --only single --toxic-color '#650762' --safe-color '#92A3CD' --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'` | `MONO/RFD3/` |
| NatFilter-alone CAR-T enrichment | `paper/figures/scripts/natfilter_alone_enrichment.py` | root |
| RFd3 / BC / BoltzGen / Leah monoculture by replicate | `MONO/RFD3/plot_monoculture_rfd3.py --only bytrial_both` — once with `--outdir .`, then `--tidy ../BC/bc_monoculture_od_tidy.csv --stem bc_monoculture --outdir ../BC`, then the BoltzGen and LEAH equivalents (LEAH keeps `leah_monoculture`'s colour/label flags) | `MONO/RFD3/` |
| Sentinel monoculture, both arms | `MONO/plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --stem sentinel --outdir sentinel_panel --exclude T02A0195 T02A1985 T04A0949 T04A0962 T06A0377 T06A1103 T08A0122` | `MONO/` |
| Rescue monoculture by replicate | `MONO/Rescue/plot_monoculture_rescue.py` — same no-argument run as 5d | own |
| Monoculture induction control, both arms | same `plot_monoculture_combined.py` run as 1c — no extra invocation | own |
| K+E cross-paper comparison | `paper/PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb` — notebook, run top to bottom; writes to a gitignored dir, so `--check` reports MISSING until run | any |

## Monoculture tidy chain — the step no target runs

Every monoculture target consumes a `*_od_tidy.csv` that no target produces. The chain,
all with `cwd = MONO/` (or the plate subdirectory):

1. **Per plate** — `tidy_monoculture_od.py` blank-corrects one plate export and writes
   `monoculture_od<prefix>trial2_tidy.csv`. Three copies exist, one per plate family, and
   they are **not** interchangeable: `MONO/tidy_monoculture_od.py` (metagenomic plate),
   `MONO/RFD3/tidy_monoculture_od.py` (RFd3 / BC / BoltzGen / LEAH plates) and
   `MONO/Rescue/tidy_monoculture_od.py` (rescue plate; this is the only one a target runs,
   as part of `5d`).
2. **Pool the two trials** — `combine_trials.py` reads `monoculture_od_tidy.csv` (trial 1)
   and `monoculture_odtrial2_tidy.csv` (trial 2), drops the known-bad trial-1 samples listed
   in its `EXCLUDE_PER_TRIAL`, adds `well_uid` / `replicate_uid`, and writes
   **`monoculture_od_combined_tidy.csv`**. It applies no trial-offset correction, so form
   ratios within a trial before pooling.
3. `monoculture_od_combined_tidy.csv` is then the `--tidy` input to targets `1c`,
   `sentinel` and the induction control; the per-plate tidy tables feed `4c`, `suppmono`
   and `monobytrial`.

`combine_trials.py` is in no target, so it has to be run by hand. Note the overwrite
hazard: a bare `python tidy_monoculture_od.py` writes `monoculture_odtrial2_tidy.csv` into
its own directory, which is the tracked table step 2 reads.

## ESM-C pLL run order

One notebook run writes both panels: `pll_auroc_and_roc.png` (cell 18) and
`pll_auroc_by_generator.png` (cell 20).

**Steps 1–2 can be skipped.** The scored tables they produce are tracked — `.gitignore`
re-includes them, ~16 MB — so the notebook runs on CPU in a few minutes and reproduces
`pll_auroc_by_generator.png` byte-identically against the copy in `paper/figures/supplemental/`.
Steps 1–2 recompute those tables from scratch and want a GPU: the score is one masked
forward pass per residue, ~6 s per sequence on one CPU core, over 85k sequences.

Keep the eight `pll_uniref_test_sh*.csv` in place. Cell 3 collects them with a glob, so if
they go missing it matches nothing and the natural group falls back to 68,199 rows instead
of 78,183 with no error, dropping the held-out uniref sequences from every pooled number.

**Step 3 alone is still not enough on a fresh clone.** Cell 10 reads
`PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}/predictions_per_seed.csv` for its
`bc_nat_prob__5132030` column; those are step-05 output and gitignored, and the tracked
`figure_tables/` slim copies are **not** a stand-in — no cell reads them. Run step 05 first
(see the input list below) or cell 10 raises, taking both panels with it.

1. `python paper/PropertyAnalysis/build_pll_inputs.py` — writes `_input_bindcraft_labelled.csv`
   (6,751 = Train+Test bindcraft), `_input_natural_gpu{0,1}.csv`,
   `_input_uniref_test_sh{0..7}.csv` and `_natural_manifest.csv` (78,183 = Train_uniref +
   Train+Test metagenomic + 9,984 held-out uniref) from `splits_mfix0611_seed5132030/`.
   There is no `Test_uniref.csv`; those 9,984 rows come out of `Test_combined.csv` where
   `source_class == "uniref"`. The manifest is the only thing that labels a scored row
   uniref or metagenomic, because the pLL score files carry no source class.
2. `compute_esmc_pll.py` once per set, plus `validate_esmc_pll_shuffle.py` for the control.
   Every `--output` goes to `paper/PropertyAnalysis/outputs_esmc_pll/`; copy the resulting
   `pll_*.csv` into `FI/esmc_pll/`, which is where the notebook reads them from:

   | `--input` | `--id-col` / `--seq-col` | `--output` |
   |---|---|---|
   | `paper/PropertyAnalysis/outputs_esmc_pll/_input_natural_gpu{0,1}.csv` | `ID` / `sequence` | `pll_natural_gpu{0,1}.csv` -> `FI/esmc_pll/` |
   | `paper/PropertyAnalysis/outputs_esmc_pll/_input_uniref_test_sh{0..7}.csv` | `ID` / `sequence` | `pll_uniref_test_sh{0..7}.csv` -> `FI/esmc_pll/` |
   | `paper/PropertyAnalysis/outputs_esmc_pll/_input_bindcraft_labelled.csv` | `ID` / `sequence` | `pll_labelled_bindcraft.csv` -> `FI/esmc_pll/` |
   | `PIPE/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}/predictions_per_seed.csv` | `design_id` / `sequence` | `pll_untested_{bindcraft,boltzgen,rfd3}.csv` |

   `validate_esmc_pll_shuffle.py` takes no input path — it reads `Test_combined.csv` for
   seed 5132030 itself, keeps `--n` metagenomic and `--n` uniref rows, and writes
   `pll_shuffle_control.csv`, which cell 3 refuses to run without.
3. Run the notebook top to bottom, then
   `python paper/figures/scripts/collect_figures.py --only supplemental`.

Inputs from outside that directory: `models/mfix0611/seed_5132030/natfilter_pca20.pkl`,
`paper/data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv`, the seed-5132030 splits (external
`TOXFILTER_DATA_ROOT`), and the three `untested_*/predictions_per_seed.csv` tables (cell 10),
which are step-05 output and gitignored — regenerate them with
`05_predict_general_DF_inference_multiseed.py`.

The shard split in step 1 is a convenience for running several scorers at once, not a
parameter: the bulk natural set is dealt round-robin over 2 files and the held-out uniref
rows over 8, matching the two runs that produced the stored scores.
PLL is computed per sequence, so which shard a sequence lands in changes nothing. A CPU
re-score lands ~8e-4 from the stored GPU values, the same device drift documented for the
embeddings; scores do not move, but a sequence already on a vote boundary can still flip.

Four files in `FI/esmc_pll/` are **orphans** — no current cell reads or writes them, and
they are not regenerated by a run: `pll_all_classes.csv`, `pll_separation_auroc.csv`,
`pll_designed_vs_natural.png`, `pll_vs_natfilter_heldout.png`. They predate the notebook's
one commit (`4dad81c`) and are deliberately left ignored rather than tracked.

## Every figure input is tracked under `FI/`

`FI/` holds the publication inputs, so a bare clone renders every panel whose Reads column
above names no external path. Anything under `PIPE/outputs/` or `PIPE/outputs_*/` is
untracked working output: clearing it costs compute, never a figure.

| Dir under `FI/` | Feeds |
|---|---|
| `model_training_0611/seed_<S>/` | Fig 3b, 3c, the OOF curve panels, the seed-sensitivity report |
| `eval_natfilter_3class_on_generated/` | Fig 4b (`render_confusion_matrices.py` key `natgen`) |
| `unanimous_tox_BC_GSAF/` | Fig 5 rescue parents |
| `natfilter_test_cm/` | Fig 3d (key `nattest`) |
| `rescue_funnel/` | Fig 5c survival bars |
| `figure_tables/` | Fig 3e funnel, Fig 4e, supp `untested_score_dist` |
| `5class/` | supp 5-class NatFilter CM (key `nat5`) |
| `neighbors_sweep/` | supp UMAP neighbours sweep + UMAP lookalikes |
| `PCA_UMAP/` | supp UMAP before/after clustering + Fig 4a's coordinate cache |
| `esmc_pll/` | the ESM-C pseudo-likelihood notebook and its two supplementals |
| `shap_pc_property_0611/seed_<S>/` | the SHAP beeswarms and PC-property heatmaps |
| `Fig2_PCA_embeddings/`, `untested/` | Fig 2b; the `vennunan` arms and the pLL notebook |

Three of these cannot be reproduced by re-running, so the stored file *is* the figure:

| File | Why |
|---|---|
| `5class/confusion_matrix.csv` | the trainer calls `mmseqs easy-cluster`, which picks representatives unseeded |
| `neighbors_sweep/umap_sweep_cache/coords_*.npy` | the sweep fits pass no `random_state` |
| `shap_pc_property_0611/**/_shap_slices/*.npy` | KernelSHAP's perturbation sampling takes no seed, so `shap_full` does not reproduce them — `--from-slices` is what redraws the shipped beeswarms |

Two more are reproducible but easy to lose. The UMAP fits behind `PCA_UMAP/` are seeded
(`random_state=1282026`), so a refit over the same rows lands on the same coordinates — but
`umap_coords_cache.csv` is preferred by its loader with no freshness check, so a refit over a
*changed* row set silently moves every published point. And in
`umap_coords_before_after_clustering.csv` only the UMAP is seeded: which representatives the
"after" panel plots comes from unseeded `mmseqs easy-cluster`. The 20
`*_lookalikes_nn15_rs*.csv` are fully reproducible — that report fit is seeded, replicate
seeds 0-9.
