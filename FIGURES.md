# FIGURES.md — which script made which figure

The map from every manuscript panel, supplemental output, trained model and wet-lab
order-list row back to the code that produced it. If you are looking for "what made
this plot", this file is the answer; you should not need to grep.

**For the pipeline *upstream* of the figures, see [`PROVENANCE.md`](PROVENANCE.md)** — the
full input → output record from raw Illumina FASTQ through NGS trimming, DESeq2, the
toxicity labels, embeddings, splits and models. This file answers "what made this plot";
that one answers "what would I have to possess, and run, to rebuild everything".

This file reflects the resolutions of the 2026-09-07 figure-code audit. The audit's own
status tracker and evidence report are local working notes, kept out of the repo like the
earlier audit brief — they are not needed to read or rerun anything below.

**Read the `cwd` column.** Script paths in the table identify files relative to the repo;
when running from a script directory, use its basename. Several inputs/outputs remain
cwd-relative, while marker-anchored scripts are independent of cwd. The explicit recipes
below state their working directory and all required input flags.

## Shared dependencies

Every figure script depends on these; they are not repeated per row:

| Module | Role |
|---|---|
| `colors.py` | palette. `GENERATED` `#9a4cb2` (purple, designed) / `NATURAL` `#547D31` (green, natural) — also the PR/ROC line colors; `TOX_CM_CMAP = 'BuPu'`; `META_CM_CMAP = 'YlGnBu'`; `NATURALNESS_CM_PALETTE` = cubehelix kwargs `dict(start=.5, rot=-.75, hue=.5, gamma=.9, light=.95)` + `naturalness_cm_colors()` hex ramp for plotnine |
| `figures/figure_style.py` | matplotlib path — `apply_style`, `FS`, `save_figure`, width classes (one_col 8.7 cm / intermediate 11.4 cm / two_col 17.8 cm) |
| `figures/plotnine_style.py` | plotnine path — `paper_theme`, `save_plotnine` |
| `figures/cm_plotnine.py` | confusion-matrix styling — `cm_style` |
| `figures/paper.mplstyle` | matplotlib rc |

There is **no automated typography gate**. Rendering with `FIG_AUDIT=1` emits
`*.audit.json` sidecars and warns inline, but nothing reads them — check type and width
by eye against the width classes above.

Models used by the inference/figure scripts: `models/mfix0611/seed_*/` (5 seeds,
5132026–5132030). Representative seed for single-seed panels: **5132030**.

---

## The assembled gallery — `figures/main/`

**Every main panel below is also copied, tracked, into [`figures/main/`](figures/main/)**
under a paper-facing name (`fig3c_toxfilter_cm.png`, …). That directory is the answer to
"show me the paper" without walking the pipeline output tree. Refresh it after
re-rendering anything:

```bash
python figures/scripts/collect_figures.py                    # main/ + supplemental/
python figures/scripts/collect_figures.py --only main        # one section
python figures/scripts/collect_figures.py --check            # staleness only; exits 1 if stale
```

**Supplementals go to [`figures/supplemental/`](figures/supplemental/) and are deliberately
unnumbered** — they move between drafts, so the filename describes the content
(`shap_BC_beeswarm_top10_PCs.png`, `volcano_30k_panel3.png`) and nothing depends on
ordering. Both directories are tracked.

Three source forms are supported, which is what lets one table cover R output, timestamped
run directories and whole directories of panels:

| Form | Meaning | Used for |
|---|---|---|
| `"path"` | one file | most entries |
| `("newest", glob)` | newest mtime wins | the timestamped `deseq2_results_GSAF_*/<stamp>/` dirs |
| `("all", glob)` | every match, source filename appended | `outputs_dataset_ablation_QC/*.png` |

An absolute source is used as-is — that is how the rescue UMAP grids are reached, since
`07c` anchors its output to `RESCUE_UMAP_CACHE` under `TOXFILTER_DATA_ROOT`.

The collector **copies**, so it moves no cwd contract and no consumer path. It is
producer-agnostic by necessity: 1b and 2b are drawn by R, 4b calls plotnine's `.save()`
directly, so `FIG_STD_ROOT` does not capture those panels. Figure 6c uses a local save
helper that calls `std_stem`, so its output **is** redirected by `FIG_STD_ROOT`.
`FIG_STD_ROOT` remains an audit mirror; `figures/standardized/` is **not** tracked,
`figures/main/` is.

The five `*a` schematics are reported as `external`, not missing. 6b is the one panel
whose producer writes under `TOXFILTER_DATA_ROOT`, so the collector reaches outside for it.

## Main figures

Figures 1, 3, 4, 5 and 6 open with a schematic. Those five `*a` rows are **drawn outside
this repo** and have no producing script — do not go looking for one.

| Panel | What it shows | Script | cwd | Upstream | Cost |
|---|---|---|---|---|---|
| **1a** | Schematic — assay / study design | **none — drawn outside the repo** | — | — | — |
| **1b** | Volcano, T2 M1 vs M2 (7k), gold tested-in-monoculture points | `Rscript R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426_7k.R` → `deseq2_results_GSAF_7k/<stamp>/T2_M1_vs_M2_volcano.png` | `R_scripts/Deseq2_pipeline/` | `GSAF_data_7k/` (15 count CSVs) | ~1 min |
| **1c** | Monoculture growth, NGS read-change call | `validation/monoculture/Plotting_monoculture/plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --trials 2 --stem trial2 --outdir results_trial2` → `results_trial2/trial2_toxicity3_errorbar.png` — **induced arm only, single panel; this is 1c as of 2026-09-08**. The same run also writes `trial2_toxicity3_both_errorbar.png` (uninduced ǀ induced), which was 1c from 2026-09-03 and is now shipped as the supplemental `monoculture_induction_both_arms` | its own dir | `tidy_monoculture_od.R` for each original plate → `combine_trials.py` (recipe below) | cheap |
| **2a** | Toxicity by library origin (pies) | `ToxNatFilterPipeline/naturalness_analysis/makePieChart.py` | any (repo-anchored) | `splits_mfix0611_seed5132026` | cheap |
| **2b** | PCA, toxicity + library origin | **two steps**: `ToxNatFilterPipeline/naturalness_analysis/aux_compute_PCA_embeddings.py` → `Rscript R_scripts/plot_Fig2_PCA.R` | any (both repo-anchored) | `splits_mfix0611_seed5132026` | cheap |
| **3a** | Schematic — ToxFilter / NatFilter design | **none — drawn outside the repo** | — | — | — |
| **3b** | PR overlay, matched tests | `ToxNatFilterPipeline/train/01b_crosscheck_toxfilter.py` (`plot_matched_model_overlay`); the optional `aux_replot_pr_overlay_matched.py` uses a different palette | repo root | `orchestrate_seed_sensitivity.py` | cheap (replot) |
| **3c** | ToxFilter CM, BC head / BindCraft split (BuPu) | `figures/scripts/render_confusion_matrices.py` → key `tox` | repo root | `01b_crosscheck_toxfilter.py` | cheap |
| **3d** | NatFilter CM, held-out test set | `figures/scripts/render_confusion_matrices.py` → key `nattest` — **counts are hardcoded at `:275`** | repo root | `03_combined_inference.py` → `seed_5132030/outputs_03_thresh_p75/confusion_matrix_natfilter` (ratio-0.2) — **not** `02_train_natfilter.py` | cheap |
| **3e** | % toxic funnel, 5 seeds, grey bars | `figures/scripts/panel_toxicity_funnel_5seed.py` | repo root | `seed_*/outputs_03_thresh_p75/test_combined_all_predictions.csv` (ratio-0.2, hardcoded at `:90`) | cheap |
| **4a** | Schematic — generated-design evaluation | **none — drawn outside the repo** | — | — | — |
| **4b** | UMAP, all 5 datasets | `ToxNatFilterPipeline/naturalness_analysis/PlotEmbeddingsPCA_UMAP.py` | any (repo-anchored) | `embeddings_PCA_UMAP*`; caches coords | heavy first run |
| **4c** | NatFilter CM on generated designs | `figures/scripts/render_confusion_matrices.py` → key `natgen` | repo root | `eval_natfilter_3class_on_generated.py` | cheap |
| **4d** | Mean BC score distribution (BoltzGen) | `ToxNatFilterPipeline/inference/05b_venn_unanimous_per_seed.py --input-csv ToxNatFilterPipeline/outputs/untested_BoltzGen/predictions_per_seed.csv --out-dir ToxNatFilterPipeline/outputs/untested_BoltzGen` | repo root | `05_predict_general_DF_inference_multiseed.py` | cheap |
| **4e** | Growth across BindCraft, RFdiffusion3 and BoltzGen; trial 1 | `validation/monoculture/Plotting_monoculture/plot_monoculture_three_datasets.py --only growth` → `combined/three_datasets_growth_trial1.png` | its own dir | `BC/`, `RFD3/`, `BoltzGen/` tidy tables | cheap; SD over wells within trial 1 |
| **5a** | Schematic — CAR-T / cross-kingdom transfer | **none — drawn outside the repo** | — | — | — |
| **5b** | ToxFilter CM on Leah CAR-T set | `figures/scripts/render_confusion_matrices.py` → key `leah` | repo root | `04_predict_leah.py` | cheap |
| **5c** | K+E, predicted toxic vs non-toxic | `ToxNatFilterPipeline/inference/04_predict_leah.py` | repo root | `prepare_leah_embeddings.py` | cheap |
| **5d** | Leah monoculture, 0–12 h | `RFD3/plot_monoculture_rfd3.py` with Leah flags below | `validation/monoculture/Plotting_monoculture/RFD3/` | `LEAH/leah_monoculture_od_tidy.csv` | cheap; SD over four pooled wells |
| **5e** | Double-filter recovery, CAR-T | `figures/scripts/cart_doublefilter_recovery.py` | repo root | `04b_predict_leah_double_filter.py` | cheap |
| **6a** | Schematic — rescue workflow | **none — drawn outside the repo** | — | — | — |
| **6b** | Rescue temp-panel UMAP (grouped) | `bindcraft_rescue_pipeline/07d_plot_temp_panels_viridis_variants.py --variants damped` (drives 07c; plasma until 2026-09-03) | its own dir | combined `umap_cache.npz` under `RESCUE_UMAP_CACHE`; assembled by the external `combine_final_umap.sh` route | cheap |
| **6c** | Rescue survival bars, unanimous 5/5 | `bindcraft_rescue_pipeline/09_plot_rescue_temperature_panels.py --panel bars` | its own dir | `06_summarize_rescue_funnel.py` → three `summary_unan5/funnel_per_temperature.csv` files | cheap; renders stored counts, no inference or AF2 rerun |
| **6d** | Rescue monoculture, MPNN-temperature palette | `validation/monoculture/Plotting_monoculture/Rescue/tidy_monoculture_od.py` then `plot_monoculture_rescue.py` in the same directory — **both take no arguments** | either (`__file__`-anchored) | `rescue_trial_1.csv` + `rescue_trial_3/Rescue trial 3.csv` (plate-reader exports) | cheap |

**Growth-panel legend order (top to bottom).** Figure **1c**: Enriched → Not
significant → Depleted; **4e**: Nontoxic and natural → Toxic; **5d**: TN: Nontoxic →
TP: Toxic. The **6d** and rescue replicate supplement legends are titled **MPNN
Temperature** and read **1.0 → 0.7 → 0.5 → 0.3 → 0.1 (Parent)**, omitting temperatures
absent from a panel. The other monoculture supplements use the same enriched-first or
safe-first order as their main-panel counterparts.
These are display labels and orders; category order, curve colours and control keys
stay independent of them. Figure **6d** uses x-axis ticks at **0, 4, 8 and 12 h** and
50% thicker parent and rescued-variant curves (`data_line_size=1.5`); controls retain
`line_size=1.0` and error-bar widths retain the shared 0.45 fraction of that base width.

**Figure 1c raw-data recipe.** From `validation/monoculture/Plotting_monoculture/`:

```bash
Rscript tidy_monoculture_od.R --outdir .
Rscript tidy_monoculture_od.R --od entire_monoculture_dataset_trial2.csv --prefix monoculture_odtrial2 --outdir .
python combine_trials.py
python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --trials 2 --stem trial2 --outdir results_trial2
```

The audit ran this R→combine→plot route and reproduced Figure 1c. The similarly named
Python tidy script now maps a different plate (8 metagenomic and 2 BindCraft constructs),
while retaining a legacy `trial2_tidy.csv` suffix; it is not the Figure 1c input producer.

**Figure 5d replot recipe.** From `validation/monoculture/Plotting_monoculture/RFD3/`:

```bash
python plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv \
  --outdir ../LEAH --stem leah_monoculture_to12h_purple --tmax 12 --only single \
  --toxic-color '#650762' --safe-color '#92A3CD' \
  --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'
```

This reproduces the shipped panel from its stored tidy table. Its growth control is the
shared plotting code's GFP row, excluded from TP/TN group means and drawn as a separate
control layer; display labels do not redefine the underlying construct classes.

**1c comes in a 1-panel and a 2-panel layout; pick one.** Both are written by the same
command, from the same data, on the same 3-class colouring, and differ only in whether the
uninduced arm is shown alongside:

| Stem | Layout | Width | Classes (trial 2) |
|---|---|---|---|
| `trial2_toxicity3_errorbar` | induced arm only, no facet strip | `intermediate`, 4.488 × 3.142 in | 6 Depleted / 4 Not significant / 3 Enriched |
| `trial2_toxicity3_both_errorbar` | uninduced ǀ induced, faceted | `two_col`, 7.008 × 3.154 in | same 13 constructs, both arms |

The 2-panel layout carries its own control: a construct that already separates from GFP
*without* induction is not showing an induction-dependent burden. The induced panel is
identical in the two files (shared y limits, same code path), so they can be swapped
without re-checking anything else.

Colouring is the 3-class DESeq2 call: `Depleted` = `padj<0.05 & log2FC < -1`, `Enriched`
= the mirror rule `padj<0.05 & log2FC > +1`, `Not significant` = everything else. Splitting
the grey matters here — 3 of the 13 constructs are *significantly enriched* after induction
and a 2-class Toxic/Nontoxic panel hid them inside the middle class. Enriched is drawn in
`colors.ENRICHED` `#349470`, the same green the DESeq2 volcanoes use, so the class reads
identically in **1b** and **1c**. Note `ENRICHED` is deliberately not `NATURAL` (`#547D31`)
— the palette carries both, for different meanings.

The 3-class error-bar pair above is the default output of `plot_monoculture_growth.py`
and `plot_monoculture_combined.py`. The combined script also emits two replicate layouts
with `--by-trial`; earlier color/layout variants are recoverable from git. `plot_monoculture_subset.py` (sibling-family panel, not a manuscript
figure) still colours by the binary call.

**Class names describe the observation, not the inference.** The 3-class panel and every
volcano now say *Depleted / Enriched* — what the read counts did after induction — rather
than *Toxic / Nontoxic*, which is the interpretation drawn from it. This matters because
the assay is asymmetric: depletion is strong evidence of host-fitness burden, but the
middle class is an *absence* of detected change, not evidence of good behaviour (see the
assay note in `CLAUDE.md`). Internally the volcano factor levels are still `Down/NS/Up`
and the monoculture panel still reads `NGS_toxic_label`; only the display labels changed,
so no downstream filter, count or label file is affected.

**1c uses the shared width class**, like every other single-panel output here:
`intermediate`, 4.488 × 3.142 in, type from `paper_theme` (FS 8/9 pt).

**Do not resize 1c to match the volcano** — that pushes it outside the repo's type and
width contracts. Dial the R side instead: `VOLCANO_AXIS_TITLE_SIZE = 13` sets the volcano's
axis titles while `VOLCANO_BASE_SIZE = 18` drives its ticks, legend and annotations.

**No facet strip on the single-arm panel** — `facet_wrap("~condition")` is applied only for
the two-arm `toxicity3_both_errorbar` layout.

Both legends say **"Not significant"** — the volcano legend is titled `Status`, the
monoculture one `NGS read change`. The monoculture control key reads **"Positive control"**
rather than "GFP"; that is a display label only, set from `CTRL["GFP"]["label"]`. The dict
key and the `sample_type == "GFP"` matching are untouched, because that string is a data
key in eight places across `plot_monoculture_growth.py`, `plot_monoculture_combined.py`
and `tidy_monoculture_od.py`.

**1b is a by-product of the label run.** `T2_M1_vs_M2_volcano.png` comes out of the same
DESeq2 script that writes `T2_M1_vs_M2_DESeq2_shrunken.csv` — the toxicity labels — into a
**timestamped** directory. Use the same run for the panel and promoted labels; the collector
chooses the newest matching PNG by mtime and does not validate that correspondence.
`promote_deseq2_labels.py` records a run only when it actually copies changed labels;
a same-label return does not create a missing `LABELS_PROVENANCE.json`. This is the **capped, highlighted** volcano: `y_cap = 70`, off-scale points as
triangles, gold points for the sequences tested in monoculture. Do not confuse it with
`volcano_panel_3.png` from the same run, which is the uncapped, unhighlighted 1×3 overview.

**Both Figure 2 panels read the M-fixed splits** (`splits_mfix0611_seed5132026`). Published
numbers: BindCraft **30.1%** toxic (n=2030 of 6751), metagenomic **7.7%**.

**Fig 2b is a two-step Python→R figure.** Do not route it back through plotly's static
export — that runs on kaleido, which drives a headless Chrome and hung at 0% CPU on this
host. Nothing in the repo calls `write_image`; plotly remains only for interactive HTML.

PCA stays in Python (`aux_compute_PCA_embeddings.py` → `pca_coords.csv` + `pca_meta.csv`) so
the published coordinates cannot move — re-running `prcomp` in R risks component sign flips and
LAPACK differences. R reads the ~2 MB coordinate table rather than 380 MB of 960-column
embeddings. **Both steps anchor their paths to the repo root**, so unlike every other row here
neither depends on the working directory.

### Figures 3d and 3e are on the ratio-threshold NatFilter, by design

`03_combined_inference.py` writes two naturalness trees per seed and **the plain-argmax one
feeds no figure at all** — its only consumer is the orchestrator's resume sentinels. Every
figure or table that reads a stored 03 tree reads `outputs_03_thresh_p75/`, the Option-B ratio
override at threshold **0.2**:

| Consumer | Panel / number |
|---|---|
| `panel_toxicity_funnel_5seed.py:90` | **Fig 3e** |
| `render_confusion_matrices.py:275` (hardcoded, but the values *are* the ratio-0.2 matrix) | **Fig 3d** |
| `collate_seed_predictions.py:42` | wet-lab `model_TP` / `model_TN` rows |
| `aux_seed_sensitivity_report.py:87` | seed-sensitivity table |

This is the earlier stage of the analysis — the "does it look natural?" question — and it is
what established the move to the stricter plain-argmax rule used everywhere downstream
(Fig 4c, Fig 5e, Fig 6, `05`, `06`, the rescue pipeline, all of which re-run the models rather
than reading either tree). See "## The Two NatFilter Decision Rules" in `CLAUDE.md`.

It matters because the rule moves the result: **Fig 3e's double-pass bar is 23.97 %
(p = 0.031, `*`) on ratio-0.2 and 29.66 % (p = 0.50, ns) on argmax**, against a 29.74 % base
rate. No output column, filename or downstream table records which rule was applied, so the
directory a script reads is the only evidence.

**Fig 3d is hardcoded.** `render_confusion_matrices.py:275` carries the literal array
`[[1322,22,0],[27,4678,905],[10,2360,7614]]`, so re-running 03 does not update the panel. The
values were confirmed three ways — a crosstab of the thresh tree's
`test_combined_all_predictions.csv`, the run's own `confusion_matrix_natfilter.audit.json`, and
a from-scratch model re-derivation (any threshold in 0.1990–0.2033 reproduces it) — and the
shipped `figures/main/fig3d_natfilter_cm.png` is byte-identical to that directory's PNG
(md5 `79995007…`). The source comment now names the surviving
`seed_5132030/outputs_03_thresh_p75/` input and its ratio-0.2 decision rule. The literal
matrix still needs an explicit update if those upstream counts change.

Do not compare Fig 3d against `02_train_natfilter.py`'s matrices: 02's argmax CM is
`[[1331,13,0],…]` and its `outputs_02_natfilter_thresh_unused/` is a **0.15** run giving
`[[1318,26,0],…]`. Neither is the panel.

`render_confusion_matrices.py` renders all five CM panels from already-saved numbers —
no model inference. Its palettes are locked in the CONFIG block at the top of the file
(`TOX_PALETTE = "BuPu"`, shared by `tox` and `leah`; a cubehelix dict for `natgen`/
`nattest`/`nat5`). Edit that block to re-tune, then re-run. It writes into `figures/`.

### Figure 4b UMAP cache membership

The stored `outputs/PCA_UMAP/umap_coords_cache.csv` has **6,759 BindCraft IDs**;
current `embeddings_PCA_UMAP_mfix/GSAF_bindcraft.csv` has **6,751**. The eight cache-only
IDs are the four designated sentinels and their four cluster mates:

| Designated sentinel | Held-out cluster mate |
|---|---|
| T03A0593 | T03A0594 |
| T08A0152 | T08A0153 |
| T08A0263 | T08A0264 |
| T08A0445 | T08A0444 |

Verified against `sentinel_ids.csv` and all five `splits_mfix0611_seed<S>/cluster_assignments.csv`
files on 2026-09-07: these eight exactly equal each split's sentinel set, with no current-input-only
IDs. `data_prep/00_cluster_and_split.py` holds out entire sentinel clusters before train/test
assignment. The cache retains the earlier full labeled pool; current embedding inputs exclude
those held-out clusters. The cache coordinates have not been refit to change membership.

### Figure 6 provenance — the rescue parents

The automatic selector and the published experiment use different first parents:

```
06_filter_unanimous_toxic_bindcraft.py -> 02_select_parent_designs.py
  -> automatic selected_parent_designs.csv: T01A1279, T01A1470

Figure 6 experiment: T01A1011, T01A1470 (separate T01A1011 rescue run)
  -> 03_generate_mpnn_variants.py -> 04_predict_doublefilter_from_fasta.py
  -> 05_run_bindcraft_af2_validation.py -> 06_summarize_rescue_funnel.py
  -> summary_unan5 tables -> 09_plot_rescue_temperature_panels.py (Fig 6c)
  -> combined UMAP cache -> 07d_plot_temp_panels_viridis_variants.py -> 07c (Fig 6b)
```

T01A1011 is measured depleted and predicted toxic by **4/5** models. It does not pass the
unanimous-toxic selector, so the published pair cannot be described as its automatic output.
The stored experiment establishes the substitution; its rationale is not recorded in the
available selection artifacts.

**Figure 6c uses unanimous votes**, with parents `T01A1011` and `T01A1470` selected by
the plotting script. Its defaults read `summary_unan5/funnel_per_temperature.csv` from
`bindcraft_rescue_mfix_T01A1011/`, `bindcraft_rescue_mfix/`, and `bindcraft_rescue_mfix_T10/`
under `ToxFilter_data`. ToxFilter requires 5/5 nontoxic votes; double-filter survival requires
5/5 same-seed ToxFilter-and-NatFilter passes. `Tox+Nat+AF2` adds the Tier-1 confidence gate.
The bars use generated variants as the denominator, with mean ± SD over the two parents.
Run `09_plot_rescue_temperature_panels.py --panel bars` to reproduce the panel from these
three stored tables. The ordinary `summary/` tables retain historical vote settings and are
not the Figure 6c inputs.

`bindcraft_rescue_pipeline/configs/rescue_default.yaml` documents the canonical run but is
**not read by any script** — they take CLI args. Its `out_dir` and `toxic_csv` mirror
`02_select_parent_designs.py` (`DEFAULT_TOXIC`); keep these examples in sync by hand.

---

## Supplemental

| Output | Script | cwd |
|---|---|---|
| Per-seed PR curves, seed-sensitivity report | `ToxNatFilterPipeline/qc/aux_seed_sensitivity_report.py` | repo root |
| Step-01 PR / AUROC curves (per head, per seed) | `figures/scripts/replot_01_curves.py` — **re-render only, no retraining**; reads `OOF_CV/{pr_curves,auroc_curves,auroc_summary,thresholds_summary}_<head>.csv`; META deployed markers additionally use `mcc_summary_meta.json` and cached `outputs_01b_crosscheck_toxfilters/crosscheck_predictions.csv` | repo root |
| Dataset-ablation QC (all seeds) | `ToxNatFilterPipeline/qc/aux_matched_hyperparam_comparison.py --seed <S> --splits-dir <data-root>/splits_mfix0611_seed<S> --output-dir ToxNatFilterPipeline/outputs_model_training_0611/seed_<S>/outputs_dataset_ablation_QC` | repo root |
| 5-seed test-set overlap Venn | `ToxNatFilterPipeline/inference/05c_venn_testset_overlap.py` | repo root |
| Untested-design panels (BindCraft / BoltzGen / RFdiffusion3) | `05_predict_general_DF_inference_multiseed.py` → `05b_venn_unanimous_per_seed.py` | repo root |
| 5-class NatFilter CM | `figures/scripts/render_confusion_matrices.py` → key `nat5` (re-render only; the counts come from `02_train_natfilter_5class.py`) | repo root |
| 3-class NatFilter on generated designs | `ToxNatFilterPipeline/inference/eval_natfilter_3class_on_generated.py` | **`ToxNatFilterPipeline/`** — its `OUTPUT_DIR` is cwd-relative, but `render_confusion_matrices.py` (`NATGEN_CSV`) reads a `__file__`-anchored path. Run from the repo root it writes where nothing reads. |
| SHAP PC↔property analysis | `PropertyAnalysis/09_shap_pc_property_analysis.py` (NatFilter needs `--filters NAT --svm-decision-function`, which writes `NAT_dscore/` — a `_dscore` suffix is added whenever `decision_function` actually ran, so it cannot overwrite the `predict_proba` panels); heatmap re-render `09c_regenerate_heatmaps.py` | repo root |
| NatFilter BC-vs-meta ROC | `figures/scripts/replot_natfilter_auroc.py` — **re-render only, no retraining**; reads `outputs_02_natfilter_OOF/natfilter_bc_vs_meta_auroc.csv` written by `02_train_natfilter.py` | repo root |
| UMAP neighbours sweep (`min_dist = 0.1`) | `ToxNatFilterPipeline/naturalness_analysis/umap_neighbors_sweep.py` | any (repo-anchored) |
| UMAP lookalikes (`lookalike_toxicity_panels`) | `umap_neighbors_sweep.py --report-only` → `summarize_overlap_report.py --report-csv ... --out-suffix _nn15_rs{S}` (once per seed) → `analyze_lookalike_toxicity.py`. Also writes `lookalike_toxicity_stats.csv` | any (repo-anchored) |
| UMAP before/after clustering | `ToxNatFilterPipeline/naturalness_analysis/umap_before_after_clustering.py` | any (repo-anchored) |
| log2FC densities, read-count distributions | `R_scripts/log2fold-toxic-nontoxic.R`, `PlotDistribution.R` | `R_scripts/` |
| log2FC densities for UMAP lookalikes | `R_scripts/supplemental/log2fold-toxic-nontoxic-lookalikes.R` | `R_scripts/supplemental/` |
| Replicate-correlation QC + 3-panel volcano overview, both libraries (`replicate_scatter_{7k,30k}`, `volcano_{7k,30k}_panel3`) | `Rscript R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426_{7k,30k}.R` → `deseq2_results_GSAF_{7k,30k}/<stamp>/{replicate_scatter_T2,volcano_panel_3}.png`; the collector takes the newest run dir | `R_scripts/Deseq2_pipeline/` |
| IVTT toxicity vs NGS log2FC (`log2FC_by_ivtt`) | `validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py` — reads only `Kaci_ivtt_tox.csv` + the two DESeq2 CSVs + the reference FASTAs; **no model, no ToxFilter prediction**; writes `ToxNatFilterPipeline/outputs/KACI_IVTT_vs_NGS/` | repo root |
| Leah PR/ROC and no-MPNN controls | `ToxNatFilterPipeline/inference/04_predict_leah.py` → `seed_5132030/outputs_04_LEAH_{mpnn,no_mpnn}/`; collector takes MPNN PR/ROC and no-MPNN BC CM/ROC | repo root |
| NatFilter-alone CAR-T enrichment | `figures/scripts/natfilter_alone_enrichment.py` | repo root |
| RFdiffusion3, BindCraft, BoltzGen and Leah monoculture by replicate | `RFD3/plot_monoculture_rfd3.py --only bytrial_both` with the per-plate flags below | `validation/monoculture/Plotting_monoculture/RFD3/` |
| Sentinel monoculture, both induction arms | `plot_monoculture_combined.py` with the six-construct subset below | `validation/monoculture/Plotting_monoculture/` |
| Rescue monoculture by replicate (`..._bytrial_T01A1011_`, `..._bytrial_T01A1470_`) | `Rescue/plot_monoculture_rescue.py` — the same no-argument run that writes 6d; these two and 6d are all it emits | either (`__file__`-anchored) |
| Monoculture induction control (`monoculture_induction_both_arms`) | same `plot_monoculture_combined.py` run as Fig 1c — no extra invocation; it writes both the single-panel and the two-panel PNG | its own dir |
| K+E cross-paper comparison (`ke_aa_per_kb_cart_vs_bindcraft`, `ke_per_residue_depletion`) | `PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb` — a **notebook**, not a script: run it top to bottom, no arguments. It writes into its own gitignored `outputs_paper_comparison/`, so `collect_figures.py --check` reports these MISSING until someone has run it | either (repo root found by marker search) |

**Canonical monoculture supplements (seven panels).** These recipes read the existing
tidy tables. The four design-plate supplements show both induction arms and both
replicates over the full recorded time range. From
`validation/monoculture/Plotting_monoculture/RFD3/`:

```bash
python plot_monoculture_rfd3.py --only bytrial_both --outdir .
python plot_monoculture_rfd3.py --tidy ../BC/bc_monoculture_od_tidy.csv \
  --stem bc_monoculture --outdir ../BC --only bytrial_both
python plot_monoculture_rfd3.py --tidy ../BoltzGen/boltzgen_monoculture_od_tidy.csv \
  --stem boltzgen_monoculture --outdir ../BoltzGen --only bytrial_both
python plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv \
  --stem leah_monoculture_purple_colony --outdir ../LEAH --only bytrial_both \
  --toxic-color '#650762' --safe-color '#92A3CD' \
  --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'
```

For the sentinel supplement, from `validation/monoculture/Plotting_monoculture/`:

```bash
python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv \
  --stem sentinel --outdir sentinel_panel \
  --exclude T02A0195 T02A1985 T04A0949 T04A0962 T06A0377 T06A1103 T08A0122
```

The collected sentinel output is `sentinel_toxicity3_both_errorbar.png`; the same run
also writes its induced-only companion. For both rescue family supplements, run
`python Rescue/plot_monoculture_rescue.py` from that same directory. It also renders
main Figure 6d. Rescue supplements keep their existing three-hour tick spacing and
base curve width; Figure 6d retains its four-hour ticks and thicker data curves.
`figures/scripts/collect_figures.py` maps these seven source PNGs to the
`figures/supplemental/monoculture_*.png` gallery names.

`R_scripts/plot_tox_score_dist.R` is an uncollected legacy output, not a manuscript
supplement. The collected metagenomic log2FC-density PNG has no identified current producer;
the artifact is kept, and this provenance gap is unresolved.

The five-class CM restyler writes `figures/_renders/cm_playground_nat5.png`, while the
collector reads the trainer-side `outputs/5class/outputs_natfilter_5class_mfix/confusion_matrix.png`.
A restyle is therefore not automatically collected; these are distinct output paths.

The default PR operating points follow deployment: **BC uses the 75% precision target;
META uses its OOF-selected MCC threshold**, not the 20% precision sweep row. META's OOF
point comes from the exact saved ROC threshold and class counts; its test point is recomputed
from the saved 01b probabilities at that same threshold. For seed 5132030, the threshold is
0.11635930179258544 and held-out precision/recall are 19.53%/49.88%. The markers are labeled
`Deployed (MCC)` to identify the selection rule.

**Do not move scripts out of `R_scripts/supplemental/`** — they resolve the repo root as
`file.path(.here, "..", "..")`, so a change in depth breaks them.

The before/after-clustering supplemental fits PCA and UMAP separately for each panel;
its coordinates do not support cross-panel movement or distance comparisons. Existing
coordinates are reused even if `--input` or `--uniref` changes; use `--recompute` when
intentionally rebuilding from different inputs.

### The three UMAPs share one palette

Fig 4b, the n_neighbors sweep and the before/after-clustering panel all colour by source
library from **`colors.UMAP_DATASET_COLORS`**, and all three use those dict keys as their
legend text. The three synthetic sets are a purple ramp, the two natural sets green and tan:

| Dataset | Hex |
|---|---|
| BindCraft | `#8b5a9d` (dark purple) |
| Boltzgen | `#bb76d2` (mid purple) |
| RFDiffusion3 | `#db8df6` (light purple) |
| Metagenomically mined | `#a0d6ad` (green) |
| Uniref50 (control) | `#dfc69d` (tan) |

**`colors.py` is the only place to edit these.** The hexes above were recovered by sampling
the legend swatches of the shipped `figures/main/fig4b_umap_all5.png`, not copied from
source, so the palettes match Fig 4b. This does not establish pixel reproduction: the shipped
Figure 4b uses point size 0.1 and draw order UniRef→metagenomic→BoltzGen→BindCraft→RFD3,
while current code uses size 0.2 and places RFD3 below BoltzGen/BindCraft. A stale colour here
re-renders a published main figure with no error and no diff to notice — **if you re-render
4b, diff the legend colours against this table before trusting the result.**

**`umap_neighbors_sweep.py` caches its coordinates.** Every `(min_dist, n_neighbors)` UMAP
is stored as an `.npy` under `outputs/neighbors_sweep/umap_sweep_cache/`, next to one
`meta.csv` of sequence IDs and labels, so `--replot` redraws in seconds without touching
the ~1 GB of embedding CSVs. UMAP runs **unseeded** here (it always has), so the cache — not
a random_state — is what makes the published panel reproducible: keep it.

All three `min_dist` conditions (0.01 / 0.1 / 0.5) are computed and kept in
`outputs/neighbors_sweep/`, but **only `min_dist = 0.1` is collected into
`figures/supplemental/`**; the other two are the sensitivity context it is read against.

**The overlap report is an INPUT, not an output of that run.** The sweep script skips a
report CSV when it already exists, because `summarize_overlap_report.py` →
`analyze_lookalike_toxicity.py` and the `dist_log2FC_BC_lookalikes` supplemental are built
on it — regenerating it silently redefines the lookalike sets under figures that are
already collected. `--force-report` overwrites deliberately.

**The report UMAP uses `n_neighbors=15`**, matching every other UMAP that feeds a
manuscript figure (Fig 4b, the rescue panels, `umap_before_after_clustering.py`). Published
numbers: natural-like BindCraft **20.2% toxic** (n=114, Fisher p=0.023); the metagenomic
side is null. The legacy nn=10 files use unsuffixed names. Preserve them by passing both
`--report-csv` and `--out-suffix _nn15_rs<S>` to the summarizer; its bare defaults still
target the legacy files and can overwrite those subsets.

**Author-approved lookalike presentation (2026-09-07):** retain the original shared
**Natural-like / Synthetic-like** labels, green/purple colors and panel layout. The author
reports that the manuscript caption explains the labels. Their exact meanings are:

| Library panel | Natural-like bar | Synthetic-like bar |
|---|---|---|
| BindCraft | Selected natural-neighbor lookalikes (n=114) | Remaining labeled BindCraft (n=6,645) |
| Metagenomic | Remaining labeled metagenomic (n=28,091) | Selected synthetic-neighbor lookalikes (n=92) |

The two remainder groups are complements, not independently classified opposite-neighbor
sets. The BindCraft remainder includes the eight sentinel-cluster records absent from the
lookalike UMAP. Retain that clarification when reusing the panel or caption. The producer
now reproduces the author's restored gallery PNG byte-for-byte.

The lookalike chain runs on **ten seeded draws**, `umap_overlap_report_nn15_rs{0..9}.csv`
(`umap_neighbors_sweep.py --report-only`), with `rs0` canonical and 1–9 quantifying how much
the UMAP draw moves the sets.

**`lookalike_toxicity_stats.csv` reports one p-value**, `fisher_exact`, on the canonical
draw's disjoint 2×2. Across-draw robustness is `fisher_seeds_significant` (BindCraft 9/10
draws clear p<0.05, metagenomic 0/10) plus Jaccard membership stability. **Do not add a
one-sample t over the ten replicate rates** — it returns p ~ 1e-9, but the draws re-analyse
one dataset, so it measures UMAP instability, not effect size. This CSV is cited as figure
source data.

---

## Models

`models/mfix0611/seed_<S>/` for 5 seeds (5132026–5132030), each holding
`natfilter_pca20.pkl`, `AP-based_BC/toxfilter_bc_pca<N>_oof.pkl`,
`AP-based_META/toxfilter_meta_pca300_oof.pkl`.

Driver: **`ToxNatFilterPipeline/orchestrate_seed_sensitivity.py`** (runs everything below per seed)

```
data/*DESeq2*.csv + reference{7k,30k}Lib.f{a,na}
  -> 00_consolidate_data.py  --(subprocess)-->  embed_sequences.py   (ESMC, GPU)
  -> df_original_mfix0603.csv                                        (external, ~437 MB)
  -> 00_cluster_and_split.py (needs the `mmseqs` binary)
  -> splits_mfix0611_seed<S>/
  -> 01_train_toxfilter.py  (writes the toxfilter .pkl, both heads)
     02_train_natfilter.py  (writes natfilter_pca20.pkl)
```

The orchestrator also runs, per seed, `aux_matched_hyperparam_comparison.py`,
`01b_crosscheck_toxfilter.py`, `03_combined_inference.py`, `04_predict_leah.py` and
`04b_predict_leah_double_filter.py`. Leah embeddings come from
`prepare_leah_embeddings.py` (+ `ToxNatFilterPipeline/data_refs/12k_mpnn_used_map.csv`).

Splits and embeddings live **outside** the repo, under `/stor/home/dhc837/ToxFilter_data/`.
`00_cluster_and_split.py` re-runs MMseqs2 without a fixed seed, so splits are not
bit-reproducible across runs.

---

## Order list / wet-lab panel

`validation/order_list/collated_order_list_draft_0710_26_NT_v3.xlsx` — 72 rows
(46 designs + 26 GSAF). **The consumer here is a hand-assembled spreadsheet, not a
script**, so no code trace can recover this mapping. That is why it is written down.

| Sheet rows | Selected by |
|---|---|
| 30 untested designs (5 toxic + 5 non-toxic × BindCraft / BoltzGen / RFdiffusion3) | re-derived from `outputs_untested_*/unanimous_{pass,toxic}.csv` ← `05_predict_general_DF_inference_multiseed.py` + `05b_venn_unanimous_per_seed.py`. Method ancestor: `aux_select_for_testing.py` — see caveat below |
| 10 Leah rows (`leah_dropout_TP`, `leah_recovered_TN`) | 5-seed BC consensus over per-seed `04_predict_leah.py` outputs |
| 16 `reference7k` rows (sentinels, toxic siblings, rescue parents, model TP/TN, depleter/enricher ladder) | monoculture panel design + `ToxNatFilterPipeline/sentinel_ids.csv`; rescue parents ← `06_filter_unanimous_toxic_bindcraft.py` |
| 10 `reference30k` rows | metagenomic arm, META-head bundles |
| 10 `rescue_variant_T*` + 2 `rescue_parent` | `bindcraft_rescue_pipeline/08_export_rescue_candidates.py` |
| nt for the 46 design rows | `tools/codon_optimization/run_dnachisel_optimize_designs.py` → `CodonOptimize.py` (DNAChisel; e_coli, avoid AarI `CACCTGC`, GC 0.3–0.7, rare < 0.2, `numpy.random.seed(123)`) |
| nt for the 26 GSAF rows | exact assayed library nt from `reference7kLib.fa` / `reference30kLib.fna` — deliberately *not* re-optimized |

**Three traps, all verified:**

1. **`aux_select_for_testing.py` is the ancestor, not the generator.** Its pre-mfix outputs
   live at `ToxicityFilter_archive/outputs_retired_20260804/old_repo_rescue/outputs_select_for_testing/`.
   The ordered rows were re-derived after the Met fix: 22/30 overlap by ID but **0/22 scores
   match**, and 13 of the 22 older sequences are the ordered sequence *minus the leading M*.
   Treat it as documentation of the method (mmseqs cluster at 30 % identity, most extreme
   `mean_bc_score` per cluster), not as a reproducer.
2. **`T06A0377` is not the model TP.** It is `role = extreme_depleter`, chosen off the
   log2FC ladder. The consensus-derived picks are **`model_TP = T06A1103`** and
   **`model_TN = T02A0195`**, from `collate_seed_predictions.py`.
3. **`collate_seed_predictions.py`'s metagenomic rows are the BC head applied to meta
   sequences.** They are not valid META model calls — never reuse them as such.

`_v3` differs from `_v2` in the `nt_source` column only — a label correction on the 46
design rows (→ `dnachisel_ecoli_aarI_avoid`). The nucleotides are byte-identical in 72/72
rows. `_v2` is retained byte-untouched as the backup.

---

## `tools/` — utilities, not paper figures

`codon_optimization/` (order-list nucleotide provenance — DNAChisel, the Forsberg
`CodonOptimize.py`; both GSAF reference libraries were optimized with it, see
**PROVENANCE.md Part 4b**), `cluster_csv.py`,
`download_Uniref50_filter.py`, `make_lite_csv.py`, `cluster_downsample.sh`.

`cluster_csv.py` is an MMseqs2 easy-cluster wrapper (adds a `cluster_rep` column).
`embed_sequences.py` does **not** do clustering, so it is not a replacement — but note
the pipeline does not use this script either: `00_cluster_and_split.py` calls `mmseqs`
directly. It is a standalone convenience tool.

**Embeddings are centralized (2026-08-18).** `tools/embeddings_manifest.json` declares all 10
embedding artifacts — input, output, expected row count, consumers, and the `--prepend-m`
policy each was built with, with the evidence for that policy. `tools/embed_all.sh` expands a
manifest entry into an `embed_sequences.py` call: `--list` to see them, `--run` to execute
(dry-run is the default because re-embedding is not bit-reproducible across devices — see
README.md section 6). `tools/embed_probe.py`
was deleted in the same pass, and `rescue_lib.esmc_embed` — a second, independent copy of the
embedding loop — was removed in favour of `data_prep/embed_runner.py`.

Retired here: `convertDNA.py` (DNA→protein translation, subsumed by
`embed_sequences.py --input-type dna_fasta`, which carries its own `find_and_translate`
at line 145) and `filter_syntheticPDB.py`.

**Two root-finding conventions — know which one a script uses before moving it.**

| Location | Convention | Safe to move? |
|---|---|---|
| `ToxNatFilterPipeline/` (except the rescue pipeline) | marker search for `data_paths.py` + `colors.py` | yes |
| `figures/scripts/` | most use marker search; inspect each resolver | usually, if its own-directory outputs also remain correct |
| Rescue scripts and some shared helpers | fixed `parents[N]` hops remain in several files | check and adjust before moving |

Moving a fixed-hop script between directory levels silently retargets its `_REPO`, so it
reads and writes the wrong tree with no error and no exception. Check before relocating.

---

## Two `outputs_*` dirs are INPUTS — do not clear them

Most `outputs_*/` directories are disposable renders. These two are not; downstream
figure code reads them, and deleting them breaks a figure:

| Directory | Read by | Breaks |
|---|---|---|
| `ToxNatFilterPipeline/outputs/eval_natfilter_3class_on_generated/` | `figures/scripts/render_confusion_matrices.py` (`NATGEN_CSV`, `confusion_matrix_summary.csv`) | **Figure 4c** |
| `ToxNatFilterPipeline/outputs/unanimous_tox_BC_GSAF/` | `bindcraft_rescue_pipeline/02_select_parent_designs.py` — `DEFAULT_TOXIC` = `removed_unanimous_toxic.csv` | Automatic parent-selection provenance (T01A1279 / T01A1470); the published T01A1011 substitution and cached panels require the separate rescue runs |

Model bundles: `models/mfix0611/` (canonical, 5 seeds) and `models/5class_run_mfix/`
(backs the 5-class CM). `0513_run`, `mfix0603`, `optuna_5132030`, `5class_run` and
`layer_sweep` are archived. The default model paths in `03_combined_inference.py` and
`01b_crosscheck_toxfilter.py` now point at mfix0611 seed 5132030; the *write* defaults in
`01_train_toxfilter.py` / `02_train_natfilter.py` use `models/outputs_replication/single_seed_replica/`,
so a standalone training run cannot overwrite the canonical bundles.

`--regenerate-canonical` retargets the seed and model/output directories to seed 5132030;
it does **not** restore the training search grids. For the recorded BC training specification,
pass the orchestrator's PCA and precision grids explicitly (training overwrites the named
canonical destination):

```bash
python ToxNatFilterPipeline/train/01_train_toxfilter.py --regenerate-canonical --head bc \
  --pca-components 20 50 100 125 200 300 \
  --precision-targets 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 \
  --refit-metric ap --min-support 20 --n-jobs 1
python ToxNatFilterPipeline/train/02_train_natfilter.py --regenerate-canonical
```

For the META training specification, use the same explicit grid with `--head meta`.
These are training specifications, not a claim of bit-identical model reproduction.
The standalone defaults of other stages vary; the orchestrator passes seed-specific paths
explicitly. In particular, QC needs `--splits-dir` and `--output-dir` as well as `--seed`.
Some defaults still reference archived trees such as `outputs_0513`; those paths are not
canonical paper inputs.

## Retired code

Everything with no kept output was moved to `attic/` and then removed from the tree.
Nothing was lost — including scripts that had never been committed before.

```bash
git show --stat attic-retired            # list everything retired
git checkout attic-retired -- attic/<path>   # restore one file
git show --stat scratch-rescue           # the pre-reorg scratch/ snapshot
```

| Tag | Contents |
|---|---|
| `scratch-rescue` | every `scratch/` code file, committed verbatim at its original path before any move |
| `attic-retired` | the 44 retired files, at their original paths under `attic/` |
| `attic-retired-0911` | the retired ref7k replica codon-optimizer (3 files) under `attic/`; superseded by `CodonOptimize.py` — see PROVENANCE.md Part 4b |

Non-code `scratch/` contents (manuscript `.pptx`/`.docx`, PDFs, large embedding CSVs)
were **moved, not deleted**, to
`/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804/`.
