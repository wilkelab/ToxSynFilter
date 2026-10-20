# Appendix — non-Python release surface

Your task asked for every **Python** script, and [`script_inventory.csv`](script_inventory.csv)
covers all 98 of them. This appendix exists because a Python-only inventory would strand
**four sole producers of shipped panels** and the canonical figure runner itself. Nothing
here is a Python-inventory gap; it is scope that has to ship anyway.

## Executable files (12)

| File | LOC | Role | Disposition |
|---|---|---|---|
| `R_scripts/Deseq2_pipeline/DESEQ2_pipeline_080426.R` | 867 | **The most reproduction-critical non-Python file in the repo.** Runs DESeq2 (`~replicate+group`, poscounts, apeglm) and writes the toxicity label tables every ToxFilter head trains on, plus main Fig 1b and the 30k replicate-scatter/volcano supplementals. Its Python sibling `promote_deseq2_labels.py` only *promotes* its output. | **KEEP** · CORE+REPRODUCTION |
| `R_scripts/plot_Fig2_PCA.R` | 87 | **Sole renderer of main Fig 2b.** The Python half (`aux_compute_PCA_embeddings.py`, KEEP) computes `pca_coords.csv` and then prints an instruction to run this. Without it the release computes Fig 2b's coordinates and has nothing to draw them with. | **KEEP** · REPRODUCTION |
| `PropertyAnalysis/esmc_pll_vs_natfilter.ipynb` | 761 | **Sole producer of 2 registered supplementals** (`pll_auroc_and_roc`, `pll_auroc_by_generator`). Deliberately excluded from the figure runner. Three inventoried Python rows (`build_pll_inputs.py`, `compute_esmc_pll.py`, `validate_esmc_pll_shuffle.py`) exist only to feed it. Must be run top to bottom; cell 10 needs step-05 output that is gitignored. | **KEEP** · REPRODUCTION |
| `PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb` | 790 | **Sole producer of the K+E cross-paper comparison supplemental.** Also on the runner's not-run list. Writes to a gitignored dir, so `collect_figures.py --check` reports MISSING until run. | **KEEP** · REPRODUCTION |
| `tools/render_all_figures.sh` | 206 | **The canonical figure entry point** — 34 targets, 3 tiers, per-target `cwd`. A Python-only inventory names no entry point for the documented reproduce workflow. | **KEEP** · CORE+REPRODUCTION |
| `tools/embed_all.sh` | 159 | Embedding-regeneration driver; shells out to `tools/_manifest_query.py` (KEEP) and `embed_sequences.py`. Documented at `README.md:195-196`. | **KEEP** · CORE+REPRODUCTION |
| `R_scripts/log2fold-toxic-nontoxic.R` | 59 | Registered always-tier target; writes **both** log2FC density panels (7k + 30k). Reproduces main Fig 1a's *data* but not its *bytes* (ggplot2 4.x typography), which is why the collector registers that panel EXTERNAL and `--check` never calls it stale. | **KEEP** · REPRODUCTION |
| `R_scripts/PlotDistribution.R` | 80 | Read-count distribution panels; same registered target. Imports `colors.py`'s palette. | **KEEP** · REPRODUCTION |
| `tools/cluster_downsample.sh` | 158 | MMseqs2 linclust downsampling of the natural class; step 2 of the UniRef/MGnify acquisition chain between `download_Uniref50_filter.py` and `embed_all.sh`. | **KEEP** · REPRODUCTION · needs MMseqs2 |
| `validation/.../tidy_monoculture_od.R` | 265 | **Ambiguous — see §8.12 of the summary.** Same name and interface as the 221-line root `.py`; the shared plotting library acknowledges both as valid producers, but every documented target invokes the `.py`. If it is the superseded predecessor it is the one genuine OBSOLETE candidate in the repo. | **AUTHOR DECISION** |
| `R_scripts/plot_tox_score_dist.R` | 68 | **Ambiguous.** In no documented workflow — absent from `FIGURES.md`, the runner's targets and `collect_figures.py`; its only mention anywhere is a comment in the release packager. Plots BhCas12b-library predictions, which is *not* the panel `panel_untested_score_dist.py` produces, so it is not a duplicate. Reads archive-only inputs. | **AUTHOR DECISION** — does its panel appear in the manuscript? |
| `tools/run_relaxed_natfilter.sh` | 109 | **RETIRED in `4b5cb6f` (2026-10-19).** Was the strongest OBSOLETE candidate. Its premise — that relaxed NatFilter is a non-default side experiment needing `_natrelaxed` output dirs — was inverted by `9a3cb01`, which made relaxed the default in all four scripts it drives. But it also encodes the only written recipe for the Fig 5c AF2 symlink collection. Retarget at `--nat-threshold 0` to regenerate the now-non-default base-rule control, or retire. | **AUTHOR DECISION** |

## Data and config that must ship

| File | Why it is load-bearing |
|---|---|
| `tools/embeddings_manifest.json` | Both `embed_all.sh` and the inventoried `tools/_manifest_query.py` (KEEP) are inert without it. |
| `requirements-R.txt` | Every R target needs it. The project rule "`requirements.txt` is the ONE dependency file" scopes to **pip**, not to R — a Python-only view implies a dependency story that is only half true. |
| `figures/paper.mplstyle` | Tracked, and required by `figure_style.apply_style` (`:57`, `:81`). Verified present. |
| `bindcraft_rescue_pipeline/configs/*.json` (2) | AF2/BindCraft run configuration for rescue stages 05/05b. |
| `models/mfix0611/` | All 16 bundles tracked (81 MB), so `predict.py` and the test suite run from a clean clone. |
| `data/T2_M1_vs_M2_DESeq2_shrunken_{7k,30k}.csv` | The labels. Tracked, which is why `promote_deseq2_labels.py` is REPRODUCTION rather than CORE. |

## Recommend removing from version control

| File | Reason |
|---|---|
| `.vscode/launch.json` | Tracked IDE config embedding the author's absolute home-directory data paths. No reproduction value. Invisible to a Python-only inventory. |
| `validation/Toxicity of potential inhibitors.xlsx` | Tracked binary with **zero consumers** anywhere — no `.py`, `.md`, `.sh` or `.R` references it. Identify what it documents and wire it to something, or drop it. |

## Not shipping, but currently doing documentation work

`docs/figure_audit/` — 13 untracked Markdown files, ~900 KB of line-anchored audit notes.
They are the *only* documentation for 8 scripts that are otherwise undocumented
(`_metrics_lib.py`, `collate_seed_predictions.py`, `aux_select_for_testing.py`,
`02_train_natfilter_5class.py`, `figure_style.py`, `plotnine_style.py`, `combine_trials.py`,
`plot_monoculture_growth.py`, `plot_monoculture_subset.py`). Because they are untracked they
will not reach a public clone. Decide whether they are release material; if not, those eight
scripts become genuinely undocumented on release.

`CLAUDE.md` and `figures/CLAUDE.md` are also untracked and will not ship — correct, but note
that `CLAUDE.md` is currently the only place two facts are written down, and it is stale on
two others (see §6 of the summary).
