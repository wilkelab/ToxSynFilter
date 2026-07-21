# Figure Typography & Dimension Audit — ToxicityFilter manuscript

**Deck:** `Figures_ToxicityFilter_v2_07142026.pptx` (20 slides, 58 embedded PNGs, portrait 10.5×14.0 in canvas)
**Repo audited:** `/home/dhc837/ToxicityFilter_mfix` (canonical) + `/stor/home/dhc837/ToxicityFilter` (mirror)
**Method:** deck parsed read-only via stdlib `zipfile`+XML (no python-pptx); deck PNGs joined to on-disk sources by **pixel dimensions** (byte-hash failed — PowerPoint re-compresses on insert); source scripts audited by grep for figsize/dpi/font settings.
**Companion CSVs:** `figure_manifest_audit.csv` (69 panel placements), `figure_text_audit.csv` (source font settings), `powerpoint_figure_audit.csv` (185 shapes).

---

## 1. Major causes of inconsistency

1. **No shared style layer.** `colors.py` is colors only. Only `PropertyAnalysis/10_figure3_panelE_probaBC_quartiles.py` has a real font system (`FS_LETTER,FS_TITLE,FS_AXIS,FS_TICK = 11,9,8,7`, bold letter, PDF+PNG, `pdf.fonttype=42`) — it is the de-facto template and already matches the target spec.
2. **Two plotting stacks + R, styled independently.** plotnine (CMs, ROC/PR, UMAP/PCA, distributions), matplotlib (venn, pie, heatmap, quartiles), seaborn (heatmap), R/ggplot (read-count). mplstyle alone cannot cover plotnine — a parallel plotnine theme is required.
3. **Source DPI varies 150/200/300/600.** e.g. PCA/UMAP `dpi=150`, SHAP/heatmaps `dpi=200`, most `dpi=300`, quartiles `dpi=600`.
4. **Ad-hoc font sizes.** hardcoded 7/8/9/10/12/13/15/16 pt across scripts + plotnine defaults (base≈11) + plotnine `geom_text size=20/12` which are **not points** (CM cell text).
5. **The dominant effect is in the deck, not the scripts:** the same PNGs are placed at **effective DPIs from ~80 to ~1087** (panels shrunk to 28–35% or enlarged 150–375%). A single 8-pt source label therefore lands anywhere from ~2.4 pt (CM grids, slides 13–14) to ~13 pt on the page. Since the user assembles manually, the fix is to make each Python output render at the physical size it will be placed at, with one shared typography — so post-placement text is uniform.
6. **Non-uniform (aspect-distorting) stretch** on 3 placements: slide 6 SHAP beeswarm (342×248 dpi) & heatmap (258×156), slide 7 img4 (80×72).
7. **`make_cm_plot` copy-pasted 3×** (`04_predict_leah.py:163`, `01b_crosscheck_toxfilter.py:160`, `aux_matched_hyperparam_comparison.py:131`) — drift risk.
8. **`bbox_inches='tight'`** used widely (05b, 05c, 09, 09c, pies) — silently changes the saved physical width away from the intended figsize.

## 2. Already compliant
- `10_figure3_probaBC_quartiles.py` (Fig 6 panel E) — meets the target hierarchy; only needs to import the shared constants instead of redefining them.

## 3. Need only the shared style (font/dpi swap, same layout)
- plotnine CMs via `make_cm_plot` (LEAH img15/16/52, natfilter img10/31/58) — swap `geom_text` sizes to pt-mapped values + `paper_theme` + width class.
- ROC/PR family (img8/9/43/48–55) from `01b_crosscheck_toxfilter.py` — `paper_theme` + one-column width.
- pies (`makePieChart.py` img5, `analyze_lookalike_toxicity.py` img47) — replace fontsize=15/16 with `FS`.
- venns (`05b` img13, `05c` img56) — set label/title sizes, drop `bbox_inches=tight` size drift.
- seed-sensitivity PR (`aux_seed_sensitivity_report.py` img57), 5-class CM (`02_train_natfilter_5class.py` img58).

## 4. Need layout changes (not just fonts)
- **SHAP beeswarm** (`09` img17, `09b` img21) and **property heatmaps** (`09c` img18/22): source `dpi=200`, tick/cell fonts 7–8 pt already render **below 6 pt** after the deck's downscale, and are aspect-stretched. Need: fixed physical width, `layout="constrained"`, cell/tick fonts set for final size, and no non-uniform placement.
- **CM small-multiple grids** (slides 13–14, 16, 18): assemble as one multipanel figure at two-column width with per-cell fonts sized for final, rather than shrinking 6 independent CMs.
- **Fig 2 pie** (img5): 15/16-pt titles render at ~12–12.8 pt (at/over the 12-pt ceiling) — reduce per hierarchy.

## 5. Text altered by PowerPoint scaling (source is fine; deck rescales)
Essentially all data panels — see `figure_manifest_audit.csv` `ppt_scale_factor` column. Worst: CM grids (scale 0.30–0.35), ROC/PR (0.66), SHAP (0.58), pies (0.80, enlarging). Panel letters are PPT-native and inconsistent (20 pt main, 14 pt Fig 3, 16 pt Fig 6). **These are the user's assembly domain** — the Python fix ensures each output is *rendered* at its target width so that placing at ~100% yields consistent text.

## 6. Require manual intervention / user decision
- **External / unmatched images** (no on-disk PNG): img2, img4, img12, img19, img20, img24–30 — likely PyMOL structure renders, the graphical-abstract art, and rescue-pipeline AA/MPNN-temp plots outside scanned roots. Out of Python scope; user attribution needed.
- **R figure** img23 (`plot_read_count_distribution`) — separate toolchain; give a matching ggplot theme or exclude.
- **WIP/placeholder panels** (excluded from this pass): Fig 2 "Maybe replace with UMAP", Fig 3 "Show strict natfilter CM"/"Natfilter quartile", Fig 5 "Connection to low prot mpnn temp", Fig 6 rescue schematic / "AA-distribution".
- **PPT-native schematics** (Fig 3 slide 4, Suppl slide 8) — hand-drawn; left to user/Illustrator.
- **Width-class map** (§Recommended in plan) — proposed from deck relative sizes; needs user confirm.

## 7. Proposed source files to create
`figures/paper.mplstyle`, `figures/figure_style.py`, `figures/plotnine_style.py`, `figures/figure_manifest.yaml`, `figures/render_all_figures.py`, `figures/audit_figure_text.py`, `figures/make_contact_sheet.py`. (Contents specified in the approved plan; matplotlib **and** plotnine both covered.)

## 8. Ordered implementation plan
0. (done) Pre-implementation audit CSVs + this report.
1. Build `figures/` infra (mplstyle + figure_style + plotnine_style) — new files, no source risk. Self-test the audit helpers.
2. Centralize `make_cm_plot` (dedupe 3 copies) with pt-mapped cell text.
3. Apply shared style to each locked script's **plot-only** path (reload saved artifacts; no retrain).
4. `render_all_figures.py` regenerate; `audit_figure_text.py` must report 0 panels outside 6–12 pt and 0 width mismatches.
5. `make_contact_sheet.py` visual QC.

## 9. Explicit scientific-content risks
- **Re-running heavy scripts could change results.** `01_train_toxfilter`, `01b_crosscheck`, `04_predict_leah`, `09/09b` SHAP retrain/re-infer (some GPU/embedding-bound; SHAP over ~15.9k-SV SVMs is slow). Mitigation: **plotting-only** re-render from saved predictions/CVs; if a plot cannot be separated from compute, it is listed as "could-not-run" rather than retrained.
- **Font/size edits must not touch** data, seeds, thresholds, axis limits, category/panel order, colors, or wording. Every edit confined to style/size/save calls; final diff reviewed to separate typography from any accidental logic change.
- **`geom_text size` conversion** (plotnine non-pt units → pt) changes only *rendered text size*, not values/labels — verify visually that counts/percentages are unchanged.
- **Dropping `bbox_inches='tight'`** changes saved canvas to the exact intended width but can reveal clipping — each such figure re-checked for clipped labels/legends.
