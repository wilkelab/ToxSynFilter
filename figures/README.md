# `figures/` — manuscript figure code, style package, and rendered panels

> **Note.** This directory is the collection point for the manuscript figures. Panel
> scripts and their rendered outputs are being gathered here so the paper's figures are
> in one place instead of scattered across directories throughout the repo.
> This is an ongoing migration — expect the contents below to grow and change over time.
> The authoritative panel → script map is always the top-level [`FIGURES.md`](../FIGURES.md).

*Writing or editing figure code? The rules live in [`CLAUDE.md`](CLAUDE.md) — style API,
path resolution, tracked galleries and scratch outputs. This file is orientation: what is here and how to run it.*

## What is actually in here

```
figures/
  figure_style.py            matplotlib helpers: apply_style, FS, panel_label,
                             format_colorbar, format_heatmap_text, save_figure, WIDTHS
  plotnine_style.py          plotnine helpers: paper_theme, legend_inside,
                             figure_size_for, save_plotnine
  cm_plotnine.py             confusion-matrix typography: cm_style, CM_COUNT_SIZE, CM_PCT_SIZE
  paper.mplstyle             matplotlib rcParams loaded by apply_style()
  __init__.py                package docstring + the sys.path wiring recipe

  main/                      TRACKED gallery -- every main panel, paper-facing names
  supplemental/              TRACKED gallery -- unnumbered, filename carries the content

  scripts/                   figure-local panel renderers and the collector
    collect_figures.py             builds both galleries above (start here)
    render_confusion_matrices.py   the five manuscript CM panels
    replot_01_curves.py            step-01 PR/AUROC from saved CSVs, no retraining
    aux_replot_pr_overlay_matched.py   Fig 3b restyle
    cart_doublefilter_recovery.py      Fig 5e
    natfilter_alone_enrichment.py      supplemental CAR-T enrichment
    panel_toxicity_funnel_5seed.py     Fig 3e
    README_fig5_cart.md            per-figure notes: error bars, embedding convention

  _renders/                  scratch output from the scripts above (gitignored).
                             The galleries are the deliverable; this is the working
                             tree behind them, regenerated on demand.

  CLAUDE.md                  rules for agents editing figure code (gitignored, local-only)
```

Everything here renders from **already-computed** pipeline outputs — no model inference, no
GPU. All of it is cheap and safe to re-run.

## The panels that currently live here

Panel letters below are the **post-2026-08-08** numbering; see `../FIGURES.md` for the
old -> new map.

| Panel | Script (all under `scripts/`) | Scratch output |
|---|---|---|
| **3c** ToxFilter CM, BC head / BindCraft split | `render_confusion_matrices.py` key `tox` | `_renders/cm_playground_tox.png` |
| **3d** NatFilter CM, held-out test set | `render_confusion_matrices.py` key `nattest` | `_renders/cm_playground_nattest.png` |
| **3e** % toxic funnel across 5 seeds | `panel_toxicity_funnel_5seed.py` | `_renders/` |
| **4c** NatFilter CM on generated designs | `render_confusion_matrices.py` key `natgen` | `_renders/cm_playground_natgen.png` |
| **5b** ToxFilter CM on the Leah CAR-T set | `render_confusion_matrices.py` key `leah` | `_renders/cm_playground_leah.png` |
| **5e** Double-filter recovery, CAR-T | `cart_doublefilter_recovery.py` | `_renders/` |
| supp. 5-class NatFilter CM | `render_confusion_matrices.py` key `nat5` | `_renders/cm_playground_nat5.png` |
| supp. NatFilter-alone CAR-T enrichment | `natfilter_alone_enrichment.py` | `_renders/` |

The **deliverable** is `main/` and `supplemental/`, not `_renders/`. After re-rendering
anything, run `python figures/scripts/collect_figures.py` to refresh them.

Other manuscript panels are still produced by scripts elsewhere in the repo (pipeline,
`R_scripts/`, `validation/`, `PropertyAnalysis/`) — `FIGURES.md` maps all of them.

## Running them

The commands below use the repo root as cwd. Current figure-local producers locate the
repo using marker files, so their anchored defaults do not require this cwd; relative CLI
paths do. Producers outside `figures/` can have other cwd requirements; see `FIGURES.md`:

```bash
cd /stor/home/dhc837/ToxicityFilter_mfix
python figures/scripts/render_confusion_matrices.py
python figures/scripts/panel_toxicity_funnel_5seed.py
python figures/scripts/cart_doublefilter_recovery.py
python figures/scripts/natfilter_alone_enrichment.py
```

`render_confusion_matrices.py` recomputes nothing from models — each matrix is rebuilt from
saved numbers. Its `CONFIG` block holds the published per-matrix palettes and fill ranges and
is the place to re-tune them; set `RENDER = [...]` to render only the ones you're working on.
The `cm_playground_` stem is historical — it came from `scratch/cm_palette_playground.py`.
These are the shipped panels, not a playground.

## Tracked vs. generated

Figure code and the published PNG galleries are tracked. Generated scratch files are ignored:

| Path | Status |
|---|---|
| `*.py`, `*.mplstyle`, `README.md` | tracked |
| `CLAUDE.md` | ignored — agent instructions are local-only (`.gitignore:235`) |
| `figures/_renders/**` | ignored (scratch renders) |
| `figures/main/**`, `figures/supplemental/**` | **tracked** (the galleries) |
| `figures/standardized/`, `figures/standardized_heavy/` | ignored (no longer produced) |
| `__pycache__/` | ignored |

A clone includes the published galleries and their scripts. Rebuilding a gallery also
requires each producer's stored inputs; many large datasets live outside the repo. Scratch
renders can be regenerated when those inputs are available.

## The typography / dimension convention

The shared package supplies these targets. Individual producers can override typography
and dimensions, so this is a convention rather than certification of every shipped panel:

- **Body text 8–9 pt**, inside a 2 pt band — tick / legend / annotation 8, axis-label /
  colorbar-label / cell 8, axis-title / panel-title / figure-title 9. Authoritative values are
  the `FS` dict in `figure_style.py:55-66`.
- **Panel letters** are bold, `FS["letter"]` = 9 pt, and are a **deck element** added in
  PowerPoint / Illustrator — exempt from the 2 pt-spread rule.
- **Absolute range:** nothing outside **6–12 pt** at final size.
- **Width classes:** `one_col` 8.7 cm (3.42 in), `intermediate` 11.4 cm (4.49 in), `two_col`
  17.8 cm (7.01 in). Each panel is rendered at the width it will be *placed* at.
- **Output:** **600-dpi PNG**. PDF emission was removed repo-wide; pass `formats=("pdf", "png")`
  explicitly for a one-off vector copy. With a target width and no tight cropping,
  `save_figure` changes canvas dimensions proportionally while text retains its point size.
  `save_plotnine` sets explicit width/height. Tight cropping changes the saved dimensions.

**Known drift:** `paper.mplstyle` still carries the pre-bump rc defaults (`font.size 7`,
`xtick/ytick.labelsize 7`, `legend.fontsize 7`, `figure.titlesize 10`) while `FS` was raised to
8/9 on 2026-07-20. Text sized from `FS` is correct; text that falls through to the rc defaults
renders a point small. `cm_plotnine.py` now correctly documents 8 pt count/percentage
constants. Changing the mplstyle would alter existing renders and requires an explicit
style decision.

## History — the audit tooling is retired

There is **no typography gate**, by decision. `audit_figure_text.py`, the pre-commit hook,
`render_all_figures.py`, `make_contact_sheet.py`, the `figure_manifest.yaml` width map and the
audit notes were all retired on 2026-08-04 (commit `e288fc9`), because:

- the gate only ever failed on **font size** (the 6–12 pt band and the 2 pt spread) — figure
  width/height was printed but never checked;
- it scanned a separate `figures/standardized*` re-render tree rather than the shipped figures;
- nothing loaded `figure_manifest.yaml`.

The retired `audit/` CSVs and contact sheet are absent from the current checkout. Any
recovered copies describe that old pass; they do not certify the current gallery.

The per-panel width map that was in `figure_manifest.yaml` now lives in
[`FIGURES.md`](../FIGURES.md). Recover the retired tooling with
`git log --diff-filter=D -- figures/` or `git show attic-retired`.

Two environment switches survive from that era:

- `FIG_AUDIT=1` makes `save_figure` / `save_plotnine` emit `*.audit.json` sidecars next to the
  outputs and warn inline. Advisory self-check only; nothing consumes them. Draw matplotlib
  figures first so tick text is included. Sidecars have no image hash and can be stale;
  plotnine audits a separate draw, so neither path certifies the neighboring PNG.
- `FIG_STD_ROOT=<dir>` redirects only saves routed through `std_stem` (including the two
  shared save helpers). It mirrors repo-relative paths, but external paths collapse to their
  basename (`figure_style.py:75`), which can collide. Direct saves and nonfigure outputs
  such as tables are unaffected. Inspect a producer's writers or use its explicit output
  arguments before assuming a scratch render cannot overwrite canonical files.
