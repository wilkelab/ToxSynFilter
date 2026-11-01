# Manuscript figures

[FIGURES.md](../paper/docs/FIGURES.md) lists what every panel reads, with its command and working
directory. Published PNGs are tracked in `main/` and `supplemental/`; temporary renders go
to `_renders/`. `main/` holds one image per manuscript figure, `supplemental/` holds single
panels.

## Regenerate figures

`figureN.py` draws every data panel of manuscript figure N onto one grid, so the panels of
a figure share a coordinate system and need no realignment. Each runs from the repo root
with no arguments. The panel modules in `figN/` can also run alone, and the composite calls
the same `draw()` they do, so the two cannot disagree:

```bash
python figures/figure3.py          # the whole figure
python figures/fig3/panel_3d.py    # one panel
```

For everything at once, use [paper/tools/render_all_figures.sh](../paper/tools/render_all_figures.sh).
It is a dry run by default; `--list` prints every target with its tier and the working
directory it must run from, which differs per producer. `--run` renders and then collects.

`--run` on its own renders only the cheap set -- targets that re-render from stored
predictions, tables, embeddings and coordinate caches. Refitting a model, re-running
inference, recomputing SHAP and re-running the DESeq2 pipeline need `--run --full` and take
hours. Without it those panels are not re-rendered and keep the published copies in `main/`
and `supplemental/`, so anything the closing collector check calls stale or absent is
expected on a quick run. Naming a target on the command line runs it whatever its tier.
The collector copies outputs; it does not run producers. A clone includes rendered
galleries, but regeneration can require the [external data bundle](../paper/docs/BUNDLE.md).
The schematic panels are drawn outside this repository: the panel map gives them no
producer, and the collector lists them without copying or checking them.

See [CAR-T panel notes](scripts/README_cart_panels.md) for group and error-bar definitions.

## Shared styles

Use `figure_style.apply_style()` and `save_figure()` for matplotlib;
`plotnine_style.paper_theme()` and `save_plotnine()` for plotnine.
`cm_plotnine.py` supplies confusion-matrix typography; `colors.py` supplies the palette.

Render at the intended physical width: `one_col` = 8.7 cm, `intermediate` = 11.4 cm,
`two_col` = 17.8 cm. Default exports are 600-dpi PNGs. Pass `formats=("pdf", "png")`
for vector output. Tight cropping can change the final dimensions.

The `FS` sizes are the contract: 8-point body text, 9-point titles. `paper.mplstyle` sets the
matplotlib base font, tick labels and legend to 7 point, so any tick, legend or annotation
text left at the rc default renders a point under the contract -- size it from `FS`
explicitly.`FIG_AUDIT=1` writes a `<stem>.audit.json` beside each saved figure with every text size in
it, and warns inline about sizes outside 6-12 point and body text more than 2 point apart;
nothing consumes those sidecars. `FIG_STD_ROOT` redirects saves routed through the shared
helpers; direct saves and tables may still use their original paths.
