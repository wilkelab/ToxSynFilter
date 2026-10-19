# Manuscript figures

[FIGURES.md](../FIGURES.md) maps panels to producer scripts, inputs, commands, and
working directories. Published PNGs are tracked in `main/` and `supplemental/`;
temporary renders go to `_renders/`.

## Regenerate panels

Use [tools/render_all_figures.sh](../tools/render_all_figures.sh). It is a dry run by
default; `--list` prints every target with its tier and the working directory it must run
from, which differs per producer. `--run` renders and then collects.

The collector copies outputs; it does not run producers. A clone includes rendered
galleries, but regeneration can require the [external data bundle](../docs/BUNDLE.md).
Schematics drawn outside the repository are listed separately in the panel map.

See [CAR-T panel notes](scripts/README_cart_panels.md) for group and error-bar definitions.

## Shared styles

Use `figure_style.apply_style()` and `save_figure()` for matplotlib;
`plotnine_style.paper_theme()` and `save_plotnine()` for plotnine.
`cm_plotnine.py` supplies confusion-matrix typography; `colors.py` supplies the palette.

Render at the intended physical width: `one_col` = 8.7 cm, `intermediate` = 11.4 cm,
`two_col` = 17.8 cm. Default exports are 600-dpi PNGs. Pass `formats=("pdf", "png")`
for vector output. Tight cropping can change the final dimensions.

The `FS` settings use 8-point body text and 9-point titles; some `paper.mplstyle`
defaults differ. Producers can override styles, so inspect the final render.
`FIG_AUDIT=1` emits advisory text-size reports. `FIG_STD_ROOT` redirects saves routed
through the shared helpers; direct saves and tables may still use their original paths.
