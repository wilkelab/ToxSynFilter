# Manuscript figures

[FIGURES.md](../FIGURES.md) maps panels to producer scripts, inputs, commands, and
working directories. Published PNGs are tracked in `main/` and `supplemental/`;
temporary renders go to `_renders/`.

## Regenerate panels

Run producers with their stored inputs available, then collect the outputs. For example,
from the repository root:

```bash
python figures/scripts/render_confusion_matrices.py
python figures/scripts/panel_toxicity_funnel_5seed.py
python figures/scripts/cart_doublefilter_recovery.py
python figures/scripts/natfilter_alone_enrichment.py
python figures/scripts/collect_figures.py --check
python figures/scripts/collect_figures.py
```

The collector copies outputs; it does not run producers. A clone includes rendered
galleries, but regeneration can require the [external data bundle](../docs/BUNDLE.md).
Schematics drawn outside the repository are listed separately in the panel map.

| Renderer | Panels |
|---|---|
| `render_confusion_matrices.py` | 3c, 3d, 4c, 5b, five-class supplemental |
| `panel_toxicity_funnel_5seed.py` | 3e |
| `cart_doublefilter_recovery.py` | 5e |
| `natfilter_alone_enrichment.py` | CAR-T enrichment supplemental |
| `replot_01_curves.py` | ToxFilter PR/ROC curves from saved tables |
| `replot_natfilter_auroc.py` | NatFilter ROC from saved tables |
| `aux_replot_pr_overlay_matched.py` | Optional Figure 3b restyle |

See [CAR-T panel notes](scripts/README_fig5_cart.md) for group and error-bar definitions.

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
