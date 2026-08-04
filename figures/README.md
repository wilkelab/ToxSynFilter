# Manuscript figure convention (shared + ENFORCED)

Every Python-generated figure for the ToxicityFilter paper must use this package so all
figures share one typography hierarchy and are rendered at a standard physical width. This
is enforced by an audit gate + pre-commit hook — do not hand-roll fonts/sizes per script.

## The convention
- **Typography band (2 pt):** body text lives in **8–9 pt** — tick/legend/annotation 8,
  axis-label/colorbar-label/cell 8, axis-title/panel-title/figure-title 9. Panel letters are
  11 pt bold and are a **deck element** (added in PowerPoint/Illustrator), exempt from the
  2 pt-spread rule.
- **Absolute range:** nothing outside **6–12 pt** at final size.
- **Width classes:** one_col = 8.7 cm (3.42 in), intermediate = 11.4 cm (4.49 in),
  two_col = 17.8 cm (7.01 in). Render each panel at the width it will be *placed* at.
- **Output:** editable vector **PDF + 600-dpi PNG**; `pdf.fonttype=42`; never rely on
  `bbox_inches='tight'` to set the width.

## How to write a compliant figure
```python
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root (adjust depth)

# matplotlib / seaborn:
from figures.figure_style import apply_style, FS, panel_label, format_colorbar, save_figure
apply_style()
...                                   # use FS['axis'], FS['tick'], FS['cell'], ...
save_figure(fig, out_stem, width_class="one_col")   # exact width, PDF+PNG, self-audit

# plotnine:
from figures.plotnine_style import paper_theme, save_plotnine
p = (ggplot(...) + ... + theme_minimal() + paper_theme())
save_plotnine(p, out_stem, width_class="intermediate")
# confusion matrices: + cm_style("one_col") and geom_text size=CM_COUNT_SIZE / CM_PCT_SIZE
```
Never hard-code `fontsize=`/`labelsize=` outside `FS`. Specialized objects (venn library,
seaborn colorbars, SHAP beeswarm) hard-code their own sizes — resize them after drawing with
`FS`/`format_colorbar` (see `05c_venn_testset_overlap.py`, `09c_regenerate_heatmaps.py`).

## Verify

```bash
FIG_AUDIT=1 python your_script.py                        # writes *.audit.json sidecars
python figures/audit_figure_text.py --root <dir> --strict # check a specific output tree
```
`FIG_AUDIT=1` makes every `save_figure`/`save_plotnine` write a `*.audit.json` sidecar and
warn on range/spread violations.

> **The pre-commit gate is currently OFF, by choice.** `figures/hooks/pre-commit` only fires
> when sidecars exist under `figures/standardized*`, and that tree was deleted as a redundant
> second copy of already-rendered figures. The hook is therefore a silent no-op — a green
> commit proves nothing about typography.
>
> Sidecars do still exist next to the real figures (`validation/monoculture/`,
> `outputs_testset_overlap/`, `figures/*/panels/`, `outputs_aux_3class_bc/`). To re-arm the
> gate, point `audit_figure_text.py` at those directories with `--root` and update the hook's
> existence check to match.

## Files
`figure_style.py` (matplotlib helpers + FS + audit), `plotnine_style.py` (plotnine theme +
save), `cm_plotnine.py` (confusion-matrix sizes), `paper.mplstyle`, `audit_figure_text.py`,
`render_confusion_matrices.py` (the four manuscript CM panels, palettes locked in its
CONFIG block).

`render_all_figures.py` and `make_contact_sheet.py` were retired on 2026-08-04: both existed
only to build and QC the `figures/standardized*` tree. Recover with
`git log --diff-filter=D -- figures/`.

The per-panel width map formerly in `figure_manifest.yaml` now lives in the top-level
[`FIGURES.md`](../FIGURES.md), which maps every panel to its generating script. The YAML
was retired because nothing loaded it (see `git show attic-retired`).
