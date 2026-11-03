# Manuscript figures

[FIGURES.md](../docs/FIGURES.md) is the panel map: what each panel reads, its command, and the
working directory it must run from. `main/` and `supplemental/` are tracked galleries — `main/`
holds one image per manuscript figure, `supplemental/` holds single panels — so a bare clone
browses every panel this repo draws without running anything. Panels 1a, 3a and 5a are
schematics made outside it.

**`figureN.py` draws every data panel of manuscript figure N onto one grid**, so the panels of a
figure share a coordinate system and need no realignment. The modules in `figN/` also run alone,
and the composite calls the same `draw()` they do, so the two cannot disagree. Both run from the
repo root with no arguments: a composite writes to `paper/figures/_renders/`, a panel module
run alone writes under `outputs_std_explore/`. Neither touches the galleries.

```bash
python paper/figures/figure3.py          # the whole figure
python paper/figures/fig3/panel_3d.py    # one panel
```

To render everything, use `paper/tools/render_all_figures.sh`: the
[repo-root README](../../README.md) gives the invocations, [FIGURES.md](../docs/FIGURES.md) the
per-target tiers. [CAR-T panel notes](scripts/README_cart_panels.md) define the groups and
error bars behind Figure 4e and the NatFilter-alone supplemental panel.
