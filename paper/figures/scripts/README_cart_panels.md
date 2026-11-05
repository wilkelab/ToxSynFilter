# CAR-T transfer panels

**Run from the repository root.** `natfilter_alone_enrichment.py` is the supplemental panel's
render target; `cart_doublefilter_recovery.py` is the module `fig4/panel_e.py` imports, so
published Figure 4e comes from `python paper/figures/figure4.py` and a direct run only leaves a
standalone copy in `paper/figures/_renders/`.

```bash
python paper/figures/scripts/cart_doublefilter_recovery.py
python paper/figures/scripts/natfilter_alone_enrichment.py
```

Both default to the tracked slim table `paper/data/figure_inputs/figure_tables/leah_canonical/`,
rebuilt with `python paper/tools/export_figure_tables.py --panel 4e` from the seed-5132030
`outputs_04b_LEAH_mpnn_DoubleFilter_natrelaxed` tree; `--input-dir` takes another stage-04b
run. That table was produced under the relaxed NatFilter rule, so a bindcraft call counts as
natural when `P(bindcraft) <= 0.8`. The recovery panel partitions the input into three disjoint groups —
toxic, nontoxic/BindCraft-like, nontoxic/natural — and the enrichment panel splits it
BindCraft-like against natural-like; natural means metagenomic or UniRef in both.

Rates are sequence-weighted. `--errorbar` exists on `cart_doublefilter_recovery.py` only:
`cluster` (default) is a 95% CI from resampling whole CAR-T teams, `se` a binomial SE assuming
independent sequences, `sd` the spread of per-team rates. Team labels come from the input table
or `--results-csv`; any row without a usable one becomes its own cluster, which collapses the CI
while leaving the plotted rates identical. Neither script implements a paired-bootstrap test, so
overlapping marginal CIs establish nothing about a between-group difference.
