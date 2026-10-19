# CAR-T transfer figures

Both panels render saved stage-04b predictions using the shared figure style.
Run from the repository root:

```bash
python figures/scripts/cart_doublefilter_recovery.py
python figures/scripts/natfilter_alone_enrichment.py
```

Outputs go to `figures/_renders/`. The default input is the tracked slim table
`ToxNatFilterPipeline/outputs/figure_tables/leah_canonical/`, regenerated with
`tools/export_figure_tables.py --panel 4e` from the seed-5132030 full tree
`outputs_04b_LEAH_canonical_natrelaxed`; `--input-dir` selects another run.
Stage 04b uses `LEAH_MPNN_EMBEDDINGS`. The regeneration recipe uses `--prepend-m never`
for internal CAR-T fusion domains; see [PROVENANCE.md](../../PROVENANCE.md) for the
historical embedding inputs.

## Groups and error bars

`cart_doublefilter_recovery.py` partitions sequences into three disjoint groups:
model-positive (predicted toxic), ToxFilter-pass/BindCraft-like, and double-pass.
`natfilter_alone_enrichment.py` compares BindCraft-like with natural-like sequences.
Both define natural as metagenomic or UniRef — i.e. not BindCraft — under the relaxed
ratio-0.2 rule that produced their input table, and show the overall recovery rate as a
reference line.

Rates are sequence-weighted. Default error bars are marginal 95% confidence intervals
from resampling whole teams, preserving within-team dependence. The double-filter
panel also supports binomial SE (assumes independent sequences) or SD of team rates
(between-team spread).

These scripts do not implement a paired-bootstrap significance test. Marginal-CI
overlap alone does not establish significance of a between-group difference.
