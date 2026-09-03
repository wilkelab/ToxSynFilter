# CAR-T transfer figures

Two standalone CAR-T panels. Both render from already-computed pipeline outputs — no
re-inference, no GPU — so both are cheap to regenerate. Both use the shared
`figures.figure_style` typography/width system (600-dpi PNG).

| Script | Output stem | What it shows |
|---|---|---|
| `cart_doublefilter_recovery.py` | `cart_doublefilter_recovery` | Recovery rate across three nested groups (model-positive → ToxFilter-pass/BindCraft-like → double-pass) with a dashed MPNN base-rate line |
| `natfilter_alone_enrichment.py` | `natfilter_alone_enrichment` | Recovery rate for BindCraft-like vs natural-like, NatFilter alone, same base-rate line |

## Run
```bash
cd /home/dhc837/ToxicityFilter_mfix
python figures/scripts/cart_doublefilter_recovery.py
python figures/scripts/natfilter_alone_enrichment.py
```
Outputs → `figures/_renders/` (gitignored). Each script prints the exact numbers it used.

## Embedding convention (IMPORTANT)
Both read whatever `--input-dir` points at. Default = **m_conditional**
(`outputs_04b_LEAH_mpnn_DoubleFilter`), which matches the manuscript text and the project
inference convention. To render the addM variant, pass the corresponding `..._addM` output dir.

## Font self-check (advisory)
```bash
FIG_AUDIT=1 python figures/scripts/cart_doublefilter_recovery.py  # inline font-size warnings
```

## Error bars
`--errorbar cluster` (default) resamples whole **teams**, not sequences — teams are the
independent replication unit given within-team correlation. Marginal CIs overlap; that is not
the test. Judge separation from the paired difference bootstrap described in the
`cart_doublefilter_recovery.py` docstring, not from marginal-CI overlap.

## NatFilter definition (corrected 2026-09-01)
Both panels cut naturalness the same way: **natural = metagenomic ∪ uniref** (argmax on
`pred_nat_str`). `cart_doublefilter_recovery.py` previously used `natfilter_pass_strict`,
which is `pred_nat == metagenomic` only ([`04b_predict_leah_double_filter.py:205`]) — so
uniref, the other *natural* class, counted as a NatFilter fail.

That was a **conceptual error, not a stricter setting**. It routed 2,692 uniref-called
sequences recovering at 55.6% into the "fail" group, pulling it onto the base rate (42.6%
vs a 45.0% base) and shrinking the naturalness increment. It also made the middle bar
unlabelable: 2,692 of its 7,051 members (38.2%) were uniref-called, so "BindCraft-like"
would have asserted something the classifier did not say.

A `--nat-def` flag that reproduced the old grouping was added and then **removed
2026-09-03** — there is no reason to plot a cut that miscounts a natural class as
unnatural, so the option is gone rather than deprecated. Recover from git if the old
numbers are ever needed.

## Provenance (seed 5132030, mfix0611, m_conditional)
- model-positive 6.0% (n=218) → ToxFilter-pass/BindCraft-like 34.6% (n=4,359) →
  double-pass 57.3% (n=4,384); MPNN base 45.0%
  Paired team-clustered bootstrap: mid vs model-positive p=0.004; double vs model-positive
  p<2e-4; double vs mid p=0.03.
- For the record, the retired metagenomic-only cut gave 6.0% (n=218) → 42.6% (n=7,051)
  → 60.0% (n=1,692) on the same base rate. Not reproducible from the current script.

## History
`panel_A_schematic.py`, `panel_B_transfer.py`, `panel_C_convergence.py` and
`panel_C_props_compare.py` were retired 2026-08-04 — those panels are not used in the paper.
`panel_D_doublefilter.py` was renamed to `cart_doublefilter_recovery.py` at the same time,
since a lone "panel D" is misleading with no A–C. The rename is output-identical (verified
pixel-for-pixel). Recover the retired panels with
`git log --diff-filter=D -- figures/fig5_cart/`.
