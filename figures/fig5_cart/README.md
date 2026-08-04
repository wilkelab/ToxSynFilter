# CAR-T transfer figures

Two standalone CAR-T panels. Both render from already-computed pipeline outputs — no
re-inference, no GPU — so both are cheap to regenerate. Both use the shared
`figures.figure_style` typography/width system (vector PDF + 600-dpi PNG).

| Script | Output stem | What it shows |
|---|---|---|
| `cart_doublefilter_recovery.py` | `cart_doublefilter_recovery` | Recovery rate across three nested groups (model-positive → ToxFilter-pass/NatFilter-fail → double-pass) with a dashed MPNN base-rate line |
| `natfilter_alone_enrichment.py` | `natfilter_alone_enrichment` | Recovery rate for BindCraft-like vs natural-like, NatFilter alone, same base-rate line |

## Run
```bash
cd /home/dhc837/ToxicityFilter_mfix
python figures/fig5_cart/cart_doublefilter_recovery.py
python figures/fig5_cart/natfilter_alone_enrichment.py
```
Outputs → `figures/fig5_cart/panels/` (gitignored). Each script prints the exact numbers it used.

## Embedding convention (IMPORTANT)
Both read whatever `--input-dir` points at. Default = **m_conditional**
(`outputs_04b_LEAH_mpnn_DoubleFilter`), which matches the manuscript text and the project
inference convention. To render the addM variant, pass the corresponding `..._addM` output dir.

## Font audit (enforced)
```bash
FIG_AUDIT=1 python figures/fig5_cart/cart_doublefilter_recovery.py  # writes *.audit.json + self-check
python figures/audit_figure_text.py --strict                        # repo gate
```

## Error bars
`--errorbar cluster` (default) resamples whole **teams**, not sequences — teams are the
independent replication unit given within-team correlation. Marginal CIs overlap; that is not
the test. Judge separation from the paired difference bootstrap described in the
`cart_doublefilter_recovery.py` docstring, not from marginal-CI overlap.

## Provenance (seed 5132030, mfix0611, m_conditional)
- recovery: model-positive 6% → ToxFilter-pass/NatFilter-fail 43% → double-pass 60%; MPNN base 45%

## History
`panel_A_schematic.py`, `panel_B_transfer.py`, `panel_C_convergence.py` and
`panel_C_props_compare.py` were retired 2026-08-04 — those panels are not used in the paper.
`panel_D_doublefilter.py` was renamed to `cart_doublefilter_recovery.py` at the same time,
since a lone "panel D" is misleading with no A–C. The rename is output-identical (verified
pixel-for-pixel). Recover the retired panels with
`git log --diff-filter=D -- figures/fig5_cart/`.
