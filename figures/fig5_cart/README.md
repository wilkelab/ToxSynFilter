# Fig 5 — CAR-T transfer (4-panel, two-column)

Panel scripts for the revised CAR-T transfer figure. Each renders ONE manuscript panel from
already-computed pipeline outputs (no re-inference, no GPU). All use the shared
`figures.figure_style` typography/width system (vector PDF + 600-dpi PNG).

## Narrative
Frozen bacterial classifier → high-precision veto on MPNN CAR-T non-recovery (B) →
mechanistic convergence on the K/E-vs-R signature (C) → practical recovery enrichment (D),
under an explicit "no CAR-T retraining" schematic (A). The MPNN-specificity stratification
(55% vs 2%) is Kosonocky et al.'s result and lives in the supplement + a scope sentence, not
a main panel.

## Panels
| Panel | Script | What carries the message |
|---|---|---|
| A | `panel_A_schematic.py` | frozen model, no CAR-T tuning (deck-replaceable stub) |
| B | `panel_B_transfer.py` | **94% precision** — PR curve + frozen-threshold star + base-rate line + flagged-set composition bar |
| C | `panel_C_convergence.py` | PC1 is the top SHAP driver AND a K-vs-R axis |
| D | `panel_D_doublefilter.py` | recovery rate by filter group + team-clustered CIs (interim; → monoculture) |

## Embedding convention (IMPORTANT)
Panels B and D read whatever `--input-dir` points at. Defaults = **m_conditional**
(`outputs_04_LEAH_mpnn` / `outputs_04b_LEAH_mpnn_DoubleFilter`), the 94% / 218-flagged run
that matches the manuscript text and the project inference convention. To render the addM
variant (91.8% / 343) instead, pass the corresponding `..._addM` output dir. Panel C (SHAP)
is convention-independent.

## Run
```bash
cd /home/dhc837/ToxicityFilter_mfix
python figures/fig5_cart/panel_A_schematic.py
python figures/fig5_cart/panel_B_transfer.py       # default m_conditional
python figures/fig5_cart/panel_C_convergence.py
python figures/fig5_cart/panel_D_doublefilter.py
# addM variant example:
# python figures/fig5_cart/panel_B_transfer.py \
#   --input-dir ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04_LEAH_mpnn_addM
```
Outputs → `figures/fig5_cart/panels/`. Each script prints the exact numbers it used.

## Font audit (enforced)
```bash
FIG_AUDIT=1 python figures/fig5_cart/panel_B_transfer.py   # writes *.audit.json + self-check
python figures/audit_figure_text.py --strict               # repo gate
```

## Provenance (seed 5132030, mfix0611, m_conditional)
- B: n=8961, non-recovered=4928 (base rate 55%), flagged=218, precision 0.94, recall 0.04, AP 0.77
- C: PC1 = 24.6% of mean|SHAP|; ρ(PC1, K)=−0.81, ρ(PC1, R)=+0.68, ρ(PC1, K+E)=−0.67
- D: recovery model-positive 6% → ToxFilter-pass/NatFilter-fail 43% → double-pass 60%; MPNN base 45%

## Not included here / open
- Panel letters (A/B/C/D) are added in the deck (11 pt bold), not by these scripts.
- Panel A is a stub for deck replacement.
- `panel_D_monoculture.py` (four-quadrant monoculture arbitration) to be added when
  monoculture data are available; it replaces D at the same footprint.
