# Documented exceptions & known limitations — typography standardization

## Intentional exceptions (left as-is by design)

1. **PowerPoint/Illustrator-native elements** — panel letters (A/B/C…), figure-level
   schematics (Fig 3 workflow, Suppl workflow), the deck title. These live in the
   assembly deck, not in Python. The user assembles final figures manually; panel letters
   should be set to **11 pt bold** at final size in the deck (they are currently 20/16/14 pt
   and inconsistent — see `powerpoint_figure_audit.csv`).

2. **External / unmatched images** — `img2, img4, img12, img19, img20, img24–30` in the
   deck have no on-disk Python source (structure renders / graphical-abstract art /
   rescue-pipeline AA & MPNN-temperature plots outside the scanned roots). Out of scope for
   the Python typography pass; the user owns these.

3. **WIP / placeholder panels** — excluded from this pass per the "locked figures only"
   scope (Fig 3 "strict natfilter CM", Fig 5 "mpnn temp", Fig 6 rescue schematic, etc.).

## Deliberate hard-coded values retained (justified)

- **plotnine `geom_text size` for confusion-matrix cells** is expressed via
  `CM_COUNT_SIZE=8` / `CM_PCT_SIZE=7`. In plotnine 0.15 `geom_text size` maps 1:1 to points
  (calibrated empirically), so these ARE the point sizes — kept as shared constants, not
  magic numbers.
- **Angled axis-tick `element_text(..., size=7)`** in the natfilter CMs: the angle must be
  re-specified locally (plotnine element merge), so `size=7` is repeated there to keep the
  tick at the shared 7 pt. Documented, not an oversight.

## Known limitations of this pass (not yet standardized)

- **Non-CM auxiliary plotnine plots inside the heavy scripts** — e.g. `04_predict_leah`'s
  `ke_by_cm_cell` / `ke_predicted` / `score_distribution_leah`, and `01b`'s
  `score_distribution_by_model_split`, and `02`'s `pca_unbalanced/balanced`. These are NOT
  deck-locked figures; they still use default plotnine typography (base ≈ 11 pt). Applying
  the same one-line `+ paper_theme()` + `save_plotnine(width_class=…)` would standardize
  them if any become manuscript panels.
- **`audit_pdf_fontsizes`** requires `pdfminer.six` (not installed). The primary audit
  (recursive matplotlib `Text` at final physical size, via `FIG_AUDIT`) is fully in place
  and is what every "0 violations" result is based on; PDF-span auditing is an optional
  secondary check.
- **`aux_matched_hyperparam_comparison.py`** not edited (low deck-confidence) — see
  `could_not_run.csv`.
