# ToxicityFilter_mfix — Validity Audit (Findings)

**Date:** 2026-06-10
**Scope:** Core pipeline + rescue pipeline + scratch/Leah/R (Archived_scripts excluded).
~16,300 non-archived Python LOC, ~60 files.
**Method:** Data→train→infer spine read in full; remainder pattern-scanned (joins, splits,
thresholds, label use, NaN handling, GPU/joblib). Every claim below cites `file:line`.

> **Bottom line:** the methodological spine is sound — homology-aware cluster-level
> train/test split, OOF threshold selection, test scored once, GPU isolated from sklearn.
> The issues below are real but mostly *wiring / consistency* defects, not broken science.
> Severity legend: 🔴 affects results/deployment · 🟠 affects fairness or artifacts ·
> 🟡 minor / cosmetic.

---

## 🔴 F1 — mfix0603 splits trained on the OLD (pre-MM-fix) embeddings

**Where:** [`00_cluster_and_split.py:19`](ToxNatFilterPipeline/00_cluster_and_split.py#L19),
[`orchestrate_seed_sensitivity.py:245-246`](ToxNatFilterPipeline/orchestrate_seed_sensitivity.py#L245-L246)

**What:** The MM-start-codon-corrected embedding file `df_original_mfix0603.csv` (built
2026-06-03 by `00_consolidate_data.py`, 34,942 rows) is **referenced by nothing** — grep
finds zero `.py`/`.sh` uses of that filename. The seed orchestrator calls the split step
**without `--input`**, so it falls back to the script default `INPUT_CSV =
df_original_20260501.csv` (the pre-fix embeddings).

**Evidence (per-seed split log):**
```
outputs_mfix0603/seed_5132030/logs/00_cluster_and_split.log
  Loading /stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_original_20260501.csv ...
```

**Consequence:** the entire point of the mfix run (re-embedding BindCraft with the
corrected `MM` start codon) did not propagate; every mfix0603 model was trained on stale
0501 embeddings.

**Fix (wiring only, no logic change):** point the split input at
`df_original_mfix0603.csv` — either change [`:19`](ToxNatFilterPipeline/00_cluster_and_split.py#L19)
or add `--input` to the orchestrator step-00 call. Then regenerate splits (the script's
`--force` guard refuses overwrite by design) and retrain all 5 seeds.

**Note:** a memory note (`mfix_input_bug_0604`) records this was "fixed + guard added."
The seed_5132030 log above predates or contradicts that — **reconcile before trusting any
mfix0603 model.** Confirm by grepping all five `00_cluster_and_split.log` files for which
`df_original_*` they loaded.

---

## 🟠 F2 — XGBoost trains without class-imbalance correction (and a comment that lies)

**Where:** [`01_train_toxfilter.py:495`](ToxNatFilterPipeline/01_train_toxfilter.py#L495)
(Stage 1), [`:571-585`](ToxNatFilterPipeline/01_train_toxfilter.py#L571-L585) (Stage 2)

**What:** XGBoost is hardcoded `scale_pos_weight=1` (no minority up-weighting) with the
comment *"class imbalance handled via scale_pos_weight below."* There is no "below" —
`scale_pos_weight` occurs exactly once in the 1,164-line file, it is not in the param grid,
and Stage 2 omits it entirely (also defaults to 1). Meanwhile **all four other families use
`class_weight="balanced"`** (LR :463, SVM :473, RF :482, repeated in Stage 2).

**Consequence:** the 5-family bake-off is not apples-to-apples. Balanced weight would be
`scale_pos_weight ≈ n_nontoxic/n_toxic` — ≈ **2.3** (BC head: 4727/2032) and ≈ **11.9**
(meta head: 26001/2182). XGBoost competes with a minority-class handicap. Selection is by
Average Precision (rank-based, threshold-free), so the effect is *XGBoost looks weaker than
it is*, not a corrupted threshold.
- If XGBoost never reaches Stage-1 top-2 → inert (lost a handicapped fight).
- If XGBoost was deployed → it shipped without the weighting the others got.

**Check:** grep `cv_results_bc.csv` / `cv_results_meta.csv` for "XGBoost" as a stage winner
to learn which case applies.

**Fix:** either set `scale_pos_weight` to the balanced ratio (or add it to the grid), or, if
XGBoost is intentionally excluded from serious contention, delete the misleading comment.

---

## 🟠 F3 — SVM-winner Platt recalibration leaves stale artifacts in the wrong score space

**Where:** plotting + sentinel scoring at
[`01_train_toxfilter.py:838-1016`](ToxNatFilterPipeline/01_train_toxfilter.py#L838-L1016);
Platt block at [`:1018-1089`](ToxNatFilterPipeline/01_train_toxfilter.py#L1018-L1089);
deployed pipeline swapped at [`:1042`](ToxNatFilterPipeline/01_train_toxfilter.py#L1042)

**What:** For SVM winners, PR/ROC curves and the sentinel score/prediction CSVs are written
**before** Platt recalibration runs. The Platt block replaces `oof_scores`, `scores_test`,
and `pipeline_final` with calibrated probabilities and re-sweeps thresholds — but it **never
recomputes the sentinel scores/predictions**, and the PR-curve annotation points were
already plotted. So the deployed bundle uses Platt probabilities while the saved sentinel
CSVs and PR annotations are in `decision_function` space.

**Consequence:** AUROC / AP are unaffected (Platt is monotonic, so rankings are identical).
But the **sentinel prediction artifacts and the PR target-point annotations are in a
different score space than the deployed threshold.** The representative seed is an SVM, so
this hits the figures/sentinel outputs you'd actually show.

**Fix:** move the sentinel scoring + PR/ROC plotting to *after* the Platt block, or recompute
sentinel scores with `pipeline_final` once it's finalized.

---

## 🟡 F4 — Two `find_and_translate` with different ORF semantics

**Where:** [`00_consolidate_data.py:57`](ToxNatFilterPipeline/00_consolidate_data.py#L57)
(translate strictly from position 0) vs.
[`embed_sequences.py:94-107`](ToxNatFilterPipeline/embed_sequences.py#L94-L107)
(searches for the first internal `ATG`).

**What:** Same function name, different logic. The training-data path uses the position-0
version and embeds pre-translated protein with `--prepend-m never`, so the **main pipeline is
unaffected.** But the `dna_fasta` input path in `embed_sequences.py` would translate a raw
DNA construct differently (could pick an internal ATG, shifting frame) than the data the
models were trained on.

**Consequence:** any ad-hoc DNA-FASTA embedding for inference can silently diverge from
training-data translation semantics.

**Fix:** make the two consistent, or rename/document the `embed_sequences.py` one as
"internal-ATG search, ad-hoc use only — not the training translation."

---

## 🟡 F5 — MLP early-stopping validation split is not group-aware

**Where:** [`01_train_toxfilter.py:514`](ToxNatFilterPipeline/01_train_toxfilter.py#L514),
[`:590`](ToxNatFilterPipeline/01_train_toxfilter.py#L590)

**What:** MLP uses `early_stopping=True, validation_fraction=0.1`. That internal validation
split is a random 10% of each CV training fold, **not** grouped by `cluster_rep`, so
same-cluster (homologous) sequences can land on both sides of it.

**Consequence:** mild within-fold optimism for the MLP family only; does not touch the
held-out test or the cluster-level outer split.

**Fix:** if MLP is a serious contender, disable internal early-stopping and rely on the outer
grouped CV, or pass a grouped validation set.

---

## 🟡 F6 — Minor / lower-confidence notes

- **NatFilter bc-vs-meta AUROC uses raw `P(bindcraft)`** without renormalizing over
  {bc, meta} ([`02_train_natfilter.py:334`](ToxNatFilterPipeline/02_train_natfilter.py#L334)).
  Uniref probability mass suppresses the score; a renormalized `P(bc)/(P(bc)+P(meta))` would
  be a cleaner binary discriminator. Low impact (ranking metric).
- **OOF folds reuse the selection CV seed/folds** ([`:312`](ToxNatFilterPipeline/01_train_toxfilter.py#L312)
  vs [`:605`](ToxNatFilterPipeline/01_train_toxfilter.py#L605)) — thresholds are set on the
  same folds that selected the model. Standard practice, mild optimism; the held-out test is
  the honest check.
- **`Leah_classifier` uses plain `StratifiedKFold`** inside GridSearch
  ([`leah_toxfilter_pipeline.py:70,232`](Leah_classifier/leah_toxfilter_pipeline.py#L70))
  rather than a grouped CV. Acceptable for an exploratory tier, but its internal CV scores
  are not homology-safe the way the main pipeline's are.

---

## Verify-by-running (could not confirm statically)

1. Whether the deployed precision-target threshold actually achieves its target precision on
   the held-out test — inspect `thresholds_summary_*.csv`.
2. Whether XGBoost ever wins selection (decides whether F2 is live or inert) — inspect
   `cv_results_bc.csv` / `cv_results_meta.csv`.
3. The exact `df_original_*` loaded by **all five** seed splits (F1) — grep every
   `00_cluster_and_split.log`, not just seed_5132030.
