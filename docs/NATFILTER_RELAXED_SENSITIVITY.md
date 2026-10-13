# NatFilter: what changes under the relaxed (ratio-0.2) rule

**Question asked.** A reviewer raised that the naturalness filter rejects too many designs. This
quantifies, for every figure-relevant dataset, what changes if the relaxed Option-B ratio-0.2 rule
(the rule behind Fig 3e) is applied everywhere instead of the plain per-seed base rule — and whether
the wet-lab sequences already tested would still have been selected.

**Produced by** `tools/natfilter_rule_sensitivity.py` → `ToxNatFilterPipeline/outputs_natfilter_rule_sensitivity/`.
Nothing shipped was modified: no figure, no `outputs_03_*` tree, no tracked table, no producer script.

---

## 1. Headline answers

1. **Relaxing cannot un-select anything.** The override is monotone by construction, so every
   sequence that passes naturalness today still passes under the relaxed rule.
2. **Every already-tested monoculture sequence remains justified.** 0 of 16 change their selection
   gate. The two model-selected clones were picked from the relaxed tree in the first place.
3. **The relaxed rule does not resolve the reviewer's concern.** It roughly doubles the BindCraft
   naturalness pass rate, but the absolute rate is still ~1–3%. BindCraft designs do not look
   natural to NatFilter under *either* rule. The knob is not the lever.
4. **The rescue stage-2 gate is where relaxing actually bites** — +6 to +10 percentage points more
   MPNN variants clear the 5/5-natural gate. But the AF2 stage cannot be recomputed (§6).

---

## 2. Why nothing can be un-selected (the monotonicity argument)

`ToxNatFilterPipeline/inference/03_combined_inference.py:201-203`:

```python
def apply_ratio_threshold(proba, base_pred, threshold):
    ratio = proba[:, META_IDX] / (proba[:, META_IDX] + proba[:, BC_IDX] + 1e-12)
    return np.where((base_pred == BC_IDX) & (ratio >= threshold), META_IDX, base_pred)
```

Only rows whose base prediction is `bindcraft` can change, and they can only become
`metagenomic`. Since `natfilter_pass == (pred_nat != bindcraft)`, the pass flag can only move
`False → True`. The relaxed natural set is a strict **superset** of the base natural set.

Consequence: a selection step that uses naturalness as an **inclusion** ("keep if natural") can only
gain members. Only an **exclusion**-polarity step ("keep if bindcraft-looking") can lose members.
The repo contains exactly one exclusion-polarity use — see §4.

This is asserted, not assumed: `_selfcheck()` in the tool verifies monotonicity against a
deliberately *independent* base-prediction vector, so the property does not depend on the base and
the ratio agreeing.

---

## 3. Measured effect, every figure-relevant dataset

All five seeds (5132026–5132030), scored off cached 960-d ESMC embeddings. "base" = the rule
currently shipped for that dataset; "relaxed" = ratio ≥ 0.2 override. Per-ID columns use each
dataset's own seed-unanimity gate.

| Dataset (rows) | feeds | natural, base | natural, relaxed | IDs whose gate moves |
|---|---|---|---|---|
| held-out test split (17,075, seed 5132026) | Fig 3d, Fig 3e | 15,654 (91.68%) | 15,700 (91.95%) | 46 |
| GSAF BindCraft library (6,751) | Fig 6 rescue parents | 34 (0.50%) | 69 (1.02%) | 76 |
| untested BindCraft (3,008) | Fig 4c, Fig 4d, order list | 41 (1.36%) | 82 (2.73%) | 78 |
| untested BoltzGen (3,995) | Fig 4c, Fig 4d, order list | 381 (9.54%) | 503 (12.59%) | 214 |
| untested RFdiffusion3 (2,418) | Fig 4c, order list | 202 (8.35%) | 299 (12.37%) | 203 |
| CAR-T / Leah, mpnn arm (9,156) | Fig 5e, supp enrichment | 4,502 (49.17%) | 4,999 (54.60%) | 802 |
| CAR-T / Leah, no-mpnn control (2,844) | supp controls | 2,808 (98.73%) | 2,818 (99.09%) | 12 |
| rescue T10 combined (14,002) | Fig 6b, Fig 6c | 8,429 (60.20%) | 9,234 (65.95%) | 1,229 |
| rescue T01A1011 (15,003) | Fig 6b, Fig 6c | 5,875 (39.16%) | 7,372 (49.14%) | 2,528 |
| rescue run-1 (10,002) | Fig 6b, Fig 6c | 3,600 (36.00%) | 4,633 (46.32%) | 1,863 |
| rescue T100 no-fix control (2,002) | Fig 6b | 1,998 (99.80%) | 1,999 (99.85%) | 2 |

Per-seed detail: `summary_per_seed.csv`. Per-ID detail: `<dataset>_per_id.csv.gz`.

**Reading this for the reviewer.** The filter is near-saturated on natural sequences (test split
91.7% → 92.0%, no meaningful change) and brutally strict on designed ones under both rules
(BindCraft 0.5% → 1.0%). Relaxing roughly doubles a ~1% rate. The reviewer's concern is real but
the ratio threshold does not address it; what the filter buys is the toxicity enrichment in Fig 3e
(29.74% base rate → 23.97% among double-pass, p = 0.031), which is *already* measured on the
relaxed rule.

---

## 4. Wet-lab sequences: would they still have been selected?

**Verdict: yes, all of them. 0 of 16 monoculture IDs change their selection gate.**

| Block | n | Selected by | Naturalness used? | Exposed? |
|---|---|---|---|---|
| `model_TP` (T06A1103), `model_TN` (T02A0195) | 2 | `collate_seed_predictions.py:21` → `outputs_03_thresh_p75` | **already the relaxed tree** | No |
| `rescue_parent` (T01A1470) | 1 | `06_filter_unanimous_toxic_bindcraft.py:206-208` | yes, **exclusion polarity** | theoretically — resolved below |
| `rescue_parent` (T01A1011) | 1 | hand-added from a separate run | absent from `removed_unanimous_toxic.csv` | No |
| `functional_sentinel`, `toxic_sibling` | 6 | `sentinel_ids.csv:2-5`, cluster-withheld at `00_cluster_and_split.py:289-296` | never scored by any model | No |
| `extreme_depleter`/`extreme_enriched`/`bought_*`/`discard` | 6 | NGS `log2FC` / `padj` only | no | No |

**The one exposure, resolved.** `06_filter_unanimous_toxic_bindcraft.py:206-208` is the repo's only
exclusion-polarity use of naturalness:

```python
unanimous_nat_bindcraft = (df_meta[nat_cols] == True).all(axis=1)
removed = unanimous_toxic & actually_toxic & unanimous_nat_bindcraft
```

Relaxing makes `unanimous_nat_bindcraft` False for any design that flips, dropping it from
`removed_unanimous_toxic.csv` — the parent pool of `02_select_parent_designs.py`. Across the
6,751-design library, relaxing shrinks that unanimous-bindcraft pool from **6,697 to 6,641** (56
designs leave).

**T01A1470 is not among the 56.** Its `max_ratio` across all five seeds is **0.0082**, versus the
0.2 threshold — a **24× margin**. `n_natpass` is 0 under both rules.

Margins for the other scored picks (max over 5 seeds; threshold is 0.2):

| ID | role | max ratio | gate moves? |
|---|---|---|---|
| T01A1011 | rescue_parent | 0.1096 | no |
| T01A1470 | rescue_parent | 0.0082 | no |
| T04A0962 | extreme_enriched | 0.0028 | no |
| T02A0195 | model_TN | 0.00033 | no |
| T06A0377 | extreme_depleter | 0.00031 | no |
| T02A1985 | bought_toxic | 0.00011 | no |
| T04A0949 | bought_nontoxic | 0.0000087 | no |
| T06A1103 | model_TP | 0.0000032 | no |
| T08A0122 | bought_toxic | 0.0000016 | no |
| T05A1201 | discard | 0.0000014 | no |

The remaining 6 panel IDs (T08A0152/0153/0444/0445/0263, T03A0593) live in
`splits_mfix0611_seed<S>/sentinel.csv` and were never scored by any model, so no rule can reselect
them.

**Other wet-lab panels checked** (`WATCHLIST_wetlab_ids.csv`, 56 unique IDs):

- `untested_design_panel.csv` (30 IDs, Fig 4e) — **0 gate changes.**
- `meta_order_panel.csv` (6 scored) — **0 gate changes.**
- `leah_panel_v2.csv` (10 IDs, Fig 5d) — **3 gate changes**, all *gaining* natural status
  (IDs 2685, 7484, 8787; `n_natpass` 0→4, 0→5, 3→5). Nothing lost. Whether this matters depends on
  whether that panel's selection used naturalness at all — the recorded basis is CAR-T read counts,
  which would make it immune; **not yet verified from source.**

---

## 5. Panel-by-panel: what would move

| Panel | current rule | under relaxed |
|---|---|---|
| **Fig 3e** funnel | already ratio-0.2 (`panel_toxicity_funnel_5seed.py:50`) | **no change** — this is the reference panel |
| **Fig 3d** NatFilter CM | hardcoded literals at `render_confusion_matrices.py:241`, which *are* the ratio-0.2 matrix | **no change** |
| Fig 3c ToxFilter CM | no naturalness decision | no change |
| **Fig 4c** NatFilter CM on generated | plain base (`eval_natfilter_3class_on_generated.py:117`) | moves — BindCraft 1.36%→2.73% natural, BoltzGen 9.54%→12.59%, RFd3 8.35%→12.37% |
| **Fig 4d** BoltzGen score dist | reads 05's output (base rule) | moves indirectly via 05 |
| **Fig 5e** CAR-T recovery | plain base (`04b_predict_leah_double_filter.py:128`) | moves — 49.17%→54.60% natural on the mpnn arm |
| **Fig 6 parents** | plain base (`06_filter:174`) | parent pool 6,697→6,641; neither Fig 6 parent affected |
| **Fig 6b/6c** rescue | plain base (`04_predict_doublefilter_from_fasta.py:115`) | largest mover: +6 to +10 pp through the 5/5-natural gate |
| order list / untested panels | plain base (`05_predict_general_DF_inference_multiseed.py:178`) | unanimity counts roughly double for BindCraft |
| supp seed-sensitivity table | already ratio-0.2 (`aux_seed_sensitivity_report.py:64`) | no change |
| supp 5-class NatFilter CM | different model (`02_train_natfilter_5class.py`) | out of scope — the 3-class ratio rule does not apply |

---

## 6. Limitations — read before quoting any of this

1. ~~**Fig 6c's `Tox+Nat+AF2` bar cannot be relaxed.**~~ **RESOLVED 2026-10-13 — see §8.** The
   missing AF2 revalidations were run. All 7,175 relaxed stage-2 variants now carry an AF2 verdict
   (coverage gap: 0).
2. **The pipeline uses a mixed basis, and this tool reproduces it deliberately.**
   `03_combined_inference.py:353-354` takes the base class from `predict_class` → `clf.predict`,
   which for a multiclass `SVC` is one-vs-one decision-function voting, while the ratio comes from
   `predict_proba` (Platt-scaled). sklearn documents that these can disagree; measured here they
   disagree on **181–270 rows per seed** on the test splits. Using `proba.argmax(1)` as the base
   fails to reproduce the shipped trees (~1.2% of rows). This is self-consistent and invalidates
   nothing published, but base and ratio arguably should share one basis. **Not a bug fixed here.**
3. **No output file records which rule produced it.** Column names are identical under both rules
   and no artifact carries the threshold; only the directory name distinguishes them. Any re-scored
   run must go to a new directory. Relatedly, `05:221` and the `bundle_summary.csv` provenance rows
   report the bundle's pickled `0.15` as "threshold" even for runs that applied no override — that
   field is already wrong and stays wrong.
4. **Rescue run-1's embedding cache does not reproduce its stored predictions** (prior measurement:
   up to 1.9e-2 rel-L2 over all 10,002 rows; not re-measured here). All deltas in this document are
   therefore computed rule-vs-rule on one freshly scored matrix, never relaxed-now vs stored-base.
5. **Statistical significance was not recomputed** for the moved panels. The counts above are exact;
   whether Fig 4c/5e/6c cross a significance threshold under the relaxed rule is not addressed.
6. `outputs_02_natfilter_thresh_unused/` is a genuine **0.15** artifact, not the relaxed (0.2)
   output. Do not cite it.

---

## 7. Reproducing

```bash
.venv/bin/python tools/natfilter_rule_sensitivity.py --list
.venv/bin/python tools/natfilter_rule_sensitivity.py            # ~4 min, CPU only
```

CPU-only sklearn on cached embeddings — no GPU, no torch, no joblib fan-out. The run self-checks
the override's monotonicity, then verifies itself against both shipped trees for all five seeds;
`VERIFICATION_vs_shipped_trees.csv` must read `EXACT` for all 10 seed×tree combinations (85,316
rows) or the numbers are not trustworthy. Note `.venv` carries scikit-learn 1.9.0 while the bundles
were written under 1.8.0; the verification gate is what establishes that this combination
reproduces the shipped predictions exactly.

---

## 8. Fig 6c under the relaxed rule — AF2 stage completed 2026-10-13

The AF2 gap in §6 item 1 was closed by running BindCraft/AF2 revalidation on the variants the
relaxed rule admits but the base rule rejects.

**What was run.** 780 relaxed-only admits across the two Fig 6c parents. 230 already carried AF2
verdicts — the run-1 and T01A1011 runs used the historical 4/3/3 gate, which was more permissive
than today's 5/5, so they incidentally evaluated variants the current base rule rejects. The
remaining **550** were run on 2026-10-12/13: 8 staggered parts, 4 per A100 on hfogcomp04, 3 h
wall clock, all 8 parts complete, zero CUDA errors. Outputs in
`ToxFilter_data/bindcraft_rescue_relaxed_af2/`.

**Coverage after the run: complete.** All 7,175 relaxed stage-2 variants have an AF2 verdict; 0
missing. The base-rule funnel recomputed from the same pooled AF2 pool reproduces the shipped
Fig 6c numbers exactly, which validates the construction.

**The three bars** (mean % of generated variants across the two parents):

| T | ToxFilter | Tox+Nat base → relaxed | Tox+Nat+AF2 base → relaxed |
|---|---|---|---|
| 0.3 | 44.25 | 0.30 → 0.95 | 0.30 → **0.90** |
| 0.5 | 78.50 | 5.40 → 13.10 | 5.20 → **12.45** |
| 0.7 | 95.00 | 32.80 → 53.40 | 25.25 → **41.70** |
| 1.0 | 99.15 | 82.20 → 92.25 | 24.65 → **28.30** |
| 10 | 99.40 | 99.40 | 0 → 0 |
| 100 | 99.65 | 99.65 | 0 → 0 |

**The result that matters: the relaxed admits are not worse designs.** AF2 pass rate *conditional
on reaching stage 3* is essentially unchanged by the rule:

| T | base | relaxed |
|---|---|---|
| 0.5 | 96.3% | 95.0% |
| 0.7 | 77.0% | 78.1% |
| 1.0 | 30.0% | 30.7% |

So the stricter naturalness rule was discarding designs that AF2 would have accepted at the same
rate as the ones it kept. End-to-end rescue yield at T=0.7 rises **1.65×** (25.25% → 41.70% of
generated variants surviving all three stages), and at T=0.5 **2.4×**.

**Fig 6c's scientific claim is unchanged.** The T≈0.7 peak survives and the collapse to 0% at
T≥10 is identical — the relaxed rule raises the ceiling without moving the optimum.

**Rendering.** `09_plot_rescue_temperature_panels.py --panel bars --funnels <funnel csv>
--out-dir <dir>` — 09 already exposes both flags, so no script edit was needed. Panels at
`bindcraft_rescue_relaxed_af2/figure_{base,relaxed}/panel3_survival_bars.png`. The shipped
`figures/main/fig6c_rescue_survival.png` is untouched.

**Caveat for the manuscript.** The 780 added revalidations were run months after the originals.
Same parent Accepted PDBs, same `bindcraft_advanced_rescue.json`, same `default_filters.json`,
same `predict_initial_guess=True` template re-scoring — but not the same execution. The base-rule
reproduction being exact is the evidence that this did not shift the scoring.

---

## 9. Rescue candidate pool and the monoculture-tested variants (Tier-2 completed 2026-10-13)

Tier-2 (PyRosetta interface energetics + binder-alone AF2) was run on the 401 newly AF2-passing
relaxed admits: 8 parts, 4 per A100, ~20 min, zero CUDA errors.

**Headline: NatFilter is in tension with structural quality in the rescue setting.**

| | Tier-2 scored | pass_all_filters | rate |
|---|---|---|---|
| base-rule variants | 1,108 | 68 | **6.1%** |
| relaxed-added variants | 401 | 61 | **15.2%** |

Variants NatFilter rejects for looking BindCraft-like clear BindCraft's own Tier-2 structural
filters at **2.5x the rate** of the ones it keeps. Mechanistically sensible: looking "designed"
means retaining the parent's designed interface, which is what AF2/Tier-2 reward. (The 68 is a
consistency check — it equals the 48 + 20 shipped candidates exactly.)

**Final candidate pool: 68 -> 149 (2.2x).** Per (parent, temperature):

| parent | T | base | relaxed |
|---|---|---|---|
| T01A1011 | 0.3 | 1 | 4 |
| T01A1011 | 0.5 | 16 | 39 |
| T01A1011 | 0.7 | 29 | 53 |
| T01A1011 | 1.0 | 2 | 4 |
| T01A1470 | 0.5 | 3 | 12 |
| T01A1470 | 0.7 | 14 | 33 |
| T01A1470 | 1.0 | 3 | 4 |

**All 10 monoculture-tested rescue variants clear all three gates (double-filter, AF2, Tier-2)
under BOTH rules.** They are 5/5 natural under the strict rule already, so the monotone relaxation
cannot remove them. No experiment needs repeating.

**Would a re-run have picked differently?** On predicted host-fitness burden — the criterion the
order list records — the added candidates almost never beat the picks (0 of 3, 1 of 23, 0 of 24,
0 of 2, 0 of 2, 4 of 9, 2 of 19, 2 of 19, 3 of 19, 1 of 1). On `Average_i_pTM` several do, most
sharply **Rescue_1011_4 at T=0.5, where 19 of 23 added candidates score higher**; Rescue_1470_5 is
the other soft spot (its single added competitor beats it on both axes). The defensible claim is
"selected by temperature stratum, preferring low predicted burden and 58-70% parent identity",
not "these were the top-ranked".

**Separate bug found, fix independently of this question.** `Average_i_pTM` is populated for only
**40%** of rows in the run-1 tree's candidate files (`bindcraft_rescue_mfix/summary*/
rescue_candidates.csv`: 8/20 and 11/27), versus 100% in the T01A1011 tree. `08` sorts by that
column and pandas places NaN last with a stable sort, so **ranks 9-20 of the shipped T01A1470
candidate list are arbitrary input order, not a ranking**. The values exist elsewhere in the tree
(the five tested T01A1470 variants are 0.765-0.780); they were not propagated into the merged
table `08` consumes. Do not cite the `Rank` column of that file past row 8.
