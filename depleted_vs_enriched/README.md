# Depleted vs. enriched — a ToxFilter probe

**Self-contained probe directory.** Everything this experiment produced lives here, so it
can be archived whole:

```bash
tar czf depleted_vs_enriched.tar.gz depleted_vs_enriched/
```

Nothing outside this directory was added or modified. `ToxNatFilterPipeline/` is used
strictly read-only — the shipped trainer is invoked in place, unpatched.

---

## The question

The shipped BindCraft ToxFilter head is binary, with `label=1` iff
`padj < 0.05 AND log2FC < -1.0`. Its `label=0` class merges two different biological
outcomes: significantly *enriched* designs and *not significant* designs.

This probe deletes the not-significant middle and asks the classifier to separate the two
significant tails instead:

| class | rule | label |
|---|---|---|
| depleted | `padj < 0.05` and `log2FC < -1.0` | **1** (positive) |
| enriched | `padj < 0.05` and `log2FC > +1.0` | **0** |
| not significant | everything else | *dropped* |

Depleted stays the positive class deliberately, so every precision/recall/threshold
semantic baked into `01_train_toxfilter.py` carries over unchanged.

> **Reading the training log:** the shipped trainer prints the two classes as
> `nontoxic / toxic`. In this run those words mean **enriched / depleted** — the label
> column was repurposed, the script's vocabulary was not.

## What was and wasn't redone

- **Redone:** the label definition, and the train/test split (fresh, at the cluster level,
  on the filtered set).
- **Reused as-is:** the ESMC embeddings and the MMseqs2 `cluster_rep` assignments, both
  lifted from `splits_mfix0611_seed5132030/`. No re-embedding, no MMseqs2 rerun.
- **Preserved:** the sentinel cluster holdout, and the guarantee that no homology cluster
  straddles the train/test boundary.

## Split

Source: all 6,759 BindCraft rows from the canonical seed-5132030 split set (Train + Test +
sentinel), i.e. every design that survived the `baseMean >= 5` filter in
`00_consolidate_data.py`. DESeq2 stats rejoined on `ID` from
`data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv` — 6,759/6,759, zero nulls.

| | rows |
|---|---|
| depleted | 2,032 |
| enriched | 1,395 |
| not significant (dropped) | 3,332 |

After filtering, a fresh 80/20 cluster-level split stratified on the new label
(`random_state=5132030`):

| split | rows | clusters | depleted | enriched | frac depleted |
|---|---|---|---|---|---|
| train | 2,730 | 2,012 | 1,605 | 1,125 | 0.588 |
| test | 695 | 504 | 425 | 270 | 0.612 |
| sentinel | 2 | 2 | 2 | 0 | 1.000 |

Only 2 of the 8 sentinel designs are significant, and both are depleted, so the sentinel
arm carries no information in this run. It is kept solely so the sentinel clusters remain
excluded from training.

`build_splits.py` enforces three gates and aborts on any of them:

1. Every BindCraft row joins the DESeq2 table (no null `padj`).
2. `sig_class == "depleted"` reproduces the shipped `label == 1` **exactly** — if the
   DESeq2 CSV ever drifts from the one the canonical splits were built on, nothing
   downstream is interpretable.
3. No `cluster_rep` appears in both train and test, and no sentinel cluster leaks.

The output is byte-reproducible: two consecutive runs give identical CSVs (verified by
md5). Getting there needed two ordering fixes, both worth knowing about if you adapt this
script:

- `pl.col(...).mode().first()` breaks ties in arbitrary order, so clusters holding one
  depleted and one enriched sequence flipped their stratification class run to run. Fixed
  with `.mode().sort().first()`.
- polars `.unique()` does not preserve row order. Row order is **not** cosmetic here —
  `StratifiedGroupKFold` assigns folds by position, so a reshuffled frame silently changes
  the OOF scores. Fixed with `maintain_order=True` plus an explicit `.sort("ID")`.

## Reproduce

```bash
cd depleted_vs_enriched
../.venv/bin/python build_splits.py     # writes splits/  (~45 MB, gitignored)
./run_training.sh                       # writes results/ and models/
```

`run_training.sh` invokes the unmodified shipped trainer:

```
ToxNatFilterPipeline/train/01_train_toxfilter.py \
  --head bc --splits-dir ./splits --output-dir ./results --models-dir ./models \
  --seed 5132030 --refit-metric ap --n-jobs 32
```

`--refit-metric ap` and the default PCA grid match the shipped BC head, so the two setups
stay comparable on everything except the label definition and the split.

## Layout

```
build_splits.py            filter to the significant tails, relabel, fresh cluster split
run_training.sh            the exact trainer invocation
splits/                    generated split CSVs          (gitignored, ~45 MB)
results/                   trainer outputs: PR/ROC, confusion matrices, CV tables,
                           precision-target threshold sweep    (tracked, ~200 KB)
models/                    the .pkl bundle               (gitignored)
train.log                  full stdout of the training run
                           (gitignored by the ROOT .gitignore's pre-existing `*.log`)
```

Everything gitignored still sits on disk, so the `tar` above captures the complete
experiment even though git holds only the code, the README and the small result tables.

## Results

Run completed 2026-08-16. Winner: **linear SVM, `C=100`, PCA=300**, selected on AP across
the combined Stage 1+2 grid, then Platt-recalibrated (the shipped trainer does this
automatically for SVM winners and re-sweeps the precision targets on the calibrated OOF —
so the thresholds in `thresholds_summary_bc.csv` are on the probability scale, while the
`thr=` values in `train.log` are the pre-Platt decision-function margins).

Stage-1 families were tightly bunched (CV AP): MLP 0.877, SVM 0.874, LogReg 0.870,
XGBoost 0.860, RF 0.855. Selected model CV AP **0.880 ± 0.013**.

| | OOF (train) | Test |
|---|---|---|
| n | 2,730 | 695 |
| positive (depleted) base rate | 0.588 | 0.612 |
| **AP** | 0.880 | **0.912** |
| **AUROC** | 0.843 | **0.860** |

Operating points on test (thresholds picked on OOF):

| precision target | precision | recall | MCC | n predicted |
|---|---|---|---|---|
| 0.70 | 0.712 | 0.946 | 0.428 | 565 |
| 0.75 | 0.761 | 0.892 | 0.488 | 498 |
| 0.80 | 0.809 | 0.807 | 0.507 | 424 |
| **0.85** | 0.870 | 0.741 | **0.553** | 362 |
| 0.90 | 0.937 | 0.595 | 0.532 | 270 |
| 0.95 | 0.974 | 0.353 | 0.397 | 154 |

Targets of 0.55 and below are degenerate: the base rate (0.588 OOF) already exceeds them,
so the sweep returns the minimum threshold, predicts everything positive, and MCC is 0.
The sweep is only meaningful from 0.60 up. Best MCC is at the 0.85 target.

### Versus the shipped BC head

Both trained on seed 5132030. Shipped numbers read from
`ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_01_AP_BC_Training_OOF/OOF_CV/`.

| | shipped (depleted vs. rest) | this probe (depleted vs. enriched) |
|---|---|---|
| test n | 1,344 | 695 |
| positive base rate | 0.292 | 0.612 |
| test AP | 0.546 | 0.912 |
| **AP lift over base rate** | **1.87×** | **1.49×** |
| **test AUROC** | **0.729** | **0.860** |
| @P75: precision / recall / MCC | 0.786 / 0.084 / 0.195 | 0.761 / 0.892 / 0.488 |

**How to read this.** The AP jump from 0.546 to 0.912 is mostly the base rate — positives
went from 29% to 61% of the test set, and AP has a base-rate floor. Measured as lift over
its own baseline, this task is actually *worse* than the shipped one (1.49× vs 1.87×).

**AUROC is the honest comparison**, since it is invariant to class balance: **0.729 →
0.860**. That is a real gain in ranking ability. Dropping the not-significant middle makes
the two classes genuinely easier to separate — which is the expected result, because the ns
rows are the ambiguous ones and the shipped head is forced to rank them.

The recall difference at matched precision is the most striking part: at a 75% precision
target the shipped head recovers 8.4% of depleted designs, this one recovers 89.2%. That
gap is again mostly the base rate — hitting 75% precision is nearly free when 61% of the
set is already positive — but not entirely, given the AUROC gain.

**Independent cross-check:** the prior `explore/3class-deseq2-bc` probe measured the
depleted-vs-enriched contrast at AUROC 0.857 as a diagnostic on a 3-class model with a
different split. This standalone classifier lands at 0.860. Two different routes to the
same number is decent evidence the effect is real and not a split artefact.

### Sentinel

Only 2 of the 8 sentinel designs are significant, both depleted. Both score high
(T08A0153 = 0.80, T08A0444 = 0.89, calibrated probability), i.e. both would be called
depleted at every operating point up to the 0.75 target. With n=2 and no negatives this is
anecdote, not evidence.

## Caveats — read before quoting any number from this run

1. **Not comparable to the shipped head.** The split was redone, so this test set is not
   the canonical BC test set. Comparisons are only valid against a model trained on *this*
   split.

2. **The base rate flatters it.** Positives are 61% of this test set versus 29% for the
   shipped task, and AP has a base-rate floor — which is exactly why the AP went 0.546 →
   0.912 while the *lift* over baseline went 1.87× → 1.49×. Quote the AUROC (0.729 → 0.860)
   if you want a comparison that survives the class-balance difference.

3. **`baseMean` is a collider on the enriched side.** Median `baseMean`: enriched 239,
   depleted 28, not-significant 35. Enrichment mechanically inflates read depth, so a
   depleted-vs-enriched model can score well by learning "abundant sequence" rather than
   burden biology. Prior work on branch `explore/3class-deseq2-bc` found this contrast
   largely survives a depth control (AUROC 0.857 → 0.844 restricted to a matched `baseMean`
   band), unlike enriched-vs-not-significant (0.790 → 0.667) — but that was measured on a
   3-class probe, **not on this model.** No depth diagnostic was run here, by choice. Until
   one is, treat the headline number as an upper bound on the biological signal.

4. **This is not the deployment task.** The shipped filter must score *every* design,
   including the ~49% that land in the not-significant middle. A model trained only on the
   tails has never seen that middle and gives no guidance on how it would rank it.

5. **Single seed.** Seed 5132030 only. Seed effects in `mfix0611` are not negligible — the
   winning model *family* itself changes across the 5 canonical seeds — so treat one seed
   as a direction, not an estimate.

## Related prior work

Branch `explore/3class-deseq2-bc` (commits `6d5bf26`, `4421dd5`; unpushed) ran a 3-class
ns/depleted/enriched probe on the same head and concluded the 3-class framing did not
improve depleted detection. Its `aux_3class_deseq2_bc_FINDINGS.md` is the source of the
depth-confound numbers quoted above. That probe measured depleted-vs-enriched only as a
diagnostic contrast on 675 test rows; this directory trains it as a standalone classifier
with its own split.
