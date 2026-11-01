# Which sequence properties track the NatFilter's naturalness call?

Exploratory. Splits the three generated cohorts — bindcraft, boltzgen, rfdiffusion3 — into
designs the NatFilter calls natural (predicted metagenomic or uniref) versus bindcraft-like,
then ranks the `_metrics_lib` physicochemical metrics by how far apart the two groups sit.

```bash
cd paper/PropertyAnalysis/natpred_contrast
python 01_build_metrics.py      # ~1 min, writes natpred_metrics.csv
python 02_compare_groups.py     # ~8 min, writes the three result tables
python 03_plot_distributions.py # density panel; --rule canonical, --rank-by d
```

The two effect sizes rank the 47 metrics almost identically (Spearman 0.97) and disagree
only where a metric is skewed or zero-inflated, which `cohens_d` overstates and `separation`
does not. All three write to `paper/PropertyAnalysis/outputs_natpred_contrast/`. CPU only; no model is loaded
and no embedding is read, because the per-seed NatFilter calls already exist on disk.

## Inputs

`ToxSynFilterPipeline/outputs/untested_{BindCraft,BoltzGen,RFdiffusion3}/predictions_per_seed.csv`,
produced by `inference/05_predict_general_DF_inference_multiseed.py`. Each row carries a
design's sequence plus, for all five seeds, the predicted naturalness class and P(bindcraft).
Design targets come from the `*_joint.csv` metadata beside the embeddings in `ToxFilter_data`.

## The two groups, and the two rules

A design joins a group only if all five seeds agree; the rest are set aside as `ambiguous`,
so a borderline call cannot land in either group.

| rule | a seed calls a design natural when |
|---|---|
| `stringent` | the estimator's own `predict()` is not bindcraft |
| `canonical` | that, **or** P(bindcraft) ≤ 0.80 |

`canonical` is the shipped operating point — the 0.2 ratio override of
`toxsynfilter.apply_nat_ratio`, rewritten as a ceiling on P(bindcraft), which is equivalent
because the three class probabilities sum to 1. Relaxing can only add designs to the natural
group, and `01_build_metrics.py` asserts that it does.

## Outputs

- **`top_metrics.csv`** — the answer. One row per rule × metric for the pooled contrast,
  ranked by `separation`.
- **`assoc_natpred.csv`** — every rule × scope × metric comparison.
- **`composition_gain.csv`** — the control described below.

Columns worth knowing:

| column | meaning |
|---|---|
| `auroc` | above 0.5 means the metric runs higher in the natural group |
| `separation` | `abs(auroc - 0.5) * 2`, rank-based, unaffected by skew |
| `cohens_d`, `abs_d` | standardised mean difference; `--rank-by d` orders the panels by it |
| `auroc_lo`, `auroc_hi`, `auroc_excludes_half` | interval from resampling design targets |
| `auroc_length_adjusted` | the same separation after removing sequence length from both sides |
| `mw_p`, `p_fdr`, `significant` | Mann-Whitney, Benjamini-Hochberg corrected across the metrics tested in that rule and scope |
| `n_families` | targets behind the comparison, i.e. how much independent evidence there is |
| `n_cohorts_holding` | of the three cohorts, how many show the effect on their own |

## How to read the result

Three things will mislead a reader who takes the pooled ranking at face value.

**Cohort is confounded with the call.** The three generators are predicted natural at very
different rates, so a metric that merely separates boltzgen from bindcraft will rank highly
pooled. `n_cohorts_holding` is the check: a metric is only a naturalness correlate if it
holds inside single cohorts.

**Most of these metrics are composition.** Once a sequence's residue counts are fixed, so
are gravy, aromaticity, entropy, the aliphatic index, net charge and the grouped ratios.
`composition_gain.csv` reports held-out AUROC for length alone, composition, the
order-dependent metrics alone, and the full set, with folds split by target. Read
`gain_over_composition` before claiming a property matters beyond what the design is made of.

**Length drives a lot**, and `seq_length` is both a metric and the covariate. Compare
`auroc` against `auroc_length_adjusted`; for `seq_length` itself the adjusted value is
meaningless by construction.

Finally, this measures a correlate of the **model's call**, not of naturalness or toxicity.
These designs were never tested, so no NGS label exists for any of them.
