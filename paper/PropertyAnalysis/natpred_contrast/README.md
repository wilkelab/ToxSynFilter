# Which sequence properties track NatFilter's naturalness call?

**Draws the supplemental density panel `natpred_distributions_canonical_byd`.** Splits the
three untested generated cohorts — bindcraft, boltzgen, rfdiffusion3 — into designs NatFilter
calls natural (predicted metagenomic or uniref) versus bindcraft-like, then ranks the
`_metrics_lib` physicochemical metrics by how far apart the two groups sit. CPU only.

The two tables the panel reads are tracked under `paper/data/figure_inputs/natpred_contrast/`,
so `bash paper/tools/render_all_figures.sh --run natpred` redraws it from a bare clone. The
chain below rebuilds those tables; its own inputs and `outputs_natpred_contrast/` are
gitignored, so on a fresh clone the stage-05 command is a prerequisite, not a re-run.

Run from the repo root, with the environment of the [root README](../../../README.md). The
`*_joint.csv` target metadata beside those embeddings is read as `JOINT_UNTESTED`.

```bash
for c in BindCraft BoltzGen RFdiffusion3; do
  python ToxSynFilterPipeline/inference/05_predict_general_DF_inference_multiseed.py \
    --embeddings "$TOXFILTER_DATA_ROOT/joint_untested_csvs_BC_BG_RF3/${c,,}_joint_embeddings.csv" \
    --output-dir "ToxSynFilterPipeline/outputs/untested_$c" --id-col design_id --nat-threshold 0
done
python paper/PropertyAnalysis/natpred_contrast/01_build_metrics.py
python paper/PropertyAnalysis/natpred_contrast/02_compare_groups.py   # minutes
python paper/PropertyAnalysis/natpred_contrast/03_plot_distributions.py --rule canonical --rank-by d
```

**`--nat-threshold 0` is required.** `01_build_metrics.py` reads `pred_nat__<seed>` as each
seed's own `predict()` call and rebuilds the relaxed rule itself from `bc_nat_prob__<seed>`;
at stage 05's default the override is already baked in, so `stringent` below collapses into
`canonical` and the two-rule contrast compares a rule with itself. A design joins a group only when all five seeds
agree; the rest are set aside as `ambiguous`.

| rule | a seed calls a design natural when |
|---|---|
| `stringent` | the estimator's own `predict()` is not bindcraft |
| `canonical` | that, **or** P(bindcraft) ≤ 0.80 — the shipped operating point |

`03_plot_distributions.py` defaults to `--rule stringent` and `--rank-by separation`;
`--rule canonical --rank-by d` is the pair that produced the shipped panel, and the rank
choice selects which six metrics are drawn as well as the `_byd` output name. Both effect
sizes are reported because they disagree exactly where a metric is skewed or zero-inflated.

In `paper/PropertyAnalysis/outputs_natpred_contrast/`: `top_metrics.csv` is the headline, one
row per rule × metric pooled and ranked by `separation`; `assoc_natpred.csv` adds the
per-cohort scopes; `composition_gain.csv` is the composition
control: one row per feature set — length alone, composition, the order-dependent metrics
alone, the two combined, and the full set — carrying `gain_over_composition`, its held-out
AUROC above the length-plus-composition baseline. Intervals and cross-validation folds
resample families — cohort plus target — not designs, because designs sharing a target are
near-identical relatives, and `p_fdr` is Benjamini-Hochberg corrected within each rule and
scope.

| column | meaning |
|---|---|
| `auroc` | above 0.5 means the metric runs higher in the natural group |
| `separation` | `abs(auroc - 0.5) * 2`, rank-based, unaffected by skew |
| `auroc_length_adjusted` | partial Spearman with length residualised out of both sides, rescaled onto the AUROC scale |
| `n_cohorts_holding` | of the three cohorts, how many hold it alone: AUROC interval clear of 0.5 **and** FDR-significant |

- Cohort is confounded with the call: the generators are predicted natural at very different
  rates, so a metric is only a naturalness correlate if `n_cohorts_holding` backs it.
- Most of these metrics are composition. Read `gain_over_composition` before claiming a
  property matters beyond what the design is made of.
- Length drives a lot, and `seq_length` is both a metric and the covariate, so for `seq_length`
  itself `auroc_length_adjusted` is meaningless by construction.
- This is a correlate of the **model's call**, not of naturalness or toxicity. These designs
  were never tested, so no NGS label exists for any of them.
