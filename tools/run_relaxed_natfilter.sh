#!/usr/bin/env bash
# Regenerate every naturalness-rule-sensitive figure under the relaxed Option-B rule (0.2).
#
# CPU ONLY. No GPU, no re-embedding, no AF2. Every AF2 / Tier-2 verdict the relaxed rule
# needs already exists on disk (verified: 7,175 / 7,175 relaxed stage-2 variants carry an
# AF2 verdict, and all 1,667 AF2-passers carry a Tier-2 verdict).
#
# Nothing shipped is touched: every output lands in a `_natrelaxed` directory, because no
# artifact records which rule produced it -- the directory name is the only marker.
#
#   bash tools/run_relaxed_natfilter.sh            # dry run: print what would happen
#   bash tools/run_relaxed_natfilter.sh --run      # actually run
#
# Afterwards, `git status` should show NO modified tracked files.
set -euo pipefail

THRESH=0.2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
DATA="${TOXFILTER_DATA:-/stor/home/dhc837/ToxFilter_data}"
RUN=0
[[ "${1:-}" == "--run" ]] && RUN=1

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS

say() { printf '\n=== %s\n' "$*"; }
run() {
  if [[ $RUN -eq 1 ]]; then echo "+ $*"; "$@"
  else echo "  [dry-run] $*"; fi
}

say "NatFilter relaxed sweep (ratio override = $THRESH), CPU only"
echo "  repo: $REPO"
echo "  data: $DATA"
[[ $RUN -eq 0 ]] && echo "  (dry run -- pass --run to execute)"

# ---------------------------------------------------------------- Fig 4b
say "Fig 4b -- NatFilter CM on generated designs"
( cd "$REPO/ToxNatFilterPipeline" && \
  run "$PY" inference/eval_natfilter_3class_on_generated.py --nat-threshold "$THRESH" )
echo "  -> ToxNatFilterPipeline/outputs/eval_natfilter_3class_on_generated_natrelaxed/"
echo "  NOTE: figures/scripts/render_confusion_matrices.py reads the BASE table by path;"
echo "        point its NATGEN_CSV at the _natrelaxed dir to render the relaxed panel."

# ---------------------------------------------------------------- untested panels + order list
say "Supp untested_score_dist / untested-design panels / order list -- 05 per design set"
for SET in BindCraft BoltzGen RFdiffusion3; do
  CFG="$REPO/ToxNatFilterPipeline/outputs/untested_${SET}/run_args.json"
  if [[ -f "$CFG" ]]; then
    ( cd "$REPO" && run "$PY" ToxNatFilterPipeline/inference/05_predict_general_DF_inference_multiseed.py \
        --config "$CFG" --nat-threshold "$THRESH" )
  else
    echo "  SKIP $SET -- no run_args.json at $CFG (pass --embeddings/--output-dir by hand)"
  fi
done

# ---------------------------------------------------------------- Fig 4e
say "Fig 4e -- CAR-T double-filter recovery"
( cd "$REPO" && run "$PY" ToxNatFilterPipeline/inference/04b_predict_leah_double_filter.py \
    --nat-threshold "$THRESH" )

# ---------------------------------------------------------------- Fig 5 parents
say "Fig 5 rescue parents -- unanimous-toxic BindCraft (EXCLUSION polarity: pool SHRINKS)"
( cd "$REPO" && run "$PY" ToxNatFilterPipeline/inference/06_filter_unanimous_toxic_bindcraft.py \
    --output-dir ToxNatFilterPipeline/outputs/unanimous_tox_BC_GSAF --nat-threshold "$THRESH" )

# ---------------------------------------------------------------- Fig 5c
say "Fig 5c -- rescue survival bars"
COLLECT="$DATA/bindcraft_rescue_relaxed_af2/af2_all_trees"
echo "  06 globs '*/final_design_stats.csv' ONE level under --af2-dir, but the verdicts are"
echo "  spread over four trees, so collect them as symlinks first:"
if [[ $RUN -eq 1 ]]; then
  mkdir -p "$COLLECT"
  n=0
  for d in "$DATA"/bindcraft_rescue_mfix/af2_validation/*/ \
           "$DATA"/bindcraft_rescue_mfix_T01A1011/af2_validation/*/ \
           "$DATA"/bindcraft_rescue_mfix_T10/af2_validation/*/ \
           "$DATA"/bindcraft_rescue_relaxed_af2/af2_validation/*/; do
    [[ -f "$d/final_design_stats.csv" ]] || continue
    ln -sfn "${d%/}" "$COLLECT/$(basename "$(dirname "${d%/}")")__$(basename "${d%/}")"
    n=$((n+1))
  done
  echo "  collected $n AF2 result dirs -> $COLLECT"
else
  echo "  [dry-run] would symlink all */final_design_stats.csv dirs into $COLLECT"
fi
echo "  then rebuild the funnel and render:"
echo "    06_summarize_rescue_funnel.py --af2-dir $COLLECT \\"
echo "        --pred-csv <relaxed doublefilter_predictions_natrelaxed.csv> --out-dir <...>"
echo "    09_plot_rescue_temperature_panels.py --panel bars --funnels <funnel csv> --out-dir <...>"
echo
echo "  A ready-made relaxed Fig 5c already exists from the 2026-10-13 run:"
echo "    $DATA/bindcraft_rescue_relaxed_af2/figure_relaxed/panel3_survival_bars.png"
echo "    (base-rule control alongside it in figure_base/ reproduces the shipped panel exactly)"

# ---------------------------------------------------------------- not affected
say "NOT affected -- do not regenerate"
cat <<'EOT'
  Fig 3d, 3e        already on the ratio-0.2 rule (3d's CM literals ARE the 0.2 matrix)
  Fig 5b (07b)      UMAP coloured by temperature group; makes no naturalness call
  09 violin / aa    continuous P(natural) and composition; rule-independent
  natfilter AUROC   ROC is threshold-independent
  5-class CM        a different model entirely
EOT

say "Done"
[[ $RUN -eq 0 ]] && echo "  (dry run -- nothing was executed)"
echo "  Sanity check: 'git status' should list NO modified tracked files."
