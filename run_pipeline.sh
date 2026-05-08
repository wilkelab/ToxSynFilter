#!/usr/bin/env bash
# run_pipeline.sh — ToxicityFilter revamped pipeline orchestrator (steps 00–03)
#
# Steps:
#   0  cluster + 80/20 train/test split (MMseqs2, sentinel holdout)
#   1  OOF training: two-stage GridSearchCV + precision-sweep thresholding
#   2  seed sensitivity analysis (runs 00→01 across multiple seeds)
#   3  evaluate + figures
#
# Usage:
#   ./run_pipeline.sh                           # run steps 0–3 (full)
#   ./run_pipeline.sh --from 1 --to 3           # skip re-splitting
#   ./run_pipeline.sh --from 1 --to 1           # OOF training only
#   ./run_pipeline.sh --include-metagenomic      # also train metagenomic head
#   ./run_pipeline.sh --head both               # same as above
#   ./run_pipeline.sh --extra-args "--precision-targets 0.5 0.8"
#
# Step 0 is slow (MMseqs2 clustering). Skip it with --from 1 when splits
# already exist in the configured SPLITS_DIR.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOLDOUT="$REPO_ROOT/holdoutDoubleFilter_revamped"

FROM=0
TO=3
HEAD_ARG=""
EXTRA_ARGS=""

usage() {
    echo "Usage: $0 [--from N] [--to N] [--head {bc|meta|both}] [--include-metagenomic] [--extra-args '...']"
    echo "  Runs pipeline steps N through M (default: 0 through 3)"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from)  FROM="$2"; shift 2 ;;
        --to)    TO="$2";   shift 2 ;;
        --head)  HEAD_ARG="--head $2"; shift 2 ;;
        --include-metagenomic) HEAD_ARG="--include-metagenomic"; shift ;;
        --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

run_step() {
    local n="$1" label="$2" script="$3"
    shift 3
    echo ""
    echo "======================================================"
    echo "  Step $n — $label"
    echo "  $(date)"
    echo "======================================================"
    (cd "$HOLDOUT" && python "$script" "$@")
}

for step in $(seq "$FROM" "$TO"); do
    case "$step" in
        0) run_step 0 "cluster_and_split"     "00_cluster_and_split.py" ;;
        1) run_step 1 "train_toxfilter_oof"   "01_train_toxfilter_oof.py" $HEAD_ARG $EXTRA_ARGS ;;
        2) run_step 2 "seed_sensitivity"      "02_seed_sensitivity.py"   $HEAD_ARG ;;
        3) run_step 3 "evaluate_and_plot"     "03_evaluate_and_plot.py"  $HEAD_ARG ;;
        *) echo "ERROR: Unknown step $step (valid: 0–3)"; exit 1 ;;
    esac
done

echo ""
echo "======================================================"
echo "  Pipeline complete  ($(date))"
echo "======================================================"