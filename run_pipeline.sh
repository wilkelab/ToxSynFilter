#!/usr/bin/env bash
# run_pipeline.sh — ToxicityFilter pipeline orchestrator (steps 1–3)
#
# Steps:
#   1  train ToxFilter (OOF GridSearchCV + precision-sweep thresholding)
#   2  train NatFilter (3-class)
#   3  combined inference (ToxFilter + NatFilter)
#
# Step 00_cluster_and_split.py is NOT run here — splits must already exist
# in the SPLITS_DIR configured inside each step script. Run that script
# manually when you need to (re)build splits.
#
# Usage:
#   ./run_pipeline.sh                           # run steps 1–3
#   ./run_pipeline.sh --from 1 --to 1           # ToxFilter only
#   ./run_pipeline.sh --from 3 --to 3           # combined inference only
#   ./run_pipeline.sh --head bc                 # ToxFilter on BC head only (step 1)
#   ./run_pipeline.sh --include-metagenomic      # ToxFilter on both heads (step 1)
#   ./run_pipeline.sh --extra-args "--precision-targets 0.5 0.8"
#
# --head and --extra-args only affect step 1 (01_train_toxfilter.py).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOLDOUT="$REPO_ROOT/ToxNatFilterPipeline"

FROM=1
TO=3
HEAD_ARG=""
EXTRA_ARGS=""

usage() {
    echo "Usage: $0 [--from N] [--to N] [--head {bc|meta|both}] [--include-metagenomic] [--extra-args '...']"
    echo "  Runs pipeline steps N through M (default: 1 through 3)"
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
        1) run_step 1 "train_toxfilter"      "01_train_toxfilter.py"     $HEAD_ARG $EXTRA_ARGS ;;
        2) run_step 2 "train_natfilter"      "02_train_natfilter.py" ;;
        3) run_step 3 "combined_inference"   "03_combined_inference.py" ;;
        *) echo "ERROR: Unknown step $step (valid: 1–3)"; exit 1 ;;
    esac
done

echo ""
echo "======================================================"
echo "  Pipeline complete  ($(date))"
echo "======================================================"
