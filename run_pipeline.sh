#!/usr/bin/env bash
# run_pipeline.sh — ToxicityFilter pipeline orchestrator (steps 01–04)
#
# Step 00 (00_consolidate_data.py) is NOT included here because it requires
# input paths that vary per dataset. Run it directly when new data arrives:
#
#   python holdoutDoubleFilter/00_consolidate_data.py \
#       --bindcraft-deseq   /path/to/bc_deseq.csv \
#       --metagenomic-deseq /path/to/meta_deseq.csv \
#       --bindcraft-fasta   /path/to/bc_ref.fa \
#       --metagenomic-fasta /path/to/meta_ref.fa
#
# Usage:
#   ./run_pipeline.sh                       # run steps 1–4 (default)
#   ./run_pipeline.sh --from 2 --to 4       # retrain ToxFilter onward
#   ./run_pipeline.sh --from 1              # re-split + retrain everything
#   ./run_pipeline.sh --include-properties  # also run PropertyAnalysis step

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOLDOUT="$REPO_ROOT/holdoutDoubleFilter"
PROPERTY="$REPO_ROOT/PropertyAnalysis"

FROM=1
TO=4
INCLUDE_PROPERTIES=0

usage() {
    echo "Usage: $0 [--from N] [--to N] [--include-properties]"
    echo "  Runs pipeline steps N through M (default: 1 through 4)"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM="$2"; shift 2 ;;
        --to)   TO="$2";   shift 2 ;;
        --include-properties) INCLUDE_PROPERTIES=1; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

run_step() {
    local n="$1" label="$2" dir="$3" script="$4"
    echo ""
    echo "======================================================"
    echo "  Step $n — $label"
    echo "  $(date)"
    echo "======================================================"
    (cd "$dir" && python "$script")
}

for step in $(seq "$FROM" "$TO"); do
    case "$step" in
        1) run_step 1 "prepare_splits"     "$HOLDOUT"  "01_prepare_splits.py" ;;
        2) run_step 2 "train_toxfilter"    "$HOLDOUT"  "02_train_toxfilter.py" ;;
        3) run_step 3 "train_natfilter"    "$HOLDOUT"  "03_train_natfilter.py" ;;
        4) run_step 4 "combined_inference" "$HOLDOUT"  "04_combined_inference.py" ;;
        *) echo "ERROR: Unknown step $step (valid: 1–4)"; exit 1 ;;
    esac
done

if [[ "$INCLUDE_PROPERTIES" -eq 1 ]]; then
    run_step "prop" "physicochemical_analysis" "$PROPERTY" "05_physicochemical_analysis.py"
fi

echo ""
echo "======================================================"
echo "  Pipeline complete  ($(date))"
echo "======================================================"