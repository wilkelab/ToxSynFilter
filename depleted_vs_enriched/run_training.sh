#!/usr/bin/env bash
# depleted_vs_enriched/run_training.sh
#
# Trains the depleted-vs-enriched BC head by invoking the UNMODIFIED shipped trainer
# with this directory's splits. Nothing in ToxNatFilterPipeline/ is touched.
#
# Usage:  ./run_training.sh            (expects splits/ to exist — run build_splits.py first)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="$REPO/.venv/bin/python"

SEED=5132030
N_JOBS=32          # shared server: deliberately below the canonical run's 64

if [[ ! -f "$HERE/splits/Train_bindcraft.csv" ]]; then
  echo "ERROR: $HERE/splits/Train_bindcraft.csv not found. Run build_splits.py first." >&2
  exit 1
fi

# 01_train_toxfilter.py is CPU-only sklearn (no CUDA), so joblib parallelism here is safe.
exec "$PY" "$REPO/ToxNatFilterPipeline/train/01_train_toxfilter.py" \
  --head bc \
  --splits-dir "$HERE/splits" \
  --output-dir "$HERE/results" \
  --models-dir "$HERE/models" \
  --seed "$SEED" \
  --refit-metric ap \
  --n-jobs "$N_JOBS"
