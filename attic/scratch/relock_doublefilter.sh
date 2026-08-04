#!/usr/bin/env bash
# Clean re-run of 03_combined_inference.py for all 5 seeds to LOCK the double-filter headline.
# Regenerates BOTH NatFilter modes fresh from current models (uniform P75, Option-B ratio 0.2),
# into NEW dirs (existing outputs untouched), then aggregates strict_bindcraft mean±SD.
# CPU-only, single-threaded BLAS, n_jobs=1. Safe on shared HPC.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

PY=/stor/home/dhc837/ToxicityFilter/.venv/bin/python
REPO=/home/dhc837/ToxicityFilter_mfix
PIPE="$REPO/ToxNatFilterPipeline"
MODELS="$REPO/models/mfix0611"
SPLITS=/stor/home/dhc837/ToxFilter_data
OUT="$PIPE/outputs_mfix0611"
STAMP=relock_0710
LOG="$PIPE/relock_0710.log"
cd "$PIPE"
echo "=== double-filter re-lock  $(date)  (tox P75, nat-ratio 0.2) ===" | tee "$LOG"

for s in 5132026 5132027 5132028 5132029 5132030; do
  bc=$(ls "$MODELS/seed_$s/AP-based_BC"/toxfilter_bc_pca*_oof.pkl 2>/dev/null | head -1)
  nat="$MODELS/seed_$s/natfilter_pca20.pkl"
  sd="$SPLITS/splits_mfix0611_seed$s"
  echo ">>> seed $s  BC=$(basename "$bc")  $(date +%H:%M:%S)" | tee -a "$LOG"
  if "$PY" 03_combined_inference.py \
       --splits-dir "$sd" --bc-tox-model "$bc" --nat-model "$nat" \
       --output-dir       "$OUT/seed_$s/outputs_03_DoubleFilter_${STAMP}" \
       --output-dir-thresh "$OUT/seed_$s/outputs_03_thresh_${STAMP}" \
       >> "$LOG" 2>&1 ; then echo "    seed $s OK" | tee -a "$LOG"
  else echo "    seed $s FAILED (see log)" | tee -a "$LOG"; fi
done

echo "--- aggregating ---" | tee -a "$LOG"
"$PY" - "$OUT" "$STAMP" >> "$LOG" 2>&1 <<'PYEOF'
import sys, pandas as pd, statistics as st
OUT, STAMP = sys.argv[1], sys.argv[2]
seeds=[5132026,5132027,5132028,5132029,5132030]
def cnt(dirname):
    v=[]
    for s in seeds:
        try:
            d=pd.read_csv(f"{OUT}/seed_{s}/{dirname}/summary_counts.csv")
            v.append(int(d.loc[d.group=="strict","bindcraft"].iloc[0]))
        except Exception: v.append(None)
    return v
def ms(v):
    ok=[x for x in v if x is not None]
    return f"{st.mean(ok):.1f} ± {st.stdev(ok):.1f}" if len(ok)>1 else "incomplete"
thr=cnt(f"outputs_03_thresh_{STAMP}"); std=cnt(f"outputs_03_DoubleFilter_{STAMP}")
print("\n===== RE-LOCK RESULT (fresh, uniform P75, current models) =====")
print(f"  thresholded (Option-B, CANONICAL): {thr}  ->  {ms(thr)}   (expect ~19.8±5.4 = '20±5')")
print(f"  strict argmax                    : {std}  ->  {ms(std)}   (expect ~8.8±3.7)")
PYEOF
echo "=== done  $(date) ===" | tee -a "$LOG"
