#!/usr/bin/env bash
# cluster_downsample.sh
#
# For each filtered FASTA (uniref50_70_140.fasta, mgnify_70_140.fasta):
#   1. Run MMseqs2 linclust at 30% sequence identity (adjust --min-seq-id)
#   2. Extract representative sequences (one per cluster)
#   3. Randomly downsample to a target number of sequences
#
# Usage:
#   bash cluster_downsample.sh                          # defaults
#   bash cluster_downsample.sh --target 50000           # target sequences per dataset
#   bash cluster_downsample.sh --min-seq-id 0.5         # 50% identity cutoff
#   bash cluster_downsample.sh --dataset uniref50       # only one dataset
#
# Outputs:
#   uniref50_reps.fasta         all cluster reps
#   uniref50_sample.fasta       downsampled reps
#   uniref50_sample.csv         ready for compute_esmc_ll.py
#   (same pattern for mgnify)

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET=50000        # number of sequences to keep after downsampling
MIN_SEQ_ID=0.30     # MMseqs2 identity threshold
COVERAGE=0.80       # coverage of shorter sequence
THREADS=$(nproc)
DATASETS="uniref50 mgnify"
# ──────────────────────────────────────────────────────────────────────────────

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)      TARGET="$2";      shift 2 ;;
        --min-seq-id)  MIN_SEQ_ID="$2";  shift 2 ;;
        --dataset)     DATASETS="$2";    shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

cluster_one() {
    local NAME="$1"
    local FASTA="${DIR}/${NAME}_70_140.fasta"
    local REPS="${DIR}/${NAME}_reps.fasta"
    local SAMPLE="${DIR}/${NAME}_sample.fasta"
    local CSV="${DIR}/${NAME}_sample.csv"
    local TMP="${DIR}/mmseqs_tmp_${NAME}"
    local DB="${DIR}/mmseqs_db_${NAME}"
    local CLUST="${DIR}/mmseqs_clust_${NAME}"

    if [[ ! -f "$FASTA" ]]; then
        echo "[${NAME}] ${FASTA} not found — run download_filter.py first"
        return 1
    fi

    echo ""
    echo "============================================================"
    echo "[${NAME}] Clustering at ${MIN_SEQ_ID} identity, ${COVERAGE} coverage"
    echo "  Input:  $FASTA ($(grep -c '^>' "$FASTA") sequences)"

    mkdir -p "$TMP"

    # ── 1. Create MMseqs2 database ──────────────────────────────────────────
    echo "[${NAME}] Creating MMseqs2 database..."
    mmseqs createdb "$FASTA" "$DB"

    # ── 2. Cluster with linclust (fast, linear scaling) ────────────────────
    echo "[${NAME}] Running linclust..."
    mmseqs linclust "$DB" "$CLUST" "$TMP" \
        --min-seq-id "$MIN_SEQ_ID" \
        -c "$COVERAGE" \
        --cov-mode 1 \
        --threads "$THREADS"

    # ── 3. Extract representative sequences ────────────────────────────────
    echo "[${NAME}] Extracting cluster representatives..."
    local REPS_DB="${DIR}/mmseqs_reps_db_${NAME}"
    mmseqs createsubdb "$CLUST" "$DB" "$REPS_DB"
    mmseqs convert2fasta "$REPS_DB" "$REPS"

    local N_REPS
    N_REPS=$(grep -c '^>' "$REPS")
    echo "[${NAME}] Cluster representatives: ${N_REPS}"

    # ── 4. Downsample to TARGET sequences ──────────────────────────────────
    if [[ "$N_REPS" -le "$TARGET" ]]; then
        echo "[${NAME}] Fewer reps (${N_REPS}) than target (${TARGET}) — using all."
        cp "$REPS" "$SAMPLE"
    else
        echo "[${NAME}] Downsampling ${N_REPS} → ${TARGET} sequences..."
        python3 - "$REPS" "$SAMPLE" "$TARGET" <<'PYEOF'
import sys, random
from pathlib import Path

in_fasta, out_fasta, n = sys.argv[1], sys.argv[2], int(sys.argv[3])

records = []
header = None
seq_parts = []
with open(in_fasta) as fh:
    for line in fh:
        line = line.rstrip()
        if line.startswith(">"):
            if header:
                records.append((header, "".join(seq_parts)))
            header = line
            seq_parts = []
        else:
            seq_parts.append(line)
    if header:
        records.append((header, "".join(seq_parts)))

random.seed(42)
sampled = random.sample(records, min(n, len(records)))
with open(out_fasta, "w") as out:
    for h, s in sampled:
        out.write(f"{h}\n{s}\n")
print(f"  Wrote {len(sampled)} sequences to {Path(out_fasta).name}")
PYEOF
    fi

    # ── 5. Convert to CSV for compute_esmc_ll.py ───────────────────────────
    echo "[${NAME}] Converting to CSV..."
    python3 - "$SAMPLE" "$CSV" "$NAME" <<'PYEOF'
import sys, csv
from pathlib import Path

in_fasta, out_csv, source = sys.argv[1], sys.argv[2], sys.argv[3]

records = []
header = None
seq_parts = []
with open(in_fasta) as fh:
    for line in fh:
        line = line.rstrip()
        if line.startswith(">"):
            if header:
                records.append((header[1:], "".join(seq_parts)))
            header = line
            seq_parts = []
        else:
            seq_parts.append(line)
    if header:
        records.append((header[1:], "".join(seq_parts)))

with open(out_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["seq_id", "Protein_Sequence", "source", "seq_len"])
    for seq_id, seq in records:
        writer.writerow([seq_id, seq, source, len(seq)])

print(f"  Wrote {len(records)} rows to {Path(out_csv).name}")
PYEOF

    # ── 6. Cleanup large temp files ────────────────────────────────────────
    echo "[${NAME}] Cleaning up MMseqs2 temp files..."
    rm -rf "$TMP" "${DB}"* "${CLUST}"* "${REPS_DB}"*

    echo "[${NAME}] DONE"
    echo "  Representatives: $REPS"
    echo "  Downsampled:     $SAMPLE"
    echo "  CSV for ESMC:    $CSV"
}

for DS in $DATASETS; do
    cluster_one "$DS"
done

echo ""
echo "All clustering done. Next step:"
echo "  python run_esmc_pipeline.py --dataset uniref50"
echo "  python run_esmc_pipeline.py --dataset mgnify"
