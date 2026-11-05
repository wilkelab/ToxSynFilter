#!/usr/bin/env bash
# Regenerate embeddings from paper/tools/embeddings_manifest.json.
# The manifest records input paths and start-Met policy per artifact.
# Dry-run by default; --run executes, --force replaces existing outputs.
# Device precision can change embeddings; preserve published inputs for replay.
#
# Usage: bash paper/tools/embed_all.sh --list
#        bash paper/tools/embed_all.sh --show uniref
#        bash paper/tools/embed_all.sh --run --device cuda:1 uniref
#
# Paths use TOXFILTER_DATA_ROOT and BITS_TO_BINDERS_DATA; see data_paths.py.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIFEST="${REPO}/paper/tools/embeddings_manifest.json"
EMBED_PY="${REPO}/ToxSynFilterPipeline/data_prep/embed_sequences.py"

# Resolve the data roots through data_paths, the same way every script here does, so an
# unpacked bundle beside the clone needs no configuration and TOXFILTER_STRICT_BUNDLE is
# honoured. data_paths checks the env vars first, so an explicit export still wins.
_ROOTS=$(python3 -c 'from data_paths import DATA_ROOT, BITS_TO_BINDERS_DATA
print(DATA_ROOT); print(BITS_TO_BINDERS_DATA)') || {
    echo "ERROR: cannot import data_paths. Run: pip install -e ." >&2; exit 1; }
TOXFILTER_DATA_ROOT=$(printf '%s\n' "$_ROOTS" | sed -n 1p)
BITS_TO_BINDERS_DATA=$(printf '%s\n' "$_ROOTS" | sed -n 2p)
ARCHIVE="${TOXFILTER_ARCHIVE:-/stor/work/Ellington/DougC/ToxicityFilter_archive}"
export REPO TOXFILTER_DATA_ROOT BITS_TO_BINDERS_DATA ARCHIVE

DRY_RUN=1
FORCE=0
DEVICE="cpu"
MODEL="esmc_300m"
TARGETS=()

# ── manifest access (python3 only — no jq, to avoid an undeclared system dependency) ──
mf() { python3 "${REPO}/paper/tools/_manifest_query.py" "$MANIFEST" "$@"; }

usage() { awk 'NR>1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; exit 0; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --list)     mf list; exit 0 ;;
        --show)     mf show "$2"; exit 0 ;;
        --all)      mapfile -t TARGETS < <(mf runnable); shift ;;
        --run)      DRY_RUN=0; shift ;;
        --dry-run)  DRY_RUN=1; shift ;;
        --force)    FORCE=1; shift ;;
        --device)   DEVICE="$2"; shift 2 ;;
        --model)    MODEL="$2";  shift 2 ;;
        -h|--help)  usage ;;
        -*)         echo "Unknown option: $1" >&2; exit 2 ;;
        *)          TARGETS+=("$1"); shift ;;
    esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    echo "No targets given. Use --list to see them, --all for every runnable one." >&2
    exit 2
fi

[[ -f "$EMBED_PY" ]] || { echo "ERROR: embed_sequences.py not found at $EMBED_PY" >&2; exit 1; }

echo "============================================================"
echo "embed_all.sh   device=${DEVICE}  model=${MODEL}"
[[ $DRY_RUN -eq 1 ]] && echo "MODE: DRY RUN — nothing will be written. Pass --run to execute."
[[ $DRY_RUN -eq 0 ]] && echo "MODE: LIVE"
echo "  TOXFILTER_DATA_ROOT=${TOXFILTER_DATA_ROOT}"
echo "============================================================"

FAILED=()
for T in "${TARGETS[@]}"; do
    echo ""
    echo "── ${T} ──────────────────────────────────────────────────"

    if ! mf exists "$T"; then
        echo "  ERROR: no such target. Run --list." ; FAILED+=("$T"); continue
    fi

    echo "  $(mf get "$T" description)"

    if [[ "$(mf get "$T" runnable)" != "True" ]]; then
        echo "  NOT RUNNABLE by this script:"
        echo "    $(mf get "$T" runnable_reason)"
        P="$(mf get "$T" producer)"
        [[ -n "$P" && "$P" != "None" ]] && echo "    Producer: ${P}"
        continue
    fi

    IN="$(mf path "$T" input)"
    OUT="$(mf path "$T" output)"
    PREPEND="$(mf get "$T" prepend_m)"
    ITYPE="$(mf get "$T" input_type)"
    N="$(mf get "$T" n_seqs)"

    WARN="$(mf get "$T" warning)"
    if [[ -n "$WARN" && "$WARN" != "None" ]]; then
        echo "  !! WARNING: ${WARN}"
    fi

    if [[ ! -f "$IN" ]]; then
        echo "  ERROR: input not found: ${IN}"; FAILED+=("$T"); continue
    fi

    if [[ -f "$OUT" && $FORCE -eq 0 ]]; then
        echo "  SKIP: output exists (${OUT})"
        echo "        pass --force to overwrite. Re-embedding is NOT bit-identical"
        echo "        unless it runs on the same device that built this file."
        continue
    fi

    # Build the invocation from the manifest.
    CMD=(python3 "$EMBED_PY"
         --input "$IN" --output "$OUT"
         --input-type "$ITYPE"
         --prepend-m "$PREPEND"
         --model "$MODEL" --device "$DEVICE")
    for FLAG in id seq label; do
        V="$(mf get "$T" "${FLAG}_col")"
        [[ -n "$V" && "$V" != "None" ]] && CMD+=("--${FLAG}" "$V")
    done
    KEEP="$(mf get "$T" keep_cols)"
    if [[ -n "$KEEP" && "$KEEP" != "None" ]]; then
        # shellcheck disable=SC2206
        CMD+=(--keep-cols ${KEEP})
    fi

    echo "  in : ${IN}"
    echo "  out: ${OUT}"
    echo "  ${N} sequences, --prepend-m ${PREPEND}"
    printf '  cmd:'; printf ' %q' "${CMD[@]}"; echo

    if [[ $DRY_RUN -eq 1 ]]; then
        continue
    fi

    [[ -f "$OUT" && $FORCE -eq 1 ]] && { echo "  --force: removing existing output"; rm -f "$OUT"; }

    if "${CMD[@]}"; then
        GOT=$(($(wc -l < "$OUT") - 1))
        if [[ "$GOT" != "$N" ]]; then
            echo "  !! ROW COUNT MISMATCH: got ${GOT}, manifest says ${N}"
            FAILED+=("$T")
        else
            echo "  OK: ${GOT} rows"
        fi
        POST="$(mf get "$T" postprocess)"
        [[ -n "$POST" && "$POST" != "None" ]] && echo "  NEXT: ${POST}"
    else
        echo "  FAILED"; FAILED+=("$T")
    fi
done

echo ""
echo "============================================================"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED/SKIPPED WITH ERRORS: ${FAILED[*]}"
    exit 1
fi
if [[ $DRY_RUN -eq 1 ]]; then
    echo "Dry run complete. Re-run with --run to execute."
else
    echo "Done."
fi
exit 0
