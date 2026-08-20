#!/usr/bin/env bash
# tools/embed_all.sh
#
# The ONE entry point for regenerating ESMC embeddings in this project.
#
# Every embedding artifact is declared in tools/embeddings_manifest.json, including the
# --prepend-m policy it was built with. That policy is load-bearing and differs per
# artifact; the manifest is the single source of truth for it. This script does nothing
# but expand a manifest entry into an embed_sequences.py invocation.
#
# Usage:
#   bash tools/embed_all.sh --list                  # show every target and its status
#   bash tools/embed_all.sh --show uniref           # print one target's full record
#   bash tools/embed_all.sh --all                   # dry-run everything (default is dry-run)
#   bash tools/embed_all.sh uniref joint_boltzgen   # dry-run two targets
#   bash tools/embed_all.sh --run uniref            # actually embed
#   bash tools/embed_all.sh --run --force uniref    # re-embed even if the output exists
#   bash tools/embed_all.sh --run --device cuda:1 --all
#
# SAFETY. --dry-run is the default and you must pass --run to touch anything, because
# re-embedding is not bit-reproducible ACROSS DEVICES: esmc.py:87-88 rounds the weights to
# bfloat16 on GPU but not on CPU, so a CPU re-embed of a GPU-built file lands ~5e-3
# relative-L2 away at any package version. The esm pin fixes which model runs, not the
# arithmetic precision. Same-device re-embedding does reproduce, but a stored CSV does not
# record its device, so assume it differs. Regenerating a published artifact silently moves
# the numbers behind a figure. Existing outputs are skipped unless --force. Read the
# target's "warning" field before using --force.
#
# Environment (see data_paths.py — same two variables, same defaults):
#   TOXFILTER_DATA_ROOT   default /stor/home/dhc837/ToxFilter_data
#   BITS_TO_BINDERS_DATA  default /home/dhc837/bits-to-binders/data

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${REPO}/tools/embeddings_manifest.json"
EMBED_PY="${REPO}/ToxNatFilterPipeline/data_prep/embed_sequences.py"

: "${TOXFILTER_DATA_ROOT:=/stor/home/dhc837/ToxFilter_data}"
: "${BITS_TO_BINDERS_DATA:=/home/dhc837/bits-to-binders/data}"
ARCHIVE="/stor/work/Ellington/DougC/ToxicityFilter_archive"
export REPO TOXFILTER_DATA_ROOT BITS_TO_BINDERS_DATA ARCHIVE

DRY_RUN=1
FORCE=0
DEVICE="cpu"
MODEL="esmc_300m"
TARGETS=()

# ── manifest access (python3 only — no jq, to avoid an undeclared system dependency) ──
mf() { python3 "${REPO}/tools/_manifest_query.py" "$MANIFEST" "$@"; }

usage() { sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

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
