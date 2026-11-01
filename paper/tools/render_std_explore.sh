#!/usr/bin/env bash
# Standardization exploration: re-render the manuscript panels at one font size and an
# explicit per-panel canvas, without disturbing the shipped figures.
#
#   bash paper/tools/render_std_explore.sh            # every quick target
#   bash paper/tools/render_std_explore.sh 2a 4c      # just these
#   bash paper/tools/render_std_explore.sh --list     # targets, sizes and working dirs
#
# FIG_STD_ROOT redirects every save routed through paper/figures/ into OUT_ROOT, so nothing
# overwrites a script's own outputs or paper/figures/main/. FIG_STD_FONT_PT sets every text
# element to one size; FIG_STD_SIZE gives the canvas as "WxH" in inches.
#
# 3b is omitted from a bare run and only renders when named: it re-runs inference over the
# external splits and rewrites a tracked predictions CSV.
# 1b does render, but note it re-runs DESeq2 and rewrites the toxicity-label directory.
# 1c writes two panels; the manuscript one is the induced-only "<stem>_toxicity3_errorbar",
# not the two-arm "<stem>_toxicity3_both_errorbar".
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MONO="paper/validation/monoculture/Plotting_monoculture"
PIPE="ToxSynFilterPipeline"
OUT_ROOT="${FIG_STD_ROOT:-$REPO/outputs_std_explore}"
FONT_PT="${FIG_STD_FONT_PT:-10}"
PY="$REPO/.venv/bin/python"; [ -x "$PY" ] || PY=python3

# name | size WxH | working dir (relative to repo) | command
TARGETS=(
  "1b|3x3|paper/R_scripts/Deseq2_pipeline|Rscript DESEQ2_pipeline_080426.R 7k"
  "1c|3x3|$MONO|$PY plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --trials 2 --stem trial2 --outdir results_trial2"
  "2a|2x3|.|$PY $PIPE/naturalness_analysis/makePieChart.py"
  "2b|4x3|.|Rscript paper/R_scripts/plot_Fig2_PCA.R"
  "3b|3x3|.|$PY $PIPE/train/01b_crosscheck_toxfilter.py"
  "3cd4bd|3x3|.|$PY paper/figures/scripts/render_confusion_matrices.py"
  "3e|3x3|.|$PY paper/figures/scripts/panel_toxicity_funnel_5seed.py"
  "4a|3x3|.|$PY $PIPE/naturalness_analysis/PlotEmbeddingsPCA_UMAP.py"
  "4c|6x3|$MONO|$PY plot_monoculture_three_datasets.py --only growth"
  "4e|3x3|.|$PY paper/figures/scripts/cart_doublefilter_recovery.py"
  "5b|6x3|$PIPE/bindcraft_rescue_pipeline|$PY 07b_plot_temp_panels_umap_grouped.py --palette damped --parent all"
  "5c|3x3|$PIPE/bindcraft_rescue_pipeline|$PY 09_plot_rescue_temperature_panels.py --panel bars"
  "5d|3x3|$MONO/Rescue|$PY plot_monoculture_rescue.py"
)
SKIP_BY_DEFAULT="3b"

if [ "${1:-}" = "--list" ]; then
  printf '%-8s %-6s %s\n' TARGET SIZE CWD
  for t in "${TARGETS[@]}"; do
    IFS='|' read -r name size cwd _ <<< "$t"
    case " $SKIP_BY_DEFAULT " in *" $name "*) name="$name*";; esac
    printf '%-8s %-6s %s\n' "$name" "$size" "$cwd"
  done
  echo; echo "* omitted from a bare run; name it explicitly to include it."
  exit 0
fi

wanted=("$@")
mkdir -p "$OUT_ROOT"
failed=()
for t in "${TARGETS[@]}"; do
  IFS='|' read -r name size cwd cmd <<< "$t"
  if [ ${#wanted[@]} -gt 0 ]; then
    match=no
    for w in "${wanted[@]}"; do [ "$w" = "$name" ] && match=yes; done
    [ "$match" = yes ] || continue
  else
    case " $SKIP_BY_DEFAULT " in *" $name "*) continue;; esac
  fi
  echo "=== $name  ${size}in  (cwd: $cwd)"
  ( cd "$REPO/$cwd" && FIG_STD_ROOT="$OUT_ROOT" FIG_STD_FONT_PT="$FONT_PT" \
      FIG_STD_SIZE="$size" eval "$cmd" ) || failed+=("$name")
done

echo
echo "Output root: $OUT_ROOT"
if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED: ${failed[*]}"
  exit 1
fi
