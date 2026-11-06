#!/usr/bin/env bash
# Render the manuscript panels in FIGURES.md, then collect into paper/figures/main/ + supplemental/.
# Dry-run by default; --run executes. Same convention as paper/tools/embed_all.sh.
#
# QUICK by default: every panel that can be rebuilt from a stored table or a coordinate
# cache. It skips the targets that retrain a model, re-run 5-seed inference, recompute SHAP
# or rewrite the DESeq2 label directory. Those panels are already tracked in
# paper/figures/supplemental/, so a quick run still leaves the gallery complete.
#
# Usage: bash paper/tools/render_all_figures.sh --list          # targets, tiers, working dirs
#        bash paper/tools/render_all_figures.sh                 # dry run of the quick set
#        bash paper/tools/render_all_figures.sh --run           # quick set, then collect
#        bash paper/tools/render_all_figures.sh --check        # what is blocked on this machine?
#        bash paper/tools/render_all_figures.sh --run --full    # + slow targets
#        bash paper/tools/render_all_figures.sh --run --heavy   # + training and 5-seed inference (hours)
#        bash paper/tools/render_all_figures.sh --run ablation  # one slow target by name
#        bash paper/tools/render_all_figures.sh --collect-only  # copy + --check, render nothing
#
# Tiers are cost, not runnability: always = both modes; quick = cheap stand-in, replaced by
# its *_full twin under --full; slow = only with --full; heavy = only with --heavy. Naming a
# target runs it whatever its tier.
#
# Runnability comes from the `inputs` column instead. A target whose declared inputs are
# absent is reported BLOCKED and skipped, and only a target that ran and failed is FAILED,
# so a missing download never looks like a broken checkout. Targets that rewrite a published
# value are listed in DESTRUCTIVE and need --allow-destructive.
#
# Each target runs in its own required working directory. Uses whatever python is active
# (.venv: sklearn/plotnine); R targets need Rscript on PATH plus the packages listed in
# paper/R_scripts/requirements-R.txt.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIPE="ToxSynFilterPipeline"
MONO="paper/validation/monoculture/Plotting_monoculture"
RESCUE="${PIPE}/bindcraft_rescue_pipeline"
SEED="${PIPE}/outputs_model_training_0611/seed_5132030"
UNTESTED="${PIPE}/outputs/untested"

# Roots the `inputs` column expands against. Everything a target declares there lives
# outside the repo or is untracked run output; tracked inputs need no declaration.
# Resolved through data_paths, so a clone with the bundle unpacked beside it needs no
# configuration and TOXFILTER_STRICT_BUNDLE applies here too. It reads the env vars first,
# so an explicit export still wins.
_ROOTS=$(python3 -c 'from data_paths import DATA_ROOT, BITS_TO_BINDERS_DATA
print(DATA_ROOT); print(BITS_TO_BINDERS_DATA)') || {
    echo "ERROR: cannot import data_paths. Run: pip install -e ." >&2; exit 1; }
DR=$(printf '%s\n' "$_ROOTS" | sed -n 1p)
BTB=$(printf '%s\n' "$_ROOTS" | sed -n 2p)
EXT="${TOXFILTER_EXTERNAL_DATA:-$(dirname "$REPO")/ToxSynFilter_large_data}"
SPLITS26="${DR}/splits_mfix0611_seed5132026"
SPLITS30="${DR}/splits_mfix0611_seed5132030"
RUNSEED="${PIPE}/outputs_model_training_0611/seed_5132030"

# 05b re-renders each untested arm from its stored predictions_per_seed.csv.
JOINT="${DR}/joint_untested_csvs_BC_BG_RF3"
# --id-col: these libraries key on design_id, and 05 defaults to ID.
PRED5="python ${PIPE}/inference/05_predict_general_DF_inference_multiseed.py --nat-threshold 0 --id-col design_id"
UNTESTED_ALL="${PRED5} --embeddings ${JOINT}/bindcraft_joint_embeddings.csv     --output-dir ${UNTESTED}_BindCraft \
&& ${PRED5} --embeddings ${JOINT}/boltzgen_joint_embeddings.csv     --output-dir ${UNTESTED}_BoltzGen \
&& ${PRED5} --embeddings ${JOINT}/rfdiffusion3_joint_embeddings.csv --output-dir ${UNTESTED}_RFdiffusion3"

VENN="python ${PIPE}/inference/05b_venn_unanimous_per_seed.py"
VENN_ALL="${VENN} --input-csv ${UNTESTED}_BindCraft/predictions_per_seed.csv --out-dir ${UNTESTED}_BindCraft \
&& ${VENN} --input-csv ${UNTESTED}_BoltzGen/predictions_per_seed.csv --out-dir ${UNTESTED}_BoltzGen \
&& ${VENN} --input-csv ${UNTESTED}_RFdiffusion3/predictions_per_seed.csv --out-dir ${UNTESTED}_RFdiffusion3"

# name|tier|cwd (relative to repo root)|command|note|inputs (optional, space-separated;
# a path that must exist, or cmd:<exe> for an executable that must be on PATH)
TARGETS=(
"1d|always|${MONO}|python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --trials 2 --stem trial2 --outdir results_trial2|also writes the both-arms supplemental"
"2b_coords|always|.|python ${PIPE}/naturalness_analysis/aux_compute_PCA_embeddings.py|writes pca_coords.csv for paper/figures/fig2/panel_2b.py; reads the external split CSVs|${SPLITS26}"
"cm|always|.|python paper/figures/scripts/render_confusion_matrices.py|no arguments; emits 3c, 3d, 4b, 4d and the 5-class supplemental in one run"
"4a_cache|always|.|python ${PIPE}/naturalness_analysis/PlotEmbeddingsPCA_UMAP.py|maintains umap_coords_cache.csv for paper/figures/fig4/panel_a.py. Only a first-ever run fits a UMAP, and that fit is seeded; the cache is preferred with no freshness check, so a refit over a changed row set silently moves the panel|${DR}/embeddings_PCA_UMAP_mfix"
"5b|always|${RESCUE}|python 07b_plot_temp_panels_umap_grouped.py --palette damped --parent all|draws from the stored umap_cache.npz|${EXT}/rescue_inputs/T10_combined_final/umap_cache.npz,${DR}/bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz"
"5c|always|${RESCUE}|python 09_plot_rescue_temperature_panels.py --panel bars|renders stored counts; no inference, no AF2"
"5d|always|${MONO}/Rescue|python tidy_monoculture_od.py && python plot_monoculture_rescue.py|no arguments; also writes both rescue replicate supplementals"
"suppscore|always|.|python paper/figures/scripts/panel_untested_score_dist.py|untested_score_dist; reads the tracked figure_tables slim copies, no inference"
"suppmono|always|${MONO}/RFD3|python plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv --outdir ../LEAH --stem leah_monoculture_to12h_purple --tmax 12 --only single --toxic-color '#650762' --safe-color '#92A3CD' --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'|leah_monoculture"
"vennunan|always|.|${VENN_ALL}|05b unanimous CSVs + Venns from the stored predictions_per_seed.csv; feeds no collected panel|${UNTESTED}_BindCraft/predictions_per_seed.csv ${UNTESTED}_BoltzGen/predictions_per_seed.csv ${UNTESTED}_RFdiffusion3/predictions_per_seed.csv"
"rescueumap_each|always|${RESCUE}|python 07b_plot_temp_panels_umap_grouped.py --palette damped --parent each|rescue_umap_T01A1011 + rescue_umap_T01A1470; same cached umap_cache.npz and damped palette as 5b, one grid per parent|${EXT}/rescue_inputs/T10_combined_final/umap_cache.npz,${DR}/bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz"
"rescuepanels|always|${RESCUE}|python 09_plot_rescue_temperature_panels.py --panel violin && python 09_plot_rescue_temperature_panels.py --panel aa_grouped|rescue_prob_shift_violin + rescue_aa_composition_grouped; renders stored counts, no inference"
"shapbees|always|.|python paper/PropertyAnalysis/09_shap_pc_property_analysis.py --from-slices --out-dir paper/data/figure_inputs/shap_pc_property_0611 --filters BC && python paper/PropertyAnalysis/09_shap_pc_property_analysis.py --from-slices --out-dir paper/data/figure_inputs/shap_pc_property_0611 --filters NAT --svm-decision-function|the two shipped beeswarms, rebuilt from the tracked seed-5132030 _shap_slices/*.npy. --from-slices skips KernelSHAP entirely, which is why this reproduces them and shap_full does NOT (KernelSHAP is unseeded)|${SPLITS30}/Test_combined.csv"
"seedsens|always|.|python ${PIPE}/qc/aux_seed_sensitivity_report.py||${RUNSEED}/outputs_01_AP_BC_Training_OOF/OOF_CV/Precision_75pct/sentinel_predictions_bc.csv ${RUNSEED}/outputs_01b_crosscheck_toxfilters/performance_metrics.csv ${RUNSEED}/outputs_03_threshnat_p75/summary_counts.csv ${RUNSEED}/outputs_04_LEAH_mpnn/performance_metrics.csv"
"curves01|always|.|python paper/figures/scripts/replot_01_curves.py|re-render from the stored OOF_CV CSVs; never retrains"
"natauroc|always|.|python paper/figures/scripts/replot_natfilter_auroc.py|re-render from the stored AUROC CSV"
"vennoverlap|always|.|python ${PIPE}/inference/05c_venn_testset_overlap.py|"
"natgen|always|${PIPE}|python inference/eval_natfilter_3class_on_generated.py|cwd MUST be ${PIPE} — its OUTPUT_DIR is cwd-relative|${JOINT}"
"umapclust|always|.|python ${PIPE}/naturalness_analysis/umap_before_after_clustering.py|reuses stored coordinates unless --recompute|${DR}/MMseqs2_output/df_original_mfix0603.csv cmd:mmseqs"
"log2fc|always|.|python paper/figures/fig1/supp_dist_log2fc.py|both log2FC density panels in one run, 7k and 30k"
"readcounts|always|paper/R_scripts|Rscript PlotDistribution.R|read-count distribution panels|cmd:Rscript"
"ivtt|always|.|python paper/validation/kaci_ivtt/aux_kaci_ivtt_vs_ngs.py|no model, no prediction|${EXT}/BaseSpace/FirstToxGSAFrun/References/reference7kLib.fa,${TOXFILTER_GSAF_ROOT:-/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun}/References/reference7kLib.fa"
"natalone|always|.|python paper/figures/scripts/natfilter_alone_enrichment.py|"
"volcanometa|always|.|python paper/figures/scripts/supp_volcano_meta.py|metagenomic volcano; calls Figure 1c's draw() on the 30k table"
"natpred|always|.|python paper/PropertyAnalysis/natpred_contrast/03_plot_distributions.py --rule canonical --rank-by d|densities of the metrics that most separate natural-predicted from BindCraft-like; reads the tracked natpred_contrast tables"
"monobytrial|always|${MONO}/RFD3|python plot_monoculture_rfd3.py --only bytrial_both --outdir . && python plot_monoculture_rfd3.py --tidy ../BC/bc_monoculture_od_tidy.csv --stem bc_monoculture --outdir ../BC --only bytrial_both && python plot_monoculture_rfd3.py --tidy ../BoltzGen/boltzgen_monoculture_od_tidy.csv --stem boltzgen_monoculture --outdir ../BoltzGen --only bytrial_both && python plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv --stem leah_monoculture_purple_colony --outdir ../LEAH --only bytrial_both --toxic-color '#650762' --safe-color '#92A3CD' --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'|four plates"
"sentinel|always|${MONO}|python plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv --stem sentinel --outdir sentinel_panel --exclude T02A0195 T02A1985 T04A0949 T04A0962 T06A0377 T06A1103 T08A0122|"

"shap|quick|.|python paper/PropertyAnalysis/09c_regenerate_heatmaps.py|HEATMAPS ONLY, from the stored pc_property_correlations.csv. The two beeswarms rebuild without KernelSHAP from the tracked seed-5132030 BC/ and NAT_dscore/ _shap_slices: 09_shap_pc_property_analysis.py --from-slices (add --filters NAT --svm-decision-function for the NAT_dscore one). Not wired into a target here; run it by hand"
"umapsweep|quick|.|python ${PIPE}/naturalness_analysis/umap_neighbors_sweep.py --replot|draws from umap_sweep_cache only; never fits a UMAP"

"1c|slow|paper/R_scripts/Deseq2_pipeline|Rscript DESEQ2_pipeline_080426.R 7k|~1 min, but writes a NEW timestamped dir AND the toxicity labels; the collector takes newest by mtime|cmd:Rscript"
"deseq30k|slow|paper/R_scripts/Deseq2_pipeline|Rscript DESEQ2_pipeline_080426.R 30k|replicate scatter + 3-panel volcano; same timestamped-dir caveat|cmd:Rscript"
"3b|slow|.|python ${PIPE}/train/01b_crosscheck_toxfilter.py|full inference over the external splits; this is the only producer of the shipped panel|${SPLITS30}"
"suppke|slow|.|python ${PIPE}/inference/04_predict_leah.py|12k inference; the K+E panel plus the Leah PR/ROC supplementals. The no-MPNN arm is its own target|${DR}/12k_esmc_embeddings_mpnn.csv ${BTB}/12k_all_results.csv"
"suppnomp|slow|.|python ${PIPE}/inference/04_predict_leah.py --embeddings ${DR}/12k_esmc_embeddings_no_mpnn.csv --output-dir ${SEED}/outputs_04_LEAH_no_mpnn|the no-MPNN control arm (n=2835, ~1 min). The output dir MUST contain no_mpnn — 04:417 reads it to place the ROC legend|${DR}/12k_esmc_embeddings_no_mpnn.csv ${BTB}/12k_all_results.csv"
"untested_full|slow|.|${UNTESTED_ALL} && ${VENN_ALL}|5-seed inference over all three untested arms; quick-tier suppscore re-renders its panel without this. --embeddings/--output-dir are REQUIRED (declared and validated in 05). --nat-threshold 0 is REQUIRED: it makes double_pass__<seed> the BASE-RULE group, which the panel draws as its baseline. The panel adds the relaxed group from the stored bc_nat_prob__<seed>, so one base-rule run supplies both. Run paper/tools/export_figure_tables.py --panel untested afterwards to refresh the tracked copies|${JOINT}"
"ablation|heavy|.|python ${PIPE}/qc/aux_matched_hyperparam_comparison.py --seed 5132030 --splits-dir ${DR}/splits_mfix0611_seed5132030 --output-dir ${SEED}/outputs_dataset_ablation_QC|the ONLY target that actually refits models; seed 5132030 only, repeat per seed for the full supplemental|${SPLITS30}"
"shap_full|heavy|.|python paper/PropertyAnalysis/09_shap_pc_property_analysis.py --shap-nsamples 700 && python paper/PropertyAnalysis/09_shap_pc_property_analysis.py --shap-nsamples 700 --filters NAT --svm-decision-function|recomputes SHAP from scratch. KernelSHAP is unseeded, so this does NOT reproduce the shipped beeswarms -- --from-slices does. Second run writes NAT_dscore/|${SPLITS30}/Test_combined.csv"
"umapsweep_full|heavy|.|python ${PIPE}/naturalness_analysis/umap_neighbors_sweep.py --recompute|refits every UMAP in the sweep; fits are unseeded, so this MOVES the published coordinates|${DR}/embeddings_PCA_UMAP_mfix"

"train_all|heavy|.|python ${PIPE}/orchestrate_seed_sensitivity.py|the full 5-seed chain, ~1.5 h on 48 cores by its own docstring. Run --help for --skip-step: deferring 01_train_toxfilter_meta and its consumers leaves the longest single fit for last"
"natfilter_5class|heavy|.|python ${PIPE}/train/02_train_natfilter_5class.py|calls mmseqs easy-cluster inside the trainer, unseeded, so the 5-class confusion matrix it writes cannot be reproduced|cmd:mmseqs"
"cluster_split|heavy|.|python ${PIPE}/data_prep/00_cluster_and_split.py|MMseqs2 over the full set. A bare run writes to data_paths.STANDALONE_SPLITS_SINK, never over the trained-on splits|cmd:mmseqs"

# One composite per manuscript figure, assembled from the panel modules in paper/figures/figN/.
# Last in the array so a full run draws them from the inputs this run just produced.
"fig1|always|.|python paper/figures/figure1.py|panels C-D on one grid; schematic 1a is added in the deck"
"fig2|always|.|python paper/figures/figure2.py|panels A-B, the whole figure; 2a reads the external split CSVs|${SPLITS26}"
"fig3|always|.|python paper/figures/figure3.py|panels B-E on one grid; schematic 3a is added in the deck"
"fig4|always|.|python paper/figures/figure4.py|panels A-E, the whole figure"
"fig5|always|.|python paper/figures/figure5.py|panels B-D on one grid; schematic 5a is added in the deck; 5b reads the stored rescue UMAP cache|${EXT}/rescue_inputs/T10_combined_final/umap_cache.npz,${DR}/bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz"
)

# Panels this script deliberately does not run.
MANUAL=(
"1a 3a 5a        schematics, drawn outside the repo"
"K+E comparison  paper/PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb — notebook, run top to bottom"
"ESM-C pLL       paper/PropertyAnalysis/esmc_pll_vs_natfilter.ipynb — notebook"
"UMAP lookalikes umap_neighbors_sweep.py --report-only -> summarize_overlap_report.py --out-suffix _nn15_rs<S> (per seed) -> analyze_lookalike_toxicity.py"
)

DRY_RUN=1
FULL=0
HEAVY=0
ALLOW_DESTRUCTIVE=0
COLLECT=1
COLLECT_ONLY=0
WANTED=()

usage() { awk 'NR>1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; exit 0; }

list_targets() {
    printf '%-16s %-7s %-28s %s\n' TARGET TIER CWD NOTE
    for E in "${TARGETS[@]}"; do
        [[ -z "$E" ]] && continue
        IFS='|' read -r N T D _ NOTE _ <<< "$E"
        printf '%-16s %-7s %-28s %s\n' "$N" "$T" "$D" "$NOTE"
    done
    printf '\nquick run = always + quick  |  --full = always + slow  |  --heavy adds heavy\n'
    printf '\nNot run by this script:\n'
    printf '  %s\n' "${MANUAL[@]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --list)         list_targets; exit 0 ;;
        --run)          DRY_RUN=0; shift ;;
        --dry-run)      DRY_RUN=1; shift ;;
        --full)         FULL=1; shift ;;
        --heavy)        HEAVY=1; FULL=1; shift ;;
        --check)        DRY_RUN=1; shift ;;
        --allow-destructive) ALLOW_DESTRUCTIVE=1; shift ;;
        --quick)        FULL=0; shift ;;
        --no-collect)   COLLECT=0; shift ;;
        --collect-only) COLLECT_ONLY=1; DRY_RUN=0; shift ;;
        -h|--help)      usage ;;
        -*)             echo "Unknown option: $1" >&2; exit 2 ;;
        *)              WANTED+=("$1"); shift ;;
    esac
done

# A named target runs whatever its tier; otherwise the tier decides.
selected() {
    local name="$1" tier="$2"
    if [[ ${#WANTED[@]} -gt 0 ]]; then
        for W in "${WANTED[@]}"; do [[ "$W" == "$name" ]] && return 0; done
        return 1
    fi
    case "$tier" in
        always) return 0 ;;
        quick)  [[ $FULL -eq 0 ]] && return 0 || return 1 ;;
        slow)   [[ $FULL -eq 1 ]] && return 0 || return 1 ;;
        heavy)  [[ $HEAVY -eq 1 ]] && return 0 || return 1 ;;
    esac
    return 1
}

# Targets that replace a published artifact with a value that cannot be reproduced.
# Tier says how long a target takes; this says whether it rewrites the paper's numbers.
DESTRUCTIVE=" cluster_split natfilter_5class umapsweep_full 1c shap_full 4a_cache "

# Targets whose inputs are another target's run output, under PIPE/outputs. No download
# supplies them, so a fresh clone must not read them as a hole in the data it fetched.
NEEDS_UPSTREAM=" vennunan seedsens "

# Print one line per absent input; return 1 if any is missing. The spec is expanded with
# eval so it can name the roots above; it is authored in this file, not taken from input.
missing_inputs() {
    local spec="$1" item alt found miss=0
    [[ -z "$spec" ]] && return 0
    for item in $(eval echo "$spec"); do
        if [[ "$item" == cmd:* ]]; then
            command -v "${item#cmd:}" >/dev/null 2>&1 || {
                echo "  MISSING  ${item#cmd:}  (not on PATH)"; miss=1; }
        elif [[ "$item" == *,* ]]; then
            # A comma separates alternative locations for one file, any of which
            # satisfies it: data_paths._bundle_or_lab() prefers the bundle, else this machine.
            found=0
            for alt in ${item//,/ }; do [[ -e "$alt" ]] && { found=1; break; }; done
            (( found )) || { echo "  MISSING  ${item%%,*}  (nor ${item#*,})"; miss=1; }
        elif [[ ! -e "$item" ]]; then
            echo "  MISSING  $item"; miss=1
        fi
    done
    return $miss
}

FAILED=()
BLOCKED=()
SKIPPED=()
NEEDS_RUN=()        # blocked on an upstream target, not on anything downloadable
COLLECT_ISSUES=()   # collect steps are not targets: they must not move the RUNNABLE count
RAN=0

if [[ $COLLECT_ONLY -eq 0 ]]; then
    echo "============================================================"
    [[ $DRY_RUN -eq 1 ]] && echo "MODE: DRY RUN — nothing runs. Pass --run to execute."
    [[ $DRY_RUN -eq 0 ]] && echo "MODE: LIVE"
    if [[ ${#WANTED[@]} -gt 0 ]]; then
        echo "SET : named targets — ${WANTED[*]}"
    elif [[ $FULL -eq 1 ]]; then
        echo "SET : FULL — retrains, re-runs inference and recomputes SHAP. Hours."
    else
        echo "SET : QUICK — stored tables and caches only. Slow panels stay as the"
        echo "      versions tracked in paper/figures/supplemental/; --full rebuilds them."
    fi
    echo "repo: ${REPO}"
    echo "============================================================"

    for E in "${TARGETS[@]}"; do
        [[ -z "$E" ]] && continue
        IFS='|' read -r NAME TIER DIR CMD NOTE INPUTS <<< "$E"
        selected "$NAME" "$TIER" || continue
        RAN=$((RAN + 1))

        echo ""
        echo "── ${NAME} (${TIER}) ────────────────────────────────────"
        [[ -n "$NOTE" ]] && echo "  note: ${NOTE}"
        echo "  cwd : ${DIR}"
        echo "  cmd : ${CMD}"

        if [[ ! -d "${REPO}/${DIR}" ]]; then
            echo "  ERROR: no such directory"; FAILED+=("$NAME"); continue
        fi
        if ! missing_inputs "${INPUTS:-}"; then
            if [[ "$NEEDS_UPSTREAM" == *" ${NAME} "* ]]; then
                echo "  NEEDS RUN — reads another target's output; expected on a fresh clone."
                echo "              Produce it with --full (vennunan) or --heavy (seedsens)."
                NEEDS_RUN+=("$NAME")
            else
                echo "  BLOCKED — fetch the input(s) above, or see paper/docs/REPRODUCIBILITY.md"
                BLOCKED+=("$NAME")
            fi
            continue
        fi
        if [[ $DRY_RUN -eq 0 && $ALLOW_DESTRUCTIVE -eq 0 && "$DESTRUCTIVE" == *" ${NAME} "* ]]; then
            echo "  SKIPPED — rewrites a published value; pass --allow-destructive to run it"
            SKIPPED+=("$NAME"); continue
        fi
        [[ $DRY_RUN -eq 1 ]] && continue

        if ( cd "${REPO}/${DIR}" && eval "$CMD" ); then
            echo "  OK"
        else
            echo "  FAILED"; FAILED+=("$NAME")
        fi
    done

    # Unknown target names are a typo, not a silent no-op.
    for W in "${WANTED[@]}"; do
        grep -q "^${W}|" <<< "$(printf '%s\n' "${TARGETS[@]}")" || {
            echo ""; echo "ERROR: no such target '${W}'. Run --list."; FAILED+=("$W"); }
    done
    echo ""
    echo "${RAN} target(s) selected."
fi

if [[ $COLLECT -eq 1 && $DRY_RUN -eq 0 ]]; then
    echo ""
    echo "── collect ─────────────────────────────────────────────"
    # collect exits non-zero when any panel is missing, or stale under --check — the normal
    # state of a quick run or of a clone without the bundle, not a broken checkout.
    python "${REPO}/paper/figures/scripts/collect_figures.py"         || COLLECT_ISSUES+=("collect")
    python "${REPO}/paper/figures/scripts/collect_figures.py" --check || COLLECT_ISSUES+=("collect --check")
    [[ $FULL -eq 0 ]] && echo "  (quick run: panels listed stale/absent above are the slow ones — they stay"
    [[ $FULL -eq 0 ]] && echo "   as the tracked paper/figures/supplemental/ copies. Rebuild with --full.)"
fi

echo ""
echo "============================================================"
printf 'RUNNABLE : %2d target(s)\n' \
    $((RAN - ${#BLOCKED[@]} - ${#FAILED[@]} - ${#SKIPPED[@]} - ${#NEEDS_RUN[@]}))
[[ ${#BLOCKED[@]} -gt 0 ]] && printf 'BLOCKED  : %2d  (missing input) %s\n' ${#BLOCKED[@]} "${BLOCKED[*]}"
[[ ${#NEEDS_RUN[@]} -gt 0 ]] && printf 'NEEDS RUN: %2d  (upstream target, not a missing download) %s\n' \
    ${#NEEDS_RUN[@]} "${NEEDS_RUN[*]}"
[[ ${#SKIPPED[@]} -gt 0 ]] && printf 'SKIPPED  : %2d  (destructive)   %s\n' ${#SKIPPED[@]} "${SKIPPED[*]}"
[[ ${#COLLECT_ISSUES[@]} -gt 0 ]] && printf 'COLLECT  : %2d  (missing panels, or collect itself failed) %s\n' \
    ${#COLLECT_ISSUES[@]} "${COLLECT_ISSUES[*]}"
# Exit non-zero only on FAILED. A reproducer without the bundle has a data gap, not a
# broken checkout, and should get an honest report rather than a red build.
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED   : ${#FAILED[@]}  (ran and returned non-zero) ${FAILED[*]}"
    exit 1
fi
# A collect issue is still fatal: its exit 1 cannot tell a missing panel from a crash.
if [[ ${#COLLECT_ISSUES[@]} -gt 0 ]]; then
    echo "Collect reported above; every selected target itself ran."
    exit 1
fi
[[ $DRY_RUN -eq 1 ]] && echo "Dry run complete. Re-run with --run to execute." || echo "Done."
exit 0
