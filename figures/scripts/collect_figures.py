#!/usr/bin/env python
"""
figures/scripts/collect_figures.py

Gather the manuscript's main-figure panels into ONE tracked directory with
paper-facing names, so `figures/main/` answers "show me the paper" without a
reader having to walk the pipeline output tree.

Why a copy step and not FIG_STD_ROOT
-----------------------------------
`FIG_STD_ROOT` (figure_style.std_stem) mirrors a script's own output path under one
root, which is useful for auditing a whole run. It cannot serve as the gallery here
for two reasons:

  1. It only sees panels that go through save_figure / save_plotnine. Four main
     panels do not: 1b and 2b are drawn by R, 4b calls plotnine's .save() directly,
     and 6c uses a local save_fig in the rescue package.
  2. It reproduces repo-relative paths, so Figure 5c lands at
     .../ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/
     outputs_04_LEAH_mpnn/ke_predicted_toxic_vs_nontoxic_BC.png
     which is tracked but unrecognisable as "Figure 5c".

Copying after the fact is producer-agnostic (R, matplotlib, plotnine, anything) and
touches no upstream script, so no cwd contract and no consumer path moves. The cost
is that the gallery can go stale; --check reports that instead of hiding it.

Panels 1a / 3a / 4a / 5a are schematics drawn outside this repo and have no source
here, so they are listed as EXTERNAL and skipped, not reported as missing.

Usage
-----
    python figures/scripts/collect_figures.py            # copy into figures/main/
    python figures/scripts/collect_figures.py --check    # report only, copy nothing
"""
from pathlib import Path

def _find_repo_root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

import argparse
import shutil
import sys

sys.path.insert(0, str(_REPO))
from data_paths import RESCUE_UMAP_CACHE   # noqa: E402

PIPE = "ToxNatFilterPipeline"
SEED = "outputs_model_training_0611/seed_5132030"
RESCUE = f"{PIPE}/bindcraft_rescue_pipeline/outputs_rescue_figure"
MONO = "validation/monoculture/Plotting_monoculture"

# panel -> (destination stem, source path relative to the repo root, note)
# A source containing "*" is globbed and the NEWEST match wins -- that is how the
# DESeq2 panels work, since every run writes into its own timestamped directory.
EXTERNAL = "EXTERNAL"
PANELS = [
    ("1a", None,                          EXTERNAL, "schematic - assay / study design"),
    ("1b", "fig1b_volcano_T2_M1_vs_M2",
     "R_scripts/Deseq2_pipeline/deseq2_results_GSAF_7k/*/T2_M1_vs_M2_volcano.png",
     "capped + gold-highlighted volcano, NOT volcano_panel_3"),
    # 1c is the INDUCED-ONLY single panel, with both legend blocks. It was the both-arms
    # pair (uninduced | induced) from 2026-09-03 until 2026-09-08.
    #   producer: plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv
    #             --trials 2 --stem trial2 --outdir results_trial2
    #   NOTE the --tidy: the default tidy has no `trial` column, so --trials 2 exits 1
    #   without it. Error bars are SD over 3 wells, replicate 2 only.
    #   The SAME run writes the both-arms pair; it is now shipped as the supplemental
    #   `monoculture_induction_both_arms` so the uninduced control -- which is what the
    #   induction-dependence claim rests on -- stays in the paper, just not in Fig 1.
    ("1c", "fig1c_monoculture_growth",
     f"{MONO}/results_trial2/trial2_toxicity3_errorbar.png",
     "3-class, INDUCED arm only, single panel; SD over 3 wells (replicate 2 only)"),
    ("2a", "fig2a_toxicity_by_origin",    f"{PIPE}/outputs/toxicity_by_origin.png", ""),
    ("2b", "fig2b_pca_toxicity_origin",
     f"{PIPE}/outputs/Fig2_PCA_embeddings/pca_combined.png", "written by plot_Fig2_PCA.R"),
    ("3a", None,                          EXTERNAL, "schematic - filter design"),
    ("3b", "fig3b_pr_overlay_matched",
     f"{PIPE}/{SEED}/outputs_01b_crosscheck_toxfilters/pr_overlay_matched_tests.png", ""),
    ("3c", "fig3c_toxfilter_cm",          "figures/_renders/cm_playground_tox.png", ""),
    ("3d", "fig3d_natfilter_cm",          "figures/_renders/cm_playground_nattest.png", ""),
    ("3e", "fig3e_toxicity_funnel",
     "figures/_renders/panel_toxicity_funnel_5seed.png", ""),
    ("4a", None,                          EXTERNAL, "schematic - generated-design eval"),
    ("4b", "fig4b_umap_all5",             f"{PIPE}/outputs/PCA_UMAP/umap_all.png", ""),
    ("4c", "fig4c_natfilter_generated",   "figures/_renders/cm_playground_natgen.png", ""),
    ("4d", "fig4d_boltzgen_score_dist",
     f"{PIPE}/outputs/untested_BoltzGen/mean_bc_score_distribution.png", ""),
    # 4e: three design methods on one growth panel, TRIAL 1 ONLY (--growth-trial, default 1),
    #   producer: plot_monoculture_three_datasets.py
    ("4e", "fig4e_three_datasets_growth",
     f"{MONO}/combined/three_datasets_growth_trial1.png",
     "SD over 2 wells (replicate 1 only)"),
    ("5a", None,                          EXTERNAL, "schematic - CAR-T transfer"),
    ("5b", "fig5b_leah_cm",               "figures/_renders/cm_playground_leah.png", ""),
    ("5c", "fig5c_ke_toxic_vs_nontoxic",
     f"{PIPE}/{SEED}/outputs_04_LEAH_mpnn/ke_predicted_toxic_vs_nontoxic_BC.png", ""),
    # 5d: LEAH plate, purple/blue TP-TN palette, truncated at 12 h. Reproduced exactly
    # 2026-09-03 from:
    #   RFD3/plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv
    #     --stem leah_monoculture_to12h_purple --tmax 12 --only single
    #     --toxic-color '#650762' --safe-color '#92A3CD'
    #     --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'
    ("5d", "fig5d_leah_monoculture",
     f"{MONO}/LEAH/leah_monoculture_to12h_purple_class_errorbar.png",
     "SD over 4 wells pooled across both replicates"),
    ("5e", "fig5e_doublefilter_recovery",
     "figures/_renders/cart_doublefilter_recovery.png", ""),
    ("6a", None,                          EXTERNAL, "schematic - rescue workflow"),
    # 6b is the one panel whose producer writes OUTSIDE the repo: 07c anchors its
    # out_dir to RESCUE_UMAP_CACHE, which lives under TOXFILTER_DATA_ROOT.
    # Palette switched plasma -> viridis-DAMPED 2026-09-03, together with the two
    # per-parent supplementals below so the whole rescue-UMAP family matches.
    #   producer: 07d_plot_temp_panels_viridis_variants.py --variants damped
    # Damped, not plain viridis: the ramp ends near-white, and unoutlined #fde725 sits
    # at 1.02:1 against the Natural backdrop. The top two rungs are darkened to clear
    # 2:1 while keeping ramp order. Verified byte-identical on a 2026-09-03 re-render.
    ("6b", "fig6b_rescue_umap_grouped",
     str(RESCUE_UMAP_CACHE.parent
         / "temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped.png"),
     "produced under TOXFILTER_DATA_ROOT, not in the repo"),
    ("6c", "fig6c_rescue_survival",       f"{RESCUE}/panel3_survival_bars.png", ""),
    # 6d: rescue monoculture, both surviving plates, temperature palette.
    # PROVENANCE RESOLVED 2026-09-07. Rebuilt by two no-argument scripts, in this order:
    #   validation/monoculture/Plotting_monoculture/Rescue/tidy_monoculture_od.py
    #   validation/monoculture/Plotting_monoculture/Rescue/plot_monoculture_rescue.py
    # Both hold their settings as module constants rather than CLI flags, so this panel has
    # no invocation to record -- that is the point. It replaces the old trial-2 panel, which
    # was never reproducible (the closest invocation still differed in ~7% of pixels) and
    # which sat on a plate whose blanks were all contaminated; that plate was retired and
    # its PNG deleted in the same pass.
    ("6d", "fig6d_rescue_monoculture",
     f"{MONO}/Rescue/pooled/rescue_pooled_to12h_big_rescue_temperature_trialunit_sem_errorbar.png",
     "mean of 2 per-replicate means; SEM ACROSS replicates (n=2, 1 d.f.)"),
]


# ── Supplemental ──────────────────────────────────────────────────────────────
# Supplementals move around freely between drafts, so these are NOT numbered -- the
# destination name describes the content and nothing depends on the ordering.
#
# Three source forms:
#   "path"          one file
#   ("newest", g)   glob, newest mtime wins  -- for the timestamped DESeq2 run dirs
#   ("all", g)      glob, copy every match   -- for whole directories of panels
#                   (destination gets the source filename appended)
SUPP_SHAP  = "PropertyAnalysis/outputs_shap_pc_property_0611/seed_5132030"
SUPP_SEED  = f"{PIPE}/{SEED}"
SUPP_DESEQ = "R_scripts/Deseq2_pipeline/deseq2_results_GSAF"
KE_OUT     = "PropertyAnalysis/outputs_paper_comparison"

SUPPLEMENTAL = [
    # SHAP -- BC head
    ("shap_BC_beeswarm_top10_PCs",      f"{SUPP_SHAP}/BC/shap_beeswarm_top10_PCs.png", ""),
    ("shap_BC_pc_property_heatmap",     f"{SUPP_SHAP}/BC/pc_property_heatmap_top10x10.png", ""),
    # SHAP -- NatFilter decision score
    ("shap_NAT_beeswarm_top10_PCs",     f"{SUPP_SHAP}/NAT_dscore/shap_beeswarm_top10_PCs.png", ""),
    ("shap_NAT_pc_property_heatmap",    f"{SUPP_SHAP}/NAT_dscore/pc_property_heatmap_top10x10.png", ""),

    # Read-count and log2FC distributions
    ("dist_read_counts",                "R_scripts/plot_read_count_distribution.png", ""),
    ("dist_log2FC_BC",                  "R_scripts/log2fold-toxic-nontoxic_BC_GSAF.png", ""),
    ("dist_log2FC_meta",                "R_scripts/log2fold-toxic-nontoxic_meta_GSAF.png", ""),
    ("lookalike_toxicity_panels",
     f"{PIPE}/outputs/neighbors_sweep/lookalike_toxicity_panels.png",
     "produced by naturalness_analysis/analyze_lookalike_toxicity.py "
     "(replaced lookalike_toxicity_pies 2026-08-16)"),
    ("dist_log2FC_BC_lookalikes",
     f"{PIPE}/outputs/neighbors_sweep/log2fold-toxic-nontoxic_BC_GSAF_lookalikes.png",
     "produced by R_scripts/supplemental/log2fold-toxic-nontoxic-lookalikes.R"),

    # Volcanoes, newest run per library. 7k T2_M1_vs_M2 is Fig 1b and is not repeated.
    ("volcano_7k_panel3",        ("newest", f"{SUPP_DESEQ}_7k/*/volcano_panel_3.png"),
     "uncapped, unhighlighted 1x3 overview"),
    ("volcano_30k_T2_M1_vs_M2",  ("newest", f"{SUPP_DESEQ}_30k/*/T2_M1_vs_M2_volcano.png"), ""),
    ("volcano_30k_panel3",       ("newest", f"{SUPP_DESEQ}_30k/*/volcano_panel_3.png"), ""),

    # Replicate-correlation QC for the T2 contrast, newest run per library. Rows are the
    # induction state (Uninduced / Induced), columns the replicate pair.
    ("replicate_scatter_7k",     ("newest", f"{SUPP_DESEQ}_7k/*/replicate_scatter_T2.png"),
     "2x3, log10(norm + 1), fixed 0-5 axes"),
    ("replicate_scatter_30k",    ("newest", f"{SUPP_DESEQ}_30k/*/replicate_scatter_T2.png"), ""),

    # Dataset-ablation QC -- the whole directory
    ("ablationQC",  ("all", f"{SUPP_SEED}/outputs_dataset_ablation_QC/*.png"), ""),

    # Step-01 curves, representative seed
    # Both ToxFilter heads. All four are re-rendered from the saved OOF CSVs by
    # figures/scripts/replot_01_curves.py (no retraining) and share one 3.6 in width, so
    # the PR and ROC of a head read as a pair rather than as two differently-scaled panels.
    ("toxfilter_BC_pr_curves",
     f"{SUPP_SEED}/outputs_01_AP_BC_Training_OOF/OOF_CV/pr_curves_bc.png", ""),
    ("toxfilter_BC_auroc_curves",
     f"{SUPP_SEED}/outputs_01_AP_BC_Training_OOF/OOF_CV/auroc_curves_bc.png", ""),
    ("toxfilter_META_pr_curves",
     f"{SUPP_SEED}/outputs_01_AP_META_Training_OOF/OOF_CV/pr_curves_meta.png", ""),
    ("toxfilter_META_auroc_curves",
     f"{SUPP_SEED}/outputs_01_AP_META_Training_OOF/OOF_CV/auroc_curves_meta.png", ""),

    # NatFilter bindcraft-vs-metagenomic ROC, representative seed. Re-rendered from the
    # saved CSV by figures/scripts/replot_natfilter_auroc.py -- no retraining. Single
    # dark-blue curve (colors.NATFILTER_ROC); color does not encode a class contrast.
    ("natfilter_bc_vs_meta_auroc",
     f"{SUPP_SEED}/outputs_02_natfilter_OOF/natfilter_bc_vs_meta_auroc.png", ""),

    # CAR-T / Leah, both arms
    ("leah_no_mpnn_cm_BC",   f"{SUPP_SEED}/outputs_04_LEAH_no_mpnn/confusion_matrix_BC.png", ""),
    ("leah_no_mpnn_roc",     f"{SUPP_SEED}/outputs_04_LEAH_no_mpnn/roc_overlay_leah.png", ""),
    ("leah_mpnn_pr",         f"{SUPP_SEED}/outputs_04_LEAH_mpnn/pr_overlay_leah.png", ""),
    ("leah_mpnn_roc",        f"{SUPP_SEED}/outputs_04_LEAH_mpnn/roc_overlay_leah.png", ""),
    ("natfilter_alone_enrichment",
     "figures/_renders/natfilter_alone_enrichment.png", ""),

    # Seed sensitivity + 5-class + overlap
    ("seed_sensitivity_pr_curves",
     f"{PIPE}/outputs_model_training_0611/seed_sensitivity_report/pr_curves_bc_seeds.png", ""),
    ("natfilter_5class_cm",
     f"{PIPE}/outputs/5class/outputs_natfilter_5class_mfix/confusion_matrix.png", ""),
    ("venn_testset_overlap_5seeds",
     f"{PIPE}/outputs/testset_overlap/venn_testset_overlap.png", ""),

    # Untested generated designs -- the BindCraft and RFdiffusion3 companions to main
    # panel 4d, which shows the BoltzGen library. Same producer for all three, one
    # --out-dir per library, so the three are directly comparable.
    ("score_dist_bindcraft",
     f"{PIPE}/outputs/untested_BindCraft/mean_bc_score_distribution.png",
     "BindCraft companion to Fig 4d"),
    ("score_dist_rfdiffusion3",
     f"{PIPE}/outputs/untested_RFdiffusion3/mean_bc_score_distribution.png",
     "RFdiffusion3 companion to Fig 4d"),

    # UMAP QC. Both share colors.UMAP_DATASET_COLORS with Fig 4b, so a library is the
    # same colour in the main panel and in these two.
    # Only min_dist = 0.1 is collected -- 0.01 and 0.5 are computed and kept in
    # outputs/neighbors_sweep/ as the sensitivity context, not shipped as supplementals.
    ("umap_neighbors_sweep_mindist0p1",
     f"{PIPE}/outputs/neighbors_sweep/umap_sweep_mindist0p1.png",
     "canonical condition; 0.01 / 0.5 stay in outputs/"),
    ("umap_before_after_clustering",
     f"{PIPE}/outputs/PCA_UMAP/umap_before_after_clustering.png", ""),

    # IVTT
    ("ivtt_log2FC_by_ivtt",  f"{PIPE}/outputs/KACI_IVTT_vs_NGS/log2FC_by_ivtt.png", ""),

    # Rescue. The per-parent UMAP grids live under TOXFILTER_DATA_ROOT, same as Fig 6b,
    # and share its viridis-damped palette -- see the 6b comment for why damped.
    ("rescue_umap_T01A1011",
     str(RESCUE_UMAP_CACHE.parent
         / "temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped_T01A1011.png"),
     "under TOXFILTER_DATA_ROOT"),
    ("rescue_umap_T01A1470",
     str(RESCUE_UMAP_CACHE.parent
         / "temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped_T01A1470.png"),
     "under TOXFILTER_DATA_ROOT"),
    ("rescue_aa_composition_grouped", f"{RESCUE}/panel2b_aa_composition_grouped.png", ""),
    ("rescue_prob_shift_violin",      f"{RESCUE}/panel1_prob_shift_violin.png", ""),
    # Monoculture wet-lab panels, by REPLICATE. Each plate's two series are replicates of
    # one another; the main-figure versions pool or show one, these keep them in separate
    # panels so replicate agreement is visible rather than folded into an error bar.
    # All carry SD over wells WITHIN a replicate -- not between-replicate spread.
    ("monoculture_rfd3_by_replicate",
     f"{MONO}/RFD3/rfd3_monoculture_bytrial_both_errorbar.png", "RFD3 plate"),
    ("monoculture_bc_by_replicate",
     f"{MONO}/BC/bc_monoculture_bytrial_both_errorbar.png", "BindCraft plate"),
    ("monoculture_boltzgen_by_replicate",
     f"{MONO}/BoltzGen/boltzgen_monoculture_bytrial_both_errorbar.png", "BoltzGen plate"),
    ("monoculture_leah_by_replicate",
     f"{MONO}/LEAH/leah_monoculture_purple_colony_bytrial_both_errorbar.png",
     "LEAH plate, purple/blue TP-TN palette"),
    ("monoculture_rescue_severe_by_replicate",
     f"{MONO}/Rescue/pooled/rescue_pooled_to12h_rescue_temperature_bytrial_T01A1011_errorbar.png",
     "rescue, T01A1011 family, both replicates"),
    ("monoculture_rescue_moderate_by_replicate",
     f"{MONO}/Rescue/pooled/rescue_pooled_to12h_rescue_temperature_bytrial_T01A1470_errorbar.png",
     "rescue, T01A1470 family, both replicates"),
    # Sentinel subset of the BindCraft plate: the four sentinels plus the two NGS-depleted
    # siblings T08A0444 / T08A0153. Depleted is the real NGS call, not a manual recolour.
    # The uninduced|induced pair that was Fig 1c until 2026-09-08. Same no-extra-run
    # output as 1c; retained because the depletion claim depends on the uninduced arm
    # staying flat.
    ("monoculture_induction_both_arms",
     f"{MONO}/results_trial2/trial2_toxicity3_both_errorbar.png",
     "3-class, uninduced | induced; the control arm for Fig 1c"),
    ("monoculture_sentinels_induction",
     f"{MONO}/sentinel_panel/sentinel_toxicity3_both_errorbar.png",
     "SD over 6 wells pooled across both replicates"),

    # K+E cross-paper comparison. NOTE the producer is a NOTEBOOK, not a script -- the only
    # such entry here. Run PropertyAnalysis/paper_comparison_summary_KE_ratios.ipynb top to
    # bottom; it takes no arguments and writes into its own gitignored
    # outputs_paper_comparison/, so --check reports MISSING until someone has run it. That is
    # the same arrangement as the SHAP entries above, which read a gitignored outputs_* dir.
    ("ke_aa_per_kb_cart_vs_bindcraft",
     f"{KE_OUT}/cart_replication.png",
     "AA dinucleotides per kb, CAR-T library vs BindCraft 7k; length-normalised because raw "
     "counts are not comparable across libraries of different length"),
    ("ke_per_residue_depletion",
     f"{KE_OUT}/pc_per_residue.png",
     "per-residue Spearman vs log2FC, with the Proteina-Complexa B.5 control groups "
     "(charge R/D, A-rich codon N/Q, helix A/M/L) highlighted"),
]


def _glob(pattern: str):
    """Every match for a repo-relative or absolute glob, newest first."""
    q = Path(pattern)
    hits = (list(q.parent.glob(q.name)) if q.is_absolute() else list(_REPO.glob(pattern)))
    return sorted(hits, key=lambda x: x.stat().st_mtime, reverse=True)


def resolve(src):
    """Return [source paths] for one entry.

    src forms:
      "path"           -> [path]              (repo-relative, or absolute as-is)
      ("newest", glob) -> [newest match]      timestamped run dirs
      ("all", glob)    -> [every match]       whole directories of panels
    Absolute sources are used as-is, which is how the panels produced under
    TOXFILTER_DATA_ROOT are reached.
    """
    if isinstance(src, tuple):
        mode, pattern = src
        hits = _glob(pattern)
        if not hits:
            return []
        return hits[:1] if mode == "newest" else sorted(hits)
    # A bare string containing "*" still means "newest match" -- Fig 1b uses that form
    # for the timestamped DESeq2 run directories.
    if "*" in src:
        return _glob(src)[:1]
    q = Path(src)
    p = q if q.is_absolute() else _REPO / src
    return [p] if p.exists() else []


def _process(rows, out_dir, check):
    """Copy (or report) one section.

    Every row is (label, dest_stem, src, note) -- main figures use the panel letter as
    the label, supplementals reuse the leading part of their stem.
    Returns (copied, external, missing, stale).
    """
    copied, external, missing, stale = [], [], [], []
    for label, stem, src, note in rows:
        panel = label
        if src == EXTERNAL:
            external.append(panel)
            print(f"  {panel:6} {'external':9} (drawn outside the repo: {note})")
            continue
        hits = resolve(src)
        if not hits:
            missing.append((panel, src))
            print(f"  {panel:6} {'MISSING':9} no source for {src}")
            continue
        for h in hits:
            # A multi-match entry keeps each source's own filename after the stem.
            name = stem if len(hits) == 1 else f"{stem}_{h.stem}"
            dest = out_dir / f"{name}.png"
            is_stale = dest.exists() and dest.stat().st_mtime < h.stat().st_mtime
            if check:
                status = "stale" if is_stale else ("ok" if dest.exists() else "not copied")
                if is_stale or not dest.exists():
                    stale.append((panel, str(h)))
            else:
                shutil.copy2(h, dest)
                copied.append(name)
                status = "copied"
            print(f"  {panel:6} {status:9} {dest.name}" + (f"   [{note}]" if note else ""))
    return copied, external, missing, stale


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=_REPO / "figures/main")
    ap.add_argument("--supp-dir", type=Path, default=_REPO / "figures/supplemental")
    ap.add_argument("--only", choices=["main", "supplemental"],
                    help="Collect just one section.")
    ap.add_argument("--check", action="store_true",
                    help="Report status only; copy nothing. Exits 1 if any panel is "
                         "missing or the copy is older than its source.")
    args = ap.parse_args()

    tot_copied, tot_ext, tot_missing, tot_stale = [], [], [], []

    if args.only != "supplemental":
        if not args.check:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        print("MAIN FIGURES")
        print(f"  {'panel':6} {'status':9} destination")
        print(f"  {'-----':6} {'------':9} -----------")
        c, e, m, st = _process(PANELS, args.out_dir, args.check)
        tot_copied += c; tot_ext += e; tot_missing += m; tot_stale += st
        print()

    if args.only != "main":
        if not args.check:
            args.supp_dir.mkdir(parents=True, exist_ok=True)
        print("SUPPLEMENTAL  (unnumbered -- supplementals move between drafts)")
        print(f"  {'':6} {'status':9} destination")
        print(f"  {'':6} {'------':9} -----------")
        rows = [(stem[:6], stem, src, note) for stem, src, note in SUPPLEMENTAL]
        c, e, m, st = _process(rows, args.supp_dir, args.check)
        tot_copied += c; tot_ext += e; tot_missing += m; tot_stale += st
        print()

    print(f"  {len(tot_copied)} copied, {len(tot_ext)} external schematics, "
          f"{len(tot_missing)} missing"
          + (f", {len(tot_stale)} stale/absent" if args.check else ""))
    for panel, src in tot_missing:
        print(f"    MISSING {panel}: {src}  -- run its producer (see FIGURES.md)")
    if tot_missing or (args.check and tot_stale):
        sys.exit(1)


if __name__ == "__main__":
    main()
