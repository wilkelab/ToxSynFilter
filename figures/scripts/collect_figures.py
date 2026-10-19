#!/usr/bin/env python
"""Copy manuscript panels into figures/main/ and figures/supplemental/.

Resolves saved producer outputs using the mappings below. Externally drawn
schematics are listed but skipped. --check reports missing or stale copies
without writing. See FIGURES.md for producer commands and working directories.
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import shutil
import sys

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
    # Figure 1c: induced-only trial 2, SD across three wells. Produce with:
    # plot_monoculture_combined.py --tidy monoculture_od_combined_tidy.csv
    #     --trials 2 --stem trial2 --outdir results_trial2
    # The same run produces the supplemental both-arm control panel.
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
    ("4a", "fig4a_umap_all5",             f"{PIPE}/outputs/PCA_UMAP/umap_all.png", ""),
    ("4b", "fig4b_natfilter_generated",   "figures/_renders/cm_playground_natgen.png", ""),
    # 4c: three design methods on one growth panel, TRIAL 1 ONLY (--growth-trial, default 1),
    #   producer: plot_monoculture_three_datasets.py
    ("4c", "fig4c_three_datasets_growth",
     f"{MONO}/combined/three_datasets_growth_trial1.png",
     "SD over 2 wells (replicate 1 only)"),
    ("4d", "fig4d_leah_cm",               "figures/_renders/cm_playground_leah.png", ""),
    ("4e", "fig4e_doublefilter_recovery",
     "figures/_renders/cart_doublefilter_recovery.png", ""),
    ("5a", None,                          EXTERNAL, "schematic - rescue workflow"),
    # Producer: 07b_plot_temp_panels_umap_grouped.py --palette damped. Wrote beside
    # RESCUE_UMAP_CACHE until 2026-10-19, i.e. into the read-only input bundle.
    ("5b", "fig5b_rescue_umap_grouped",
     f"{RESCUE}/temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped.png", ""),
    ("5c", "fig5c_rescue_survival",       f"{RESCUE}/panel3_survival_bars.png", ""),
    # Figure 5d: both retained rescue runs. In Plotting_monoculture/Rescue,
    # run tidy_monoculture_od.py, then plot_monoculture_rescue.py (no arguments).
    ("5d", "fig5d_rescue_monoculture",
     f"{MONO}/Rescue/pooled/rescue_pooled_to12h_big_rescue_temperature_trialunit_sem_errorbar.png",
     "mean of 2 per-replicate means; SEM ACROSS replicates (n=2, 1 d.f.)"),
]


# Supplementals use descriptive names. Sources can be a path,
# ("newest", glob) for timestamped runs, or ("all", glob) for panel groups.
SUPP_SHAP  = "PropertyAnalysis/outputs_shap_pc_property_0611/seed_5132030"
SUPP_SEED  = f"{PIPE}/{SEED}"
SUPP_DESEQ = "R_scripts/Deseq2_pipeline/deseq2_results_GSAF"
KE_OUT     = "PropertyAnalysis/outputs_paper_comparison"
PLL_OUT    = "PropertyAnalysis/outputs_esmc_pll"

SUPPLEMENTAL = [
    # SHAP -- BC head
    ("shap_BC_beeswarm_top10_PCs",      f"{SUPP_SHAP}/BC/shap_beeswarm_top10_PCs.png", ""),
    ("shap_BC_pc_property_heatmap",     f"{SUPP_SHAP}/BC/pc_property_heatmap_top10x10.png", ""),
    # SHAP -- NatFilter decision score
    ("shap_NAT_beeswarm_top10_PCs",     f"{SUPP_SHAP}/NAT_dscore/shap_beeswarm_top10_PCs.png", ""),
    ("shap_NAT_pc_property_heatmap",    f"{SUPP_SHAP}/NAT_dscore/pc_property_heatmap_top10x10.png", ""),

    # Part of main Figure 1a, kept as the render that went into the panel. Deliberately
    # NOT checked: R_scripts/log2fold-toxic-nontoxic.R still reproduces its DATA, but
    # ggplot2 4.x lays type out differently on a fixed ggsave canvas than the version that
    # drew this, so a re-render moves the typography and would read as "stale" forever.
    # Exact reproduction is not required for this panel. EXTERNAL = collector skips it.
    ("fig1a_log2fold-toxic-nontoxic_BC_GSAF", EXTERNAL,
     "kept render, part of Fig 1a; data reproducible via R_scripts/log2fold-toxic-nontoxic.R, "
     "bytes are not"),

    # Read-count and log2FC distributions
    ("dist_read_counts",                "R_scripts/plot_read_count_distribution.png", ""),
    ("dist_log2FC_BC",                  "R_scripts/log2fold-toxic-nontoxic_BC_GSAF.png", ""),
    ("dist_log2FC_meta",                "R_scripts/log2fold-toxic-nontoxic_meta_GSAF.png", ""),
    ("lookalike_toxicity_panels",
     f"{PIPE}/outputs/neighbors_sweep/lookalike_toxicity_panels.png",
     "produced by naturalness_analysis/analyze_lookalike_toxicity.py "
     "(replaced lookalike_toxicity_pies 2026-08-16)"),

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
    ("ke_toxic_vs_nontoxic",
     f"{SUPP_SEED}/outputs_04_LEAH_mpnn/ke_predicted_toxic_vs_nontoxic_BC.png",
     "K+E content, predicted toxic vs nontoxic; Mann-Whitney over individual sequences"),
    # LEAH plate, purple/blue TP-TN palette, truncated at 12 h. Reproduced from:
    #   RFD3/plot_monoculture_rfd3.py --tidy ../LEAH/leah_monoculture_od_tidy.csv
    #     --stem leah_monoculture_to12h_purple --tmax 12 --only single
    #     --toxic-color '#650762' --safe-color '#92A3CD'
    #     --toxic-label 'TP: Toxic' --safe-label 'TN: Nontoxic'
    ("leah_monoculture",
     f"{MONO}/LEAH/leah_monoculture_to12h_purple_class_errorbar.png",
     "SD over 4 wells pooled across both replicates"),

    # Seed sensitivity + 5-class + overlap
    ("seed_sensitivity_pr_curves",
     f"{PIPE}/outputs_model_training_0611/seed_sensitivity_report/pr_curves_bc_seeds.png", ""),
    # Reads the renderer's output, like the other four CMs (:50, :51, :55, :61). It
    # pointed at the PNG inside the gitignored 5class tree until 2026-10-18, so this was
    # the one CM a clone could never refresh even after its counts table was tracked.
    ("natfilter_5class_cm",
     "figures/_renders/cm_playground_nat5.png", ""),
    ("venn_testset_overlap_5seeds",
     f"{PIPE}/outputs/testset_overlap/venn_testset_overlap.png", ""),

    # Untested generated designs: all three libraries on one panel, split by unanimous
    # 5-seed verdict. Producer figures/scripts/panel_untested_score_dist.py, which on
    # 2026-10-15 replaced the three separate single-library densities 05b used to emit.
    ("untested_score_dist",
     "figures/_renders/untested_score_dist.png",
     "BindCraft + BoltzGen + RFdiffusion3 in one 3-panel figure"),

    # UMAP QC. Both share colors.UMAP_DATASET_COLORS with Fig 4a, so a library is the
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

    # Rescue. The per-parent UMAP grids come from 07b --parent each, same producer and
    # viridis-damped palette as Fig 5b -- see the 5b comment for why damped.
    ("rescue_umap_T01A1011",
     f"{RESCUE}/temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped_T01A1011.png",
     ""),
    ("rescue_umap_T01A1470",
     f"{RESCUE}/temp_panels_grouped/viridis/umap_temp_grid_grouped_viridis_damped_T01A1470.png",
     ""),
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
    # The both-arm companion to Figure 1c retains the uninduced control.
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

    # ESM-C pseudo-likelihood baseline. Both written by the same run of
    # PropertyAnalysis/esmc_pll_vs_natfilter.ipynb into a gitignored outputs_* dir, the
    # same arrangement as the SHAP and KE entries above, so --check reports MISSING until
    # the notebook has been run. Unlike those two, the notebook's scored inputs ARE
    # tracked (see .gitignore), so running it needs no GPU -- see FIGURES.md.
    ("pll_auroc_by_generator",
     f"{PLL_OUT}/pll_auroc_by_generator.png",
     "designed-vs-natural AUROC per generator: NatFilter against four training-free "
     "baselines. ESM-C pseudo-likelihood is near-chance on BindCraft (0.53), the class "
     "this pipeline targets, and is beaten by Lys+Glu fraction throughout"),
    ("pll_auroc_and_roc",
     f"{PLL_OUT}/pll_auroc_and_roc.png",
     "the same five scores pooled over all three generators: AUROC with bootstrap CIs "
     "(left) and the ROC curves behind them (right), on matched held-out data. NatFilter "
     "reaches 0.993, ESM-C pseudo-likelihood 0.635, behind both composition baselines"),
]


def _glob(pattern: str):
    """Every match for a repo-relative or absolute glob, newest first."""
    q = Path(pattern)
    hits = (list(q.parent.glob(q.name)) if q.is_absolute() else list(_REPO.glob(pattern)))
    return sorted(hits, key=lambda x: x.stat().st_mtime, reverse=True)


def resolve(src):
    """Resolve source paths from a path, ("newest", glob), or ("all", glob) entry.

    Relative paths use the repo root; absolute paths are preserved.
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
