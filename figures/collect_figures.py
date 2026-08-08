#!/usr/bin/env python
"""
figures/collect_figures.py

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
    python figures/collect_figures.py            # copy into figures/main/
    python figures/collect_figures.py --check    # report only, copy nothing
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

# panel -> (destination stem, source path relative to the repo root, note)
# A source containing "*" is globbed and the NEWEST match wins -- that is how the
# DESeq2 panels work, since every run writes into its own timestamped directory.
EXTERNAL = "EXTERNAL"
PANELS = [
    ("1a", None,                          EXTERNAL, "schematic - assay / study design"),
    ("1b", "fig1b_volcano_T2_M1_vs_M2",
     "R_scripts/Deseq2_pipeline/deseq2_results_GSAF_7k/*/T2_M1_vs_M2_volcano.png",
     "capped + gold-highlighted volcano, NOT volcano_panel_3"),
    ("1c", "fig1c_monoculture_induced",
     "validation/monoculture/Plotting_monoculture/results_trial2/trial2_toxicity3_errorbar.png",
     "3-class variant; swap to trial2_toxicity_errorbar for the 2-class"),
    ("2a", "fig2a_toxicity_by_origin",    f"{PIPE}/outputs/toxicity_by_origin.png", ""),
    ("2b", "fig2b_pca_toxicity_origin",
     f"{PIPE}/outputs/Fig2_PCA_embeddings/pca_combined.png", "written by plot_Fig2_PCA.R"),
    ("3a", None,                          EXTERNAL, "schematic - filter design"),
    ("3b", "fig3b_pr_overlay_matched",
     f"{PIPE}/{SEED}/outputs_01b_crosscheck_toxfilters/pr_overlay_matched_tests.png", ""),
    ("3c", "fig3c_toxfilter_cm",          "figures/cm_playground_tox.png", ""),
    ("3d", "fig3d_natfilter_cm",          "figures/cm_playground_nattest.png", ""),
    ("3e", "fig3e_toxicity_funnel",
     "figures/fig_doublefilter/panels/panel_toxicity_funnel_5seed.png", ""),
    ("4a", None,                          EXTERNAL, "schematic - generated-design eval"),
    ("4b", "fig4b_umap_all5",             f"{PIPE}/outputs/PCA_UMAP/umap_all.png", ""),
    ("4c", "fig4c_natfilter_generated",   "figures/cm_playground_natgen.png", ""),
    ("4d", "fig4d_boltzgen_score_dist",
     f"{PIPE}/outputs/untested_BoltzGen/mean_bc_score_distribution.png", ""),
    ("5a", None,                          EXTERNAL, "schematic - CAR-T transfer"),
    ("5b", "fig5b_leah_cm",               "figures/cm_playground_leah.png", ""),
    ("5c", "fig5c_ke_toxic_vs_nontoxic",
     f"{PIPE}/{SEED}/outputs_04_LEAH_mpnn/ke_predicted_toxic_vs_nontoxic_BC.png", ""),
    ("5d", "fig5d_doublefilter_recovery",
     "figures/fig5_cart/panels/cart_doublefilter_recovery.png", ""),
    ("6a", None,                          EXTERNAL, "schematic - rescue workflow"),
    # 6b is the one panel whose producer writes OUTSIDE the repo: 07c anchors its
    # out_dir to RESCUE_UMAP_CACHE, which lives under TOXFILTER_DATA_ROOT.
    ("6b", "fig6b_rescue_umap_grouped",
     str(RESCUE_UMAP_CACHE.parent / "temp_panels_grouped/umap_temp_grid_grouped_plasma.png"),
     "produced under TOXFILTER_DATA_ROOT, not in the repo"),
    ("6c", "fig6c_rescue_survival",       f"{RESCUE}/panel3_survival_bars.png", ""),
]


def resolve(src: str):
    """Absolute source path, taking the newest match when the pattern globs.

    Sources are repo-relative by default; an absolute path is used as-is, which is how
    the one panel produced under TOXFILTER_DATA_ROOT is reached.
    """
    src_p = Path(src)
    if "*" in src:
        if src_p.is_absolute():
            hits = sorted(src_p.parent.glob(src_p.name),
                          key=lambda q: q.stat().st_mtime, reverse=True)
        else:
            hits = sorted(_REPO.glob(src), key=lambda q: q.stat().st_mtime, reverse=True)
        return hits[0] if hits else None
    p = src_p if src_p.is_absolute() else _REPO / src
    return p if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=_REPO / "figures/main")
    ap.add_argument("--check", action="store_true",
                    help="Report status only; copy nothing. Exits 1 if any panel is "
                         "missing or the copy is older than its source.")
    args = ap.parse_args()

    if not args.check:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    missing, stale, copied, external = [], [], [], []
    print(f"  {'panel':6} {'status':9} destination")
    print(f"  {'-----':6} {'------':9} -----------")
    for panel, stem, src, note in PANELS:
        if src == EXTERNAL:
            external.append(panel)
            print(f"  {panel:6} {'external':9} (drawn outside the repo: {note})")
            continue
        s = resolve(src)
        if s is None:
            missing.append((panel, src))
            print(f"  {panel:6} {'MISSING':9} no source at {src}")
            continue
        dest = args.out_dir / f"{stem}.png"
        is_stale = dest.exists() and dest.stat().st_mtime < s.stat().st_mtime
        if args.check:
            status = "stale" if is_stale else ("ok" if dest.exists() else "not copied")
            if is_stale or not dest.exists():
                stale.append((panel, src))
        else:
            shutil.copy2(s, dest)
            copied.append(panel)
            status = "copied"
        print(f"  {panel:6} {status:9} {dest.name}"
              + (f"   [{note}]" if note else ""))

    print()
    print(f"  {len(copied)} copied, {len(external)} external schematics, "
          f"{len(missing)} missing" + (f", {len(stale)} stale/absent" if args.check else ""))
    for panel, src in missing:
        print(f"    MISSING {panel}: {src}  -- run its producer (see FIGURES.md)")
    if missing or (args.check and stale):
        sys.exit(1)


if __name__ == "__main__":
    main()
