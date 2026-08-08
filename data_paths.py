"""
data_paths.py — single source of truth for data that lives OUTSIDE the repo.

Why this exists
---------------
Splits, embeddings and the consolidated `df_original` table are far too large to
version, so they sit outside the checkout. Before this module every script carried
its own absolute `/stor/home/dhc837/...` literal, and they drifted: five of them
pointed at split directories that no longer existed, so the scripts crashed when run
standalone (they only worked because `orchestrate_seed_sensitivity.py` overrode every
path on the command line).

Anyone reproducing this work on another machine sets ONE environment variable instead
of editing ten files:

    export TOXFILTER_DATA_ROOT=/path/to/ToxFilter_data
    export BITS_TO_BINDERS_DATA=/path/to/bits-to-binders/data   # only for 04 / 04b

The two variables above are the whole configuration for a delivery unpacked as the
two-folder layout README_EXTERNAL_DATA.md describes. A third is needed only if you
move ToxFilter_data away from its siblings (BaseSpace/, rescue_inputs/, supplemental/):

    export TOXFILTER_EXTERNAL_DATA=/path/to/external_data

Every constant below is a *default*. The orchestrator still passes paths explicitly on
the command line, so an orchestrated run does not depend on any of them.

Layout expected under TOXFILTER_DATA_ROOT
-----------------------------------------
    MMseqs2_output/df_original_mfix0603.csv                       consolidated + embedded
    Naturalness_classification/embeddings/uniref50_sample_embeddings.csv
    splits_mfix0611_seed{5132026..5132030}/                       13 CSVs each
    12k_esmc_embeddings_mpnn.csv                                  Leah / CAR-T, Fig 5b-5c
    12k_esmc_embeddings_no_mpnn.csv                               Leah / CAR-T control arm
    12k_mpnn_global_id_sequence_embeddings.csv                    Leah / CAR-T, unused variant
"""
import os
from pathlib import Path

# ── Roots (override with env vars) ───────────────────────────────────────────
DATA_ROOT = Path(os.environ.get(
    "TOXFILTER_DATA_ROOT", "/stor/home/dhc837/ToxFilter_data"))

BITS_TO_BINDERS_DATA = Path(os.environ.get(
    "BITS_TO_BINDERS_DATA", "/home/dhc837/bits-to-binders/data"))

# ── Seeds ────────────────────────────────────────────────────────────────────
# The 5 canonical seeds trained into models/mfix0611/. CANONICAL_SEED is the
# representative seed used by single-seed panels and by every standalone default
# below; it matches the representative seed named in FIGURES.md.
SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
CANONICAL_SEED = 5132030


def splits_dir(seed: int = CANONICAL_SEED) -> Path:
    """Directory holding the 13 split CSVs for one seed."""
    return DATA_ROOT / f"splits_mfix0611_seed{seed}"


# ── Named inputs ─────────────────────────────────────────────────────────────
CANONICAL_SPLITS = splits_dir()

# Consolidated + ESMC-embedded table written by 00_consolidate_data.py.
# 'mfix0603' carries the BindCraft start-codon (MM -> M) fix; do not substitute a
# pre-mfix df_original here.
DF_ORIGINAL = DATA_ROOT / "MMseqs2_output/df_original_mfix0603.csv"

# The 'natural' class of the NatFilter: 50,000 UniRef50 sequences, ESMC-embedded.
UNIREF_EMBEDDINGS = DATA_ROOT / "Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"

# Leah / CAR-T cross-kingdom transfer set.
LEAH_MPNN_EMBEDDINGS     = DATA_ROOT / "12k_esmc_embeddings_mpnn.csv"
# The mpnn_used == False complement, written by prepare_leah_embeddings.py alongside the
# _mpnn split. It produces outputs_04_LEAH_no_mpnn, the control arm for Fig 5: the MPNN
# subset is where ToxFilter transfers (AUROC 0.77); this one is where it does not
# (AUROC 0.34, n=2835). Restored to DATA_ROOT on 2026-08-08 -- it had been left behind in
# ToxicityFilter_archive/ToxFilter_data_archive/, so the panel was unreproducible from a
# clean checkout even though its generator was fine.
LEAH_NO_MPNN_EMBEDDINGS  = DATA_ROOT / "12k_esmc_embeddings_no_mpnn.csv"
LEAH_GLOBALID_EMBEDDINGS = DATA_ROOT / "12k_mpnn_global_id_sequence_embeddings.csv"
LEAH_RESULTS             = BITS_TO_BINDERS_DATA / "12k_all_results.csv"

# ── The external delivery root (external_data/) ──────────────────────────────
# external_data/ ships three trees that neither TOXFILTER_DATA_ROOT nor
# BITS_TO_BINDERS_DATA names, because they are SIBLINGS of ToxFilter_data rather
# than children of it: BaseSpace/ (NGS reference FASTAs), rescue_inputs/ (the only
# route into the rescue pipeline) and supplemental/ (R prediction tables).
#
# Default: the external_data/ sibling of this checkout — the two-folder layout
# README_EXTERNAL_DATA.md documents — falling back to the parent of DATA_ROOT when
# no such sibling exists (a checkout kept apart from its data).
# Export TOXFILTER_EXTERNAL_DATA only if you relocate ToxFilter_data on its own.
#
# Deliberately keyed off whether the sibling EXISTS, never off whether
# TOXFILTER_DATA_ROOT is exported: exporting that variable to the value it already
# defaults to is a no-op for DATA_ROOT, and must stay a no-op here too.
#
# READ-ONLY. Nothing in the pipeline may write under EXTERNAL_DATA.
_EXTERNAL_DATA_SIBLING = Path(__file__).resolve().parents[1] / "external_data"
EXTERNAL_DATA = Path(os.environ.get(
    "TOXFILTER_EXTERNAL_DATA",
    _EXTERNAL_DATA_SIBLING if _EXTERNAL_DATA_SIBLING.is_dir() else DATA_ROOT.parent))

# ── Directories under DATA_ROOT that more than one script names ──────────────
# 5 scripts hardcoded embeddings_PCA_UMAP_mfix and 2 hardcoded the joint dir.
# Four of the six CSVs in EMBEDDINGS_PCA_UMAP are symlinks created by
# external_data/setup_links.sh; the loaders glob this directory, so a bundle where
# setup_links.sh was skipped silently trains/plots on 2 classes instead of 5.
EMBEDDINGS_PCA_UMAP = DATA_ROOT / "embeddings_PCA_UMAP_mfix"
JOINT_UNTESTED      = DATA_ROOT / "joint_untested_csvs_BC_BG_RF3"

# ═════════════════════════════════════════════════════════════════════════════
# LAYOUT TOGGLE — this checkout is in LAB layout (no external_data/ sibling).
#
# Each constant below has two spellings: the LAB one (active here) and the
# BUNDLE one (commented, active in the delivered two-folder checkout). They are
# NOT the same subpaths — the
# bundle renames things (rescue_inputs/ vs bindcraft_rescue_mfix/), which is why
# a single EXTERNAL_DATA root cannot serve both.
#
# To cut an external / GitHub release from the canonical checkout: comment the
# LAB line and uncomment the BUNDLE line, for every constant in this section.
# Keep both spellings present in both checkouts so the swap stays a one-line
# comment toggle and neither side forgets what the other points at.
# ═════════════════════════════════════════════════════════════════════════════

# ── BaseSpace: NGS reference FASTAs (stage 00 + two validation/codon tools) ──
# BUNDLE: GSAF_REFS = EXTERNAL_DATA / "BaseSpace/FirstToxGSAFrun/References"
GSAF_REFS    = Path("/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References")
GSAF_REF_7K  = GSAF_REFS / "reference7kLib.fa"      # BindCraft 7k library
GSAF_REF_30K = GSAF_REFS / "reference30kLib.fna"    # metagenomic 30k library

# ── rescue_inputs/: the shipped ENTRY POINTS of the rescue pipeline ──────────
# Stages 00/01/02 are not reproducible from the bundle (they need the DARPA-RIDDL
# campaign tree), so their OUTPUTS are shipped here and a reproducer enters at 03.
# These are inputs only — every rescue stage still WRITES under RESCUE_OUT.
# BUNDLE: RESCUE_INPUTS = EXTERNAL_DATA / "rescue_inputs"
RESCUE_INPUTS            = DATA_ROOT / "bindcraft_rescue_mfix"
RESCUE_MEGA_METADATA     = RESCUE_INPUTS / "mega_metadata_final_design_stats.csv"
RESCUE_DESIGN_INDEX      = RESCUE_INPUTS / "bindcraft_accepted_design_index.csv"
RESCUE_PARENTS_CSV       = RESCUE_INPUTS / "selected_parent_designs.csv"
# The two Accepted complexes selected_parent_designs.csv points at. Its
# accepted_pdb_path column stores absolute DARPA-RIDDL paths that are NOT shipped;
# rescue_lib.resolve_parent_pdb() maps them onto this mirror. In the LAB layout the
# recorded paths resolve directly and this mirror is never consulted.
RESCUE_PARENT_STRUCTURES = RESCUE_INPUTS / "parent_structures"
# BUNDLE: RESCUE_UMAP_CACHE = RESCUE_INPUTS / "T10_combined_final/umap_cache.npz"
RESCUE_UMAP_CACHE        = DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz"

# ── Write sink for the rescue pipeline ───────────────────────────────────────
# EXTERNAL_DATA is READ-ONLY, so rescue stages must never write under it. Every
# stage default routes through here instead.
RESCUE_OUT = DATA_ROOT / "bindcraft_rescue_mfix"

# ── supplemental/: prediction tables for R_scripts/plot_tox_score_dist.R ─────
# BUNDLE: SUPPLEMENTAL = EXTERNAL_DATA / "supplemental"
SUPPLEMENTAL = Path("/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804")

# ── Write sink for standalone runs ───────────────────────────────────────────
# DELIBERATELY NOT a canonical splits_mfix0611_seed<S>/ directory.
#
# 00_cluster_and_split.py WRITES its output dir. If that default pointed at a
# canonical split, a stray `python 00_cluster_and_split.py` would overwrite the exact
# splits every model in models/mfix0611/ was trained on — and because MMseqs2 runs
# unseeded, the overwrite would not even reproduce them. The orchestrator always
# passes --output-dir explicitly, so this sink is only ever used by a bare run.
#
# Same protective convention as the model write-defaults in 01/02 (see FIGURES.md).
STANDALONE_SPLITS_SINK = DATA_ROOT / "splits_standalone_run"
