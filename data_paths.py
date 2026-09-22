"""
data_paths.py — Single source of truth for external data paths.

To reproduce this work, set these environment variables:

    export TOXFILTER_DATA_ROOT=/path/to/ToxFilter_data
    export BITS_TO_BINDERS_DATA=/path/to/bits-to-binders/data   # CAR-T results consumers

Expected layout under TOXFILTER_DATA_ROOT:
    splits_mfix0611_seed{5132026..5132030}/      train/test splits (13 CSVs each)
    MMseqs2_output/df_original_mfix0603.csv       consolidated ESMC embeddings
    Naturalness_classification/embeddings/uniref50_sample_embeddings.csv
    12k_esmc_embeddings_mpnn.csv                  Leah transfer dataset (MPNN subset)
    12k_esmc_embeddings_no_mpnn.csv               Leah control (non-MPNN)
    bindcraft_rescue_mfix/                        rescue pipeline inputs/outputs

Defaults above are set for the lab layout. See README_EXTERNAL_DATA.md for the
two-folder delivery layout (comment/uncomment LAB vs BUNDLE lines below).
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
# BindCraft sequences translate ATG + reference DNA, matching the assay's unconditional
# added start codon; a reference already starting ATG retains the resulting MM prefix.
# Metagenomic sequences retain their native start. Do not substitute a pre-mfix table.
DF_ORIGINAL = DATA_ROOT / "MMseqs2_output/df_original_mfix0603.csv"

# The 'natural' class of the NatFilter: 50,000 UniRef50 sequences, ESMC-embedded.
UNIREF_EMBEDDINGS = DATA_ROOT / "Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"

# Leah / CAR-T cross-kingdom transfer set. Both files are written by
# prepare_leah_embeddings.py. _mpnn is where ToxFilter transfers (AUROC 0.77);
# _no_mpnn is the Fig 5 control arm, where it does not (AUROC 0.34, n=2835).
LEAH_MPNN_EMBEDDINGS     = DATA_ROOT / "12k_esmc_embeddings_mpnn.csv"
LEAH_NO_MPNN_EMBEDDINGS  = DATA_ROOT / "12k_esmc_embeddings_no_mpnn.csv"
LEAH_GLOBALID_EMBEDDINGS = DATA_ROOT / "12k_mpnn_global_id_sequence_embeddings.csv"
LEAH_RESULTS             = BITS_TO_BINDERS_DATA / "12k_all_results.csv"

# ── The external delivery root (external_data/) ──────────────────────────────
# Optional: contains BaseSpace/ (NGS refs), rescue_inputs/, and supplemental/.
# Default: sibling of this checkout, or parent of TOXFILTER_DATA_ROOT.
# Override: export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
# READ-ONLY. Nothing in the pipeline may write under EXTERNAL_DATA.
_EXTERNAL_DATA_SIBLING = Path(__file__).resolve().parents[1] / "external_data"
EXTERNAL_DATA = Path(os.environ.get(
    "TOXFILTER_EXTERNAL_DATA",
    _EXTERNAL_DATA_SIBLING if _EXTERNAL_DATA_SIBLING.is_dir() else DATA_ROOT.parent))

# ── Directories under DATA_ROOT that more than one script names ──────────────
# Three of the six CSVs in EMBEDDINGS_PCA_UMAP are joint-embedding symlinks:
# BindCraft, Boltzgen and RFDiffusion3. Delivery setup_links.sh creates them.
# The regular CSVs contain GSAF BindCraft, GSAF metagenomic and UniRef inputs.
# Consumers may skip the untested BindCraft joint file; missing links can omit
# generated libraries from plots, so preserve or recreate these links when relocating.
EMBEDDINGS_PCA_UMAP = DATA_ROOT / "embeddings_PCA_UMAP_mfix"
JOINT_UNTESTED      = DATA_ROOT / "joint_untested_csvs_BC_BG_RF3"

# ═════════════════════════════════════════════════════════════════════════════
# LAYOUT TOGGLE — this checkout is in LAB layout (no external_data/ sibling).
#
# Every constant below has two spellings: LAB (active) and BUNDLE (commented,
# for the delivered two-folder checkout). The subpaths differ, so one root
# cannot serve both. To cut a release: comment each LAB line, uncomment each
# BUNDLE line. Always keep both spellings present.
# ═════════════════════════════════════════════════════════════════════════════

# ── BaseSpace: NGS reference FASTAs (stage 00 + two validation/codon tools) ──
# BUNDLE: GSAF_REFS = EXTERNAL_DATA / "BaseSpace/FirstToxGSAFrun/References"
GSAF_REFS    = Path("/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References")
GSAF_REF_7K  = GSAF_REFS / "reference7kLib.fa"      # BindCraft 7k library
GSAF_REF_30K = GSAF_REFS / "reference30kLib.fna"    # metagenomic 30k library

# ── rescue_inputs/: shipped ENTRY POINTS of the rescue pipeline ──────────────
# Stages 00/01/02 need the DARPA-RIDDL campaign tree, so their outputs are
# shipped here instead and a reproducer enters at stage 03. Read-only inputs —
# every rescue stage writes under RESCUE_OUT.
# BUNDLE: RESCUE_INPUTS = EXTERNAL_DATA / "rescue_inputs"
RESCUE_INPUTS            = DATA_ROOT / "bindcraft_rescue_mfix"
RESCUE_MEGA_METADATA     = RESCUE_INPUTS / "mega_metadata_final_design_stats.csv"
RESCUE_DESIGN_INDEX      = RESCUE_INPUTS / "bindcraft_accepted_design_index.csv"
RESCUE_PARENTS_CSV       = RESCUE_INPUTS / "selected_parent_designs.csv"
# Mirror of the two Accepted complexes named by selected_parent_designs.csv,
# whose accepted_pdb_path column holds unshipped absolute DARPA-RIDDL paths.
# rescue_lib.resolve_parent_pdb() remaps onto this mirror; unused in LAB layout.
RESCUE_PARENT_STRUCTURES = RESCUE_INPUTS / "parent_structures"
# BUNDLE: RESCUE_UMAP_CACHE = RESCUE_INPUTS / "T10_combined_final/umap_cache.npz"
RESCUE_UMAP_CACHE        = DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz"

# ── Write sink for the rescue pipeline ───────────────────────────────────────
# EXTERNAL_DATA is read-only, so every rescue stage default writes here instead.
RESCUE_OUT = DATA_ROOT / "bindcraft_rescue_mfix"

# ── supplemental/: prediction tables for R_scripts/plot_tox_score_dist.R ─────
# BUNDLE: SUPPLEMENTAL = EXTERNAL_DATA / "supplemental"
SUPPLEMENTAL = Path("/stor/work/Ellington/DougC/ToxicityFilter_archive/scratch_20260804")

# ── Write sink for standalone runs ───────────────────────────────────────────
# DELIBERATELY NOT a canonical splits_mfix0611_seed<S>/ directory: a bare
# `python 00_cluster_and_split.py` would overwrite the splits models/mfix0611/
# was trained on, and MMseqs2 runs unseeded so the overwrite is unrecoverable.
# The orchestrator always passes --output-dir, so only bare runs land here.
STANDALONE_SPLITS_SINK = DATA_ROOT / "splits_standalone_run"
