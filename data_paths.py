"""Shared external-data paths for training, analysis, and figure reproduction.

Set TOXFILTER_DATA_ROOT and BITS_TO_BINDERS_DATA for the main data directories.
TOXFILTER_EXTERNAL_DATA sets the delivery root. Inputs that sit at different subpaths
in the lab and bundle layouts resolve themselves via _bundle_or_lab below.
See docs/BUNDLE.md for the expected contents.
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
LEAH_RESULTS             = BITS_TO_BINDERS_DATA / "12k_all_results.csv"

# ── The external delivery root (external_data/) ──────────────────────────────
# Optional: contains BaseSpace/ (NGS refs), rescue_inputs/, and supplemental/.
# Default: sibling of this checkout, or parent of TOXFILTER_DATA_ROOT.
# Override: export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
# READ-ONLY: scripts write under RESCUE_OUT or beside themselves in the repo, never here.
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

# Layout selection: the bundle spelling wins when it is present on disk, otherwise the
# lab path is used. The two layouts put these inputs at different relative subpaths, so
# each name below carries both and resolves itself — no edit is needed to switch.
def _bundle_or_lab(bundle_subpath: str, lab_path: Path | str) -> Path:
    """Return the bundle location if it exists, else the lab location."""
    bundle = EXTERNAL_DATA / bundle_subpath
    return bundle if bundle.exists() else Path(lab_path)


# ── Lab-only source trees, used ONLY by tools/package_for_release.py ─────────
# The packager stages inputs that live outside both the repo and DATA_ROOT. These are
# the only such roots; each is env-overridable so the packager can be pointed at a
# different machine's layout instead of carrying absolute paths in its body.
# Nothing else in the repo reads them, and a release recipient never needs them.
GSAF_ROOT = Path(os.environ.get(
    "TOXFILTER_GSAF_ROOT", "/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun"))

DARPA_BINDCRAFT_ROOT = Path(os.environ.get(
    "TOXFILTER_DARPA_BINDCRAFT_ROOT",
    "/stor/work/Ellington/DougC/DARPA-RIDDL/03_Anti-CRISPRs/BindCraft/SpCas9"))

# Supplies scripts/count_fasta_occurences.py, the NGS per-ID counter that the
# minimap2 drivers call. It lives in a separate lab repo, not in this one.
SIXKLIB_SCRIPTS = Path(os.environ.get(
    "TOXFILTER_6KLIB_SCRIPTS", "/stor/work/Ellington/DougC/6klib/scripts"))

# ── BaseSpace: NGS reference FASTAs (stage 00 + one validation tool) ─────────
GSAF_REFS    = _bundle_or_lab("BaseSpace/FirstToxGSAFrun/References",
                              "/stor/work/Ellington/DougC/BaseSpace/FirstToxGSAFrun/References")
GSAF_REF_7K  = GSAF_REFS / "reference7kLib.fa"      # BindCraft 7k library
GSAF_REF_30K = GSAF_REFS / "reference30kLib.fna"    # metagenomic 30k library

# ── rescue_inputs/: shipped ENTRY POINTS of the rescue pipeline ──────────────
# Stages 00/01/02 need the DARPA-RIDDL campaign tree, so their outputs are
# shipped here instead and a reproducer enters at stage 03. Read-only inputs —
# every rescue stage writes under RESCUE_OUT.
RESCUE_INPUTS            = _bundle_or_lab("rescue_inputs",
                                          DATA_ROOT / "bindcraft_rescue_mfix")
RESCUE_MEGA_METADATA     = RESCUE_INPUTS / "mega_metadata_final_design_stats.csv"
RESCUE_DESIGN_INDEX      = RESCUE_INPUTS / "bindcraft_accepted_design_index.csv"
RESCUE_PARENTS_CSV       = RESCUE_INPUTS / "selected_parent_designs.csv"
# Mirror of the two Accepted complexes named by selected_parent_designs.csv,
# whose accepted_pdb_path column holds unshipped absolute DARPA-RIDDL paths.
# rescue_lib.resolve_parent_pdb() remaps onto this mirror; unused in the lab layout.
RESCUE_PARENT_STRUCTURES = RESCUE_INPUTS / "parent_structures"
RESCUE_UMAP_CACHE        = _bundle_or_lab(
    "rescue_inputs/T10_combined_final/umap_cache.npz",
    DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz")

# 09_plot_rescue_temperature_panels.py's violin + AA-composition panels. The two *_PRED /
# *_META tables ship; the two *_EMB matrices do NOT -- they are 190 MiB of 960-d vectors whose
# only use is one model pass, and 09 reads the tracked slim probability tables it writes with
# --export-slim instead. These names exist so that pass still resolves under either layout.
RESCUE_T10_PRED          = _bundle_or_lab(
    "rescue_inputs/T10_combined_final/doublefilter_predictions.csv",
    DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/doublefilter_predictions.csv")
RESCUE_T10_EMB           = _bundle_or_lab(
    "rescue_inputs/T10_combined_final/combined_embeddings.csv",
    DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/combined_embeddings.csv")
RESCUE_NOFIX_META        = _bundle_or_lab(
    "rescue_inputs/T100_nofix_mpnn_variants/mpnn_variants_metadata.csv",
    DATA_ROOT / "bindcraft_rescue_mfix_T100_nofix/mpnn_variants/mpnn_variants_metadata.csv")
RESCUE_NOFIX_EMB         = _bundle_or_lab(
    "rescue_inputs/T100_nofix_mpnn_variants/mpnn_variants_embeddings.csv",
    DATA_ROOT / "bindcraft_rescue_mfix_T100_nofix/mpnn_variants/mpnn_variants_embeddings.csv")

# ── Write sink for the rescue pipeline ───────────────────────────────────────
# EXTERNAL_DATA is read-only, so every rescue stage default writes here instead.
RESCUE_OUT = DATA_ROOT / "bindcraft_rescue_mfix"

# ── Write sink for standalone runs ───────────────────────────────────────────
# DELIBERATELY NOT a canonical splits_mfix0611_seed<S>/ directory: a bare
# `python 00_cluster_and_split.py` would overwrite the splits models/mfix0611/
# was trained on, and MMseqs2 runs unseeded so the overwrite is unrecoverable.
# The orchestrator always passes --output-dir, so only bare runs land here.
STANDALONE_SPLITS_SINK = DATA_ROOT / "splits_standalone_run"
