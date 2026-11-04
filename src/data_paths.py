"""Shared external-data paths for training, analysis, and figure reproduction.

Unpack the release bundle as external_data/ beside the checkout and nothing needs setting.
Keep the data elsewhere and TOXFILTER_DATA_ROOT, BITS_TO_BINDERS_DATA and
TOXFILTER_EXTERNAL_DATA override the three roots. Files that sit at a different subpath in
the bundle than on the machine that built them resolve through _bundle_or_lab() below.
See docs/BUNDLE.md for the expected contents.
"""
import os
from pathlib import Path

# ── The checkout itself ──────────────────────────────────────────────────────
# This file sits one level down, in src/, so the repo root is its parent's parent. Scripts
# anywhere in the tree get the root with `from data_paths import REPO`, so none of them has
# to know how deep it is. Moving this file means changing the hop below.
REPO = Path(__file__).resolve().parents[1]

# ── The external delivery root (external_data/) ──────────────────────────────
# Holds the unpacked bundle; paper/docs/BUNDLE.md lists its folders. Defaults to
# external_data/ beside this checkout, the layout BUNDLE.md documents, whether or not it
# exists yet: a missing bundle should name that path and not some unrelated directory that
# happens to sit higher up. The two roots below fall back to subfolders of it.
# Override: export TOXFILTER_EXTERNAL_DATA=/path/to/external_data
# Nothing writes to a path built from this constant. Run output goes to RESCUE_OUT or
# beside the script, but RESCUE_OUT hangs off DATA_ROOT, so it lands inside this
# directory on a machine where the bundle is supplying the data as well.
EXTERNAL_DATA = Path(os.environ.get("TOXFILTER_EXTERNAL_DATA", REPO.parent / "external_data"))


# ── Release rehearsal ────────────────────────────────────────────────────────
# Set TOXFILTER_STRICT_BUNDLE=1 to resolve every path inside the bundle and nowhere else.
# Anything the bundle is missing then fails here, instead of quietly reading a local copy
# that a recipient will not have; on the machine that built the bundle, a rehearsal without
# this flag can only prove the local data exists.
STRICT_BUNDLE = os.environ.get("TOXFILTER_STRICT_BUNDLE", "") not in ("", "0")


# ── Roots (override with env vars) ───────────────────────────────────────────
def _root(env_var: str, local: str, bundle_subdir: str) -> Path:
    """Resolve a data root: the env var, else the local path if it exists, else the bundle.

    The bundle fallback is what lets a clone with external_data/ unpacked beside it run with
    no configuration, while a machine holding the data at `local` keeps reading it from there.
    STRICT_BUNDLE skips `local`, so a rehearsal cannot answer out of it. An explicit env var
    still wins either way, which is how a rehearsal names the bundle it is testing.
    """
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    local_path = Path(local)
    if local_path.exists() and not STRICT_BUNDLE:
        return local_path
    return EXTERNAL_DATA / bundle_subdir


DATA_ROOT = _root(
    "TOXFILTER_DATA_ROOT", "/stor/home/dhc837/ToxFilter_data", "ToxFilter_data")

BITS_TO_BINDERS_DATA = _root(
    "BITS_TO_BINDERS_DATA", "/home/dhc837/bits-to-binders/data", "bits_to_binders_data")

# ── Model bundles ────────────────────────────────────────────────────────────
# Both bundles ship in the repository, so unlike the roots above they are repo-relative
# and no environment variable overrides them.
MODELS_ROOT = REPO / "models/ToxSynFilter_5seeds"
MODELS_5CLASS = REPO / "models/MultiClassNatFilter"

# ── Seeds ────────────────────────────────────────────────────────────────────
# The five seeds trained into MODELS_ROOT. CANONICAL_SEED is the representative one:
# splits_dir() returns its splits when a caller names no seed.
SEEDS = [5132026, 5132027, 5132028, 5132029, 5132030]
CANONICAL_SEED = 5132030


def splits_dir(seed: int = CANONICAL_SEED) -> Path:
    """Directory holding one seed's split CSVs: train, test, sentinel and cluster tables."""
    return DATA_ROOT / f"splits_mfix0611_seed{seed}"


# ── Named inputs ─────────────────────────────────────────────────────────────
CANONICAL_SPLITS = splits_dir()

# Consolidated + ESMC-embedded table from 00_consolidate_data.py, which datestamps its
# output — this filename is the copy that was accepted and trained on.
# BindCraft sequences translate ATG + reference DNA, matching the assay's unconditional
# added start codon; a reference already starting ATG retains the resulting MM prefix.
# Metagenomic sequences retain their native start.
DF_ORIGINAL = DATA_ROOT / "MMseqs2_output/df_original_mfix0603.csv"

# NatFilter's uniref class: 50,000 ESMC-embedded UniRef50 sequences. One of its two natural
# classes, alongside metagenomic; these rows carry no toxicity label.
UNIREF_EMBEDDINGS = DATA_ROOT / "Naturalness_classification/embeddings/uniref50_sample_embeddings.csv"

# Leah / CAR-T cross-kingdom transfer set, both written by prepare_leah_embeddings.py.
# The _no_mpnn file is the control arm: designs whose sequences never passed through MPNN.
LEAH_MPNN_EMBEDDINGS     = DATA_ROOT / "12k_esmc_embeddings_mpnn.csv"
LEAH_NO_MPNN_EMBEDDINGS  = DATA_ROOT / "12k_esmc_embeddings_no_mpnn.csv"
LEAH_RESULTS             = BITS_TO_BINDERS_DATA / "12k_all_results.csv"

# ── Directories under DATA_ROOT that more than one script names ──────────────
# Some CSVs here are symlinks into the sibling embedding folders, made by the bundle's
# setup_links.sh. Scripts glob this directory, so a missing link drops whole libraries from
# a plot or a training set with no error — recreate the links after moving anything.
EMBEDDINGS_PCA_UMAP = DATA_ROOT / "embeddings_PCA_UMAP_mfix"
JOINT_UNTESTED      = DATA_ROOT / "joint_untested_csvs_BC_BG_RF3"

# Each name below is defined twice — a subpath inside the bundle, and an absolute path on
# the machine that built it — and takes whichever exists, bundle first.
# STRICT_BUNDLE above drops the second path, so a missing bundle entry fails here.


def _bundle_or_lab(bundle_subpath: str, local_path: Path | str) -> Path:
    """Return the path inside the bundle, falling back to local_path when it is absent.

    local_path is the absolute location on the machine that built the bundle.
    TOXFILTER_STRICT_BUNDLE disables that fallback.
    """
    bundle = EXTERNAL_DATA / bundle_subpath
    if bundle.exists() or STRICT_BUNDLE:
        return bundle
    return Path(local_path)


# ── Source trees used ONLY by tools/package_for_release.py ──────────────────
# Inputs that live outside both the repo and DATA_ROOT, on the machine that builds the
# bundle. Env-overridable, so the packager carries no absolute paths of its own, and a
# release recipient never needs them.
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
# Stages 00 and 01 need the DARPA-RIDDL campaign tree, so their outputs ship here and a
# reproducer enters at stage 03. Treat this tree as read-only.
RESCUE_INPUTS            = _bundle_or_lab("rescue_inputs",
                                          DATA_ROOT / "bindcraft_rescue_mfix")
RESCUE_MEGA_METADATA     = RESCUE_INPUTS / "mega_metadata_final_design_stats.csv"
RESCUE_DESIGN_INDEX      = RESCUE_INPUTS / "bindcraft_accepted_design_index.csv"
RESCUE_PARENTS_CSV       = RESCUE_INPUTS / "selected_parent_designs.csv"
# Mirror of the two Accepted complexes named by selected_parent_designs.csv, whose
# accepted_pdb_path holds unshipped absolute paths. rescue_lib.resolve_parent_pdb() remaps.
RESCUE_PARENT_STRUCTURES = RESCUE_INPUTS / "parent_structures"
RESCUE_UMAP_CACHE        = _bundle_or_lab(
    "rescue_inputs/T10_combined_final/umap_cache.npz",
    DATA_ROOT / "bindcraft_rescue_mfix_T10/combined_final/umap_cache.npz")

# 09_plot_rescue_temperature_panels.py's violin + AA panels. The *_PRED / *_META tables
# ship; the *_EMB matrices do NOT -- 09 reads its --export-slim tables instead.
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
# Default write sink for the rescue stages that consume EXTERNAL_DATA. The two plotting
# stages (07b, 09) instead write beside their own script.
RESCUE_OUT = DATA_ROOT / "bindcraft_rescue_mfix"

# ── Write sink for standalone runs ───────────────────────────────────────────
# A bare `python 00_cluster_and_split.py` would overwrite the splits MODELS_ROOT
# was trained on, and MMseqs2 runs unseeded so the overwrite is unrecoverable.
# The orchestrator always passes --output-dir, so only bare runs land here.
STANDALONE_SPLITS_SINK = DATA_ROOT / "splits_standalone_run"
