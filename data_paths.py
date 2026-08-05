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

Every constant below is a *default*. The orchestrator still passes paths explicitly on
the command line, so an orchestrated run does not depend on any of them.

Layout expected under TOXFILTER_DATA_ROOT
-----------------------------------------
    MMseqs2_output/df_original_mfix0603.csv                       consolidated + embedded
    Naturalness_classification/embeddings/uniref50_sample_embeddings.csv
    splits_mfix0611_seed{5132026..5132030}/                       13 CSVs each
    12k_esmc_embeddings_mpnn.csv                                  Leah / CAR-T, Fig 5a-5b
    12k_mpnn_global_id_sequence_embeddings.csv                    Leah / CAR-T, Fig 5c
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
LEAH_GLOBALID_EMBEDDINGS = DATA_ROOT / "12k_mpnn_global_id_sequence_embeddings.csv"
LEAH_RESULTS             = BITS_TO_BINDERS_DATA / "12k_all_results.csv"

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
