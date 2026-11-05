#!/usr/bin/env python3
"""Assemble the M-corrected embedding directory for the five-class NatFilter.

Builds the two GSAF classes from the train/test splits, which already carry the 960
embedding columns, and links the uniref and generated-design inputs.
Existing destination files are replaced. Nothing is re-embedded here; see
PROVENANCE.md for the input lineage.
"""
import sys
from pathlib import Path

from data_paths import REPO as _REPO


import polars as pl

# ==================== CONFIGURATION ====================
sys.path.insert(0, str(_REPO))
from data_paths import DATA_ROOT, UNIREF_EMBEDDINGS  # noqa: E402

DATA        = DATA_ROOT
SEED        = 5132026  # any of the five seeds: clustering moves rows between train and
                       # test, so each class's Train+Test union is the same either way
SPLITS      = DATA / f"splits_mfix0611_seed{SEED}"
JOINT_MFIX  = DATA / "joint_untested_csvs_BC_BG_RF3"       # generated designs, embedded under the m_conditional start-Met policy
OUT         = DATA / "embeddings_PCA_UMAP_mfix"
# =======================================================


def build_bindcraft():
    """GSAF BindCraft class = Train + Test + the withheld sentinels, +source_class.

    The 8 sentinels (4 functional_nontoxic_enzyme_inhibitory constructs and their 4
    same-cluster mates) are withheld from the TOXICITY splits only, so their cluster is
    never split across train/test. Nothing that reads this directory asks about toxicity,
    so here the sentinels are ordinary library members and must be included.

    Do NOT instead drop sentinel.csv into OUT as its own file -- every consumer globs
    this directory, so it would be picked up as a sixth dataset.
    """
    tr = pl.read_csv(SPLITS / "Train_bindcraft.csv")
    te = pl.read_csv(SPLITS / "Test_bindcraft.csv")
    sn = pl.read_csv(SPLITS / "sentinel.csv")
    if tr.columns != te.columns:
        sys.exit(f"ERROR: Train/Test bindcraft columns differ:\n  {tr.columns}\n  {te.columns}")
    if sn.columns != tr.columns:
        sys.exit(f"ERROR: sentinel/split columns differ:\n  {sn.columns}\n  {tr.columns}")
    bc = pl.concat([tr, te, sn], how="vertical")
    bc = bc.with_columns(pl.lit("bindcraft").alias("source_class"))
    dst = OUT / "GSAF_bindcraft.csv"
    bc.write_csv(dst)
    mm = bc.filter(pl.col("sequence").str.starts_with("MM")).height
    print(f"  GSAF_bindcraft.csv        WRITE  {bc.height:,} rows "
          f"({tr.height:,} train + {te.height:,} test + {sn.height} sentinel), "
          f"{mm} 'MM' starts, +source_class")


def build_metagenomic():
    """GSAF metagenomic class = Train + Test, +source_class.

    No sentinels here: those are BindCraft constructs, withheld only from the toxicity
    splits. The start-Met fix was BindCraft-only, so these rows need no correction.
    """
    tr = pl.read_csv(SPLITS / "Train_metagenomic.csv")
    te = pl.read_csv(SPLITS / "Test_metagenomic.csv")
    if tr.columns != te.columns:
        sys.exit(f"ERROR: Train/Test metagenomic columns differ:\n  {tr.columns}\n  {te.columns}")
    mg = pl.concat([tr, te], how="vertical")
    mg = mg.with_columns(pl.lit("metagenomic").alias("source_class"))
    mg.write_csv(OUT / "GSAF_metagenomic.csv")
    print(f"  GSAF_metagenomic.csv      WRITE  {mg.height:,} rows "
          f"({tr.height:,} train + {te.height:,} test), +source_class")


def link(src: Path, name: str, note: str):
    dst = OUT / name
    if not src.exists():
        sys.exit(f"ERROR: source missing: {src}")
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)
    print(f"  {name:28s}  LINK -> {src}   [{note}]")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Building M-fixed 5-class embeddings dir: {OUT}\n")
    build_bindcraft()
    build_metagenomic()
    link(UNIREF_EMBEDDINGS, "uniref50_sample_embeddings.csv",
         "the uniref embed_all target; no Met/M-fix dependence")
    link(JOINT_MFIX / "boltzgen_joint_embeddings.csv",     "boltzgen_joint_embeddings.csv",
         "m_conditional re-embed 2026-06-29")
    link(JOINT_MFIX / "rfdiffusion3_joint_embeddings.csv", "rfdiffusion3_joint_embeddings.csv",
         "m_conditional re-embed 2026-06-29")
    link(JOINT_MFIX / "bindcraft_joint_embeddings.csv",    "bindcraft_joint_embeddings.csv",
         "SKIP_FILE; mirrored for a faithful dir")
    print(f"\nDONE. Set EMBEDDINGS_DIR={OUT} (already the trainer default).")


if __name__ == "__main__":
    main()
