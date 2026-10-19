#!/usr/bin/env python3
"""Assemble the M-corrected embedding directory for the five-class NatFilter.

Builds BindCraft from the train/test splits and links the other class inputs.
Requires the archived OLD_EMBED sources; check the paths below before running.
Existing destination files are replaced. This historical recipe performs no
re-embedding; see PROVENANCE.md for the input lineage.
"""
import sys
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import polars as pl

# ==================== CONFIGURATION ====================
sys.path.insert(0, str(_REPO))
from data_paths import DATA_ROOT  # noqa: E402

DATA        = DATA_ROOT
SEED        = 5132026  # any mfix0611 seed: Train+Test union is the same BindCraft set
SPLITS      = DATA / f"splits_mfix0611_seed{SEED}"
# Archived natural-class inputs; update this path for the local archive location.
OLD_EMBED   = Path("/stor/work/Ellington/DougC/ToxicityFilter_archive/ToxFilter_data_archive/embeddings_PCA_UMAP_pre_mfix")
JOINT_MFIX  = DATA / "joint_untested_csvs_BC_BG_RF3"       # m_conditional generated-design re-embeds
OUT         = DATA / "embeddings_PCA_UMAP_mfix"
# =======================================================


def build_bindcraft():
    """GSAF BindCraft class = Train + Test + the withheld sentinels, +source_class.

    The 8 sentinels (4 functional_nontoxic_enzyme_inhibitory constructs and their 4
    same-cluster mates) are withheld from the TOXICITY splits only, so their cluster is
    never split across train/test. They are ordinary library members for every consumer
    of this directory, all of which ask about source/naturalness rather than toxicity:
    the 5-class NatFilter, Fig 4a's UMAP and the neighbours sweep. Leaving them out is
    what silently cut this file from 6,759 to 6,751 on 2026-08-08, which in turn put the
    shipped Fig 4a (rendered the day before, from a 6,759 cache) out of step with its own
    input. Expected output: 6,759 rows.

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
    link(OLD_EMBED / "GSAF_metagenomic.csv",           "GSAF_metagenomic.csv",
         "M-fix is BC-only; byte-identical to mfix splits")
    link(OLD_EMBED / "uniref50_sample_embeddings.csv", "uniref50_sample_embeddings.csv",
         "no Met/M-fix dependence")
    link(JOINT_MFIX / "boltzgen_joint_embeddings.csv",     "boltzgen_joint_embeddings.csv",
         "m_conditional re-embed 2026-06-29")
    link(JOINT_MFIX / "rfdiffusion3_joint_embeddings.csv", "rfdiffusion3_joint_embeddings.csv",
         "m_conditional re-embed 2026-06-29")
    link(JOINT_MFIX / "bindcraft_joint_embeddings.csv",    "bindcraft_joint_embeddings.csv",
         "SKIP_FILE; mirrored for a faithful dir")
    print(f"\nDONE. Set EMBEDDINGS_DIR={OUT} (already the trainer default).")


if __name__ == "__main__":
    main()
