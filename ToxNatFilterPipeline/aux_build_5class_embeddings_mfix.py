#!/usr/bin/env python3
"""
Assemble an M-fixed embeddings directory for the 5-class NatFilter trainer.

HISTORICAL — this script built embeddings_PCA_UMAP_mfix, which now exists and is the
only embeddings dir. On 2026-08-04 the pre-M-fix source dir was archived to
  ToxicityFilter_archive/ToxFilter_data_archive/embeddings_PCA_UMAP_pre_mfix/
and the two files this script used to symlink from it (GSAF_metagenomic.csv,
uniref50_sample_embeddings.csv) were moved into OUT as real files. Re-running this
script therefore requires restoring OLD_EMBED from the archive first. Kept as the
build recipe / provenance record.

02_train_natfilter_5class.py loads every CSV in EMBEDDINGS_DIR (except SKIP_FILE)
and maps each to a source_class. The original dir predated the M-fix:
  - GSAF_bindcraft.csv was embedded before the start-codon collapse fix (0 'MM'
    starts vs 127 in the M-fixed splits), and
  - boltzgen/rfdiffusion3 joint embeddings were embedded with no Met handling
    (~20-30% of sequences start with M) instead of the m_conditional convention.

This script writes a parallel _mfix dir that repoints those two class inputs to
their corrected sources, and reuses the classes the M-fix does not touch:

  bindcraft      REBUILT  from splits_mfix0611_seed<SEED> Train+Test (M-fixed, +source_class)
  metagenomic    reuse    old GSAF_metagenomic.csv        (M-fix is BC-only; byte-identical)
  uniref         reuse    old uniref50_sample_embeddings.csv
  boltzgen       repoint  joint_untested_csvs_BC_BG_RF3/  (m_conditional re-embed, 2026-06-29)
  rfdiffusion3   repoint  joint_untested_csvs_BC_BG_RF3/
  bindcraft_joint (SKIP)  joint_untested_csvs_BC_BG_RF3/  (mirrored; skipped by the trainer)

Reused/repointed files are symlinked (no copy); only GSAF_bindcraft.csv is a real
write (~84 MB). CPU/IO only — no GPU, no re-embedding.

After running, point the trainer at OUT:
    python 02_train_natfilter_5class.py --embeddings-dir <OUT>
(02_train_natfilter_5class.py's defaults already point here.)
"""
import sys
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")



import polars as pl

# ==================== CONFIGURATION ====================
sys.path.insert(0, str(_find_repo_root()))
from data_paths import DATA_ROOT  # noqa: E402

DATA        = DATA_ROOT
SEED        = 5132026  # any mfix0611 seed: Train+Test union is the same BindCraft set
SPLITS      = DATA / f"splits_mfix0611_seed{SEED}"
# Pre-M-fix source dir, ARCHIVED 2026-08-04 (see module docstring). Restore it from the
# archive before re-running; it no longer exists under DATA.
OLD_EMBED   = Path("/stor/work/Ellington/DougC/ToxicityFilter_archive/ToxFilter_data_archive/embeddings_PCA_UMAP_pre_mfix")
JOINT_MFIX  = DATA / "joint_untested_csvs_BC_BG_RF3"       # m_conditional generated-design re-embeds
OUT         = DATA / "embeddings_PCA_UMAP_mfix"
# =======================================================


def build_bindcraft():
    """GSAF BindCraft class = union of the M-fixed Train/Test bindcraft splits, +source_class."""
    tr = pl.read_csv(SPLITS / "Train_bindcraft.csv")
    te = pl.read_csv(SPLITS / "Test_bindcraft.csv")
    if tr.columns != te.columns:
        sys.exit(f"ERROR: Train/Test bindcraft columns differ:\n  {tr.columns}\n  {te.columns}")
    bc = pl.concat([tr, te], how="vertical")
    bc = bc.with_columns(pl.lit("bindcraft").alias("source_class"))
    dst = OUT / "GSAF_bindcraft.csv"
    bc.write_csv(dst)
    mm = bc.filter(pl.col("sequence").str.starts_with("MM")).height
    print(f"  GSAF_bindcraft.csv        WRITE  {bc.height:,} rows "
          f"({tr.height:,} train + {te.height:,} test), {mm} 'MM' starts, +source_class")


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
