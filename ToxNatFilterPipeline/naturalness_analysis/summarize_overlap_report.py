"""
ToxNatFilterPipeline/naturalness_analysis/summarize_overlap_report.py

Reads umap_overlap_report.csv (produced by umap_neighbors_sweep.py) and:
  1. Prints aggregate summary tables describing how each dataset sits relative
     to natural vs synthetic clusters in UMAP space.
  2. Writes filtered subsets of "boundary-crossing" sequences to CSV.

Usage (from repo root or script directory):
    python ToxNatFilterPipeline/naturalness_analysis/summarize_overlap_report.py

    # one replicate of the nn=15 report
    python summarize_overlap_report.py \
        --report-csv .../umap_overlap_report_nn15_rs3.csv --out-suffix _nn15_rs3 --quiet

Inputs:
    ToxNatFilterPipeline/outputs/neighbors_sweep/umap_overlap_report.csv   (default)

Outputs (written next to the input, with --out-suffix appended to each stem):
    synthetic_natural_lookalikes.csv  — BindCraft + Boltzgen seqs with
                                         natural_nn_count >= STRONG_THRESHOLD
    natural_synthetic_lookalikes.csv  — Metagenomic + Uniref50 seqs with
                                         synthetic_nn_count >= STRONG_THRESHOLD

The defaults reproduce the legacy nn=10 files exactly; the suffix exists so the nn=15
replicates can be written alongside them without overwriting anything.
"""

import argparse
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

REPORT_CSV = _find_repo_root() / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep" / "umap_overlap_report.csv"
OUT_DIR    = REPORT_CSV.parent

NATURAL   = ["Metagenomically mined", "Uniref50 (control)"]
SYNTHETIC = ["BindCraft", "Boltzgen", "RFDiffusion3"]

STRONG_THRESHOLD = 8  # "almost all neighbors are cross-class"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-csv", type=Path, default=REPORT_CSV,
                    help="Overlap report to summarise (default: the legacy nn=10 CSV).")
    ap.add_argument("--out-suffix", default="",
                    help="Appended to both output stems, e.g. '_nn15_rs3'. Empty (default) "
                         "overwrites the legacy unsuffixed lookalike CSVs.")
    ap.add_argument("--quiet", action="store_true",
                    help="Skip summary tables 1-6; write the CSVs and the section-7 counts "
                         "only. Use when looping over replicates.")
    args = ap.parse_args()

    report_csv = args.report_csv
    out_dir = report_csv.parent
    df = pl.read_csv(report_csv)
    print(f"Loaded {len(df):,} rows from {report_csv}\n")

    if not args.quiet:
        _print_tables(df)
    _write_lookalikes(df, out_dir, args.out_suffix)


def _print_tables(df: pl.DataFrame) -> None:
    # ── 1. row counts per source dataset ──────────────────────────────────────
    print("=" * 70)
    print("1) ROW COUNTS PER SOURCE DATASET")
    print("=" * 70)
    print(df.group_by("source_dataset").len().sort("source_dataset"))

    # ── 2. how often each dataset crosses the natural/synthetic boundary ──────
    print("\n" + "=" * 70)
    print("2) % OF EACH DATASET WITH >=1 CROSS-CLASS NEIGHBOR (of 10)")
    print("=" * 70)
    print(
        df.group_by("source_dataset")
          .agg([
              pl.len().alias("n_total"),
              pl.col("crosses_natural_synthetic_boundary").sum().alias("n_cross"),
          ])
          .with_columns(
              (pl.col("n_cross") / pl.col("n_total") * 100).round(1).alias("pct_cross")
          )
          .sort("source_dataset")
    )

    # ── 3. how "natural-looking" each synthetic generator is ──────────────────
    print("\n" + "=" * 70)
    print("3) NATURAL-NEIGHBOR DISTRIBUTION FOR SYNTHETIC SOURCES")
    print("   higher mean / more high-count rows = generator looks more natural")
    print("=" * 70)
    syn = df.filter(pl.col("source_dataset").is_in(SYNTHETIC))
    print(
        syn.group_by("source_dataset")
           .agg([
               pl.col("natural_nn_count").mean().round(2).alias("mean_nat_nn"),
               pl.col("natural_nn_count").median().alias("median_nat_nn"),
               (pl.col("natural_nn_count") >= 5).sum().alias("n_majority_natural"),
               (pl.col("natural_nn_count") >= STRONG_THRESHOLD).sum().alias("n_almost_all_natural"),
           ])
           .sort("source_dataset")
    )

    # ── 4. how "synthetic-looking" each natural source is ─────────────────────
    print("\n" + "=" * 70)
    print("4) SYNTHETIC-NEIGHBOR DISTRIBUTION FOR NATURAL SOURCES")
    print("=" * 70)
    nat = df.filter(pl.col("source_dataset").is_in(NATURAL))
    print(
        nat.group_by("source_dataset")
           .agg([
               pl.col("synthetic_nn_count").mean().round(3).alias("mean_syn_nn"),
               pl.col("synthetic_nn_count").median().alias("median_syn_nn"),
               (pl.col("synthetic_nn_count") >= 1).sum().alias("n_any_synthetic"),
               (pl.col("synthetic_nn_count") >= STRONG_THRESHOLD).sum().alias("n_majority_synthetic"),
           ])
           .sort("source_dataset")
    )

    # ── 5. which natural class each synthetic drifts toward ───────────────────
    print("\n" + "=" * 70)
    print("5) WHEN A SYNTHETIC SEQ HAS NATURAL NEIGHBORS — WHICH NATURAL?")
    print("=" * 70)
    syn_cross = df.filter(
        pl.col("source_dataset").is_in(SYNTHETIC) &
        (pl.col("natural_nn_count") > 0)
    )
    print(
        syn_cross.group_by("source_dataset")
                 .agg([
                     pl.len().alias("n_with_nat_neighbor"),
                     pl.col("nn_Metagenomically_mined").sum().alias("total_meta_neighbors"),
                     pl.col("nn_Uniref50_control").sum().alias("total_uniref_neighbors"),
                 ])
                 .with_columns(
                     (pl.col("total_meta_neighbors") /
                      (pl.col("total_meta_neighbors") + pl.col("total_uniref_neighbors")) * 100
                     ).round(1).alias("pct_meta_of_nat")
                 )
                 .sort("source_dataset")
    )

    # ── 6. which synthetic class each natural drifts toward ───────────────────
    print("\n" + "=" * 70)
    print("6) WHEN A NATURAL SEQ HAS SYNTHETIC NEIGHBORS — WHICH SYNTHETIC?")
    print("=" * 70)
    nat_cross = df.filter(
        pl.col("source_dataset").is_in(NATURAL) &
        (pl.col("synthetic_nn_count") > 0)
    )
    print(
        nat_cross.group_by("source_dataset")
                 .agg([
                     pl.len().alias("n_with_syn_neighbor"),
                     pl.col("nn_BindCraft").sum().alias("BC_neighbors"),
                     pl.col("nn_Boltzgen").sum().alias("Boltz_neighbors"),
                     pl.col("nn_RFDiffusion3").sum().alias("RFD3_neighbors"),
                 ])
                 .sort("source_dataset")
    )


def _write_lookalikes(df: pl.DataFrame, out_dir: Path, suffix: str = "") -> None:
    # ── 7. save filtered subsets ──────────────────────────────────────────────
    syn_lookalikes = (
        df.filter(
            pl.col("source_dataset").is_in(["BindCraft", "Boltzgen"]) &
            (pl.col("natural_nn_count") >= STRONG_THRESHOLD)
        )
        .select([
            "seq_id", "source_dataset", "natural_nn_count",
            "nn_Metagenomically_mined", "nn_Uniref50_control",
            "nn_BindCraft", "nn_Boltzgen", "nn_RFDiffusion3",
            "umap1", "umap2",
        ])
        .sort(["natural_nn_count", "source_dataset"], descending=[True, False])
    )
    syn_path = out_dir / f"synthetic_natural_lookalikes{suffix}.csv"
    syn_lookalikes.write_csv(syn_path)

    nat_lookalikes = (
        df.filter(
            pl.col("source_dataset").is_in(NATURAL) &
            (pl.col("synthetic_nn_count") >= STRONG_THRESHOLD)
        )
        .select([
            "seq_id", "source_dataset", "synthetic_nn_count",
            "nn_BindCraft", "nn_Boltzgen", "nn_RFDiffusion3",
            "nn_Metagenomically_mined", "nn_Uniref50_control",
            "umap1", "umap2",
        ])
        .sort(["synthetic_nn_count", "source_dataset"], descending=[True, False])
    )
    nat_path = out_dir / f"natural_synthetic_lookalikes{suffix}.csv"
    nat_lookalikes.write_csv(nat_path)

    print("\n" + "=" * 70)
    print(f"7) SAVED FILTERED SUBSETS (threshold: nn_count >= {STRONG_THRESHOLD})")
    print("=" * 70)
    print(f"  {syn_path}")
    print(f"    {len(syn_lookalikes):,} rows — synthetic seqs sitting in natural space")
    print(syn_lookalikes.group_by("source_dataset").len().sort("source_dataset"))
    print(f"\n  {nat_path}")
    print(f"    {len(nat_lookalikes):,} rows — natural seqs sitting in synthetic space")
    print(nat_lookalikes.group_by("source_dataset").len().sort("source_dataset"))


if __name__ == "__main__":
    main()
