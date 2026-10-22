"""Summarize UMAP neighborhoods and export natural/synthetic lookalike sets.

A lookalike is a sequence with at least STRONG_THRESHOLD of its 10 UMAP neighbors in the
opposite class. Reads one umap_overlap_report_<run>.csv and writes the two lookalike CSVs
beside it. Pass --report-csv and --out-suffix together: the suffix is not read from the
input name, so a mismatch overwrites another run's output.
"""

import argparse
from pathlib import Path


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import polars as pl

# The canonical report: UMAP n_neighbors=15, replicate seed 0.
# REPORT_CSV and DEFAULT_SUFFIX must always name the same run.
DEFAULT_SUFFIX = "_nn15_rs0"
REPORT_CSV = (_REPO / "ToxNatFilterPipeline" / "outputs" / "neighbors_sweep"
              / f"umap_overlap_report{DEFAULT_SUFFIX}.csv")
OUT_DIR    = REPORT_CSV.parent

NATURAL   = ["Metagenomically mined", "Uniref50 (control)"]
SYNTHETIC = ["BindCraft", "Boltzgen", "RFDiffusion3"]

STRONG_THRESHOLD = 8  # a lookalike has >=8 of its 10 UMAP neighbors in the other class


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-csv", type=Path, default=REPORT_CSV,
                    help=f"Overlap report to summarise (default: the canonical "
                         f"{DEFAULT_SUFFIX} report).")
    ap.add_argument("--out-suffix", default=DEFAULT_SUFFIX,
                    help=f"Appended to both output stems, e.g. '_nn15_rs3'. Default "
                         f"'{DEFAULT_SUFFIX}' matches the default report; pass BOTH when "
                         f"summarising another seed. '' writes the legacy unsuffixed names.")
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
    # The synthetic export selects BindCraft and Boltzgen rows only, so RFDiffusion3
    # never appears in it -- but its neighbors still count toward synthetic_nn_count.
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
