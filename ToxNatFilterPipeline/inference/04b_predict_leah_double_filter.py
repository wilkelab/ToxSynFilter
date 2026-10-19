"""Apply the BC ToxFilter and NatFilter to Leah 12k MPNN embeddings.

NatFilter defaults to the RELAXED rule (ratio 0.2, natural when P(bindcraft) <= 0.8), so
--output-dir gains a `_natrelaxed` suffix. Pass --nat-threshold 0 for plain argmax.

Writes predictions.csv, bundle_summary.csv, and recovery counts when labels exist.
figures/scripts/cart_doublefilter_recovery.py uses these predictions for Figure 4e.
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")

import polars as pl

sys.path.insert(0, str(_REPO))

# Reuse the shared bundle-loading and prediction helpers.
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
from rescue_lib import (  # noqa: E402
    NAT_RATIO_DEFAULT, apply_nat_ratio, load_bundle, nat_out_suffix, predict_class,
    predict_proba_class,
    predict_scores, threshold_from_bundle,
)

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent

# Use the same Leah MPNN embeddings as stage 04 and the orchestrator.
from data_paths import LEAH_MPNN_EMBEDDINGS, LEAH_RESULTS   # noqa: E402
EMBEDDINGS_CSV = str(LEAH_MPNN_EMBEDDINGS)
RESULTS_CSV = str(LEAH_RESULTS)

BC_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")

NAT_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/natfilter_pca20.pkl")

# Figure 4e renderers consume this output directory.
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_04b_LEAH_mpnn_DoubleFilter")
ID_COL = "global_id"
LABEL_COL = "leah_12k_detected"
TWIST_COL = "leah_12k_twist_dna_detected"
N_EMBED_DIMS = 960
BC_PRECISION_TARGET = 0.75

LABEL_MAP = {True: 0, False: 1, "true": 0, "false": 1, "True": 0, "False": 1}

NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
META_IDX = 1
BC_IDX = 0
# =======================================================


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default=EMBEDDINGS_CSV)
    p.add_argument("--results-csv", default=RESULTS_CSV)
    p.add_argument("--bc-bundle", default=BC_BUNDLE_PATH)
    p.add_argument("--nat-bundle", default=NAT_BUNDLE_PATH)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--bc-precision-target", type=float, default=BC_PRECISION_TARGET)
    p.add_argument("--no-twist-filter", action="store_true")
    p.add_argument("--nat-threshold", type=float, default=NAT_RATIO_DEFAULT,
                   help="Relaxed NatFilter ratio threshold. 0.2 (default): a bindcraft call becomes natural when P(bindcraft) <= 0.8. Pass 0 for plain per-seed argmax. Any value > 0 suffixes the output dir with `_natrelaxed`. ")
    return p.parse_args()


def main():
    args = parse_args()
    # Nothing in the output records which rule produced it except the directory name.
    if args.nat_threshold:
        args.output_dir = str(args.output_dir).rstrip("/") + nat_out_suffix(args.nat_threshold)
        print(f"NatFilter: relaxed at {args.nat_threshold} "
              f"-> {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

    print(f"Loading BC ToxFilter bundle: {args.bc_bundle}")
    bc_bundle = load_bundle(args.bc_bundle)
    bc_threshold = threshold_from_bundle(bc_bundle, args.bc_precision_target)
    print(f"  model={bc_bundle.get('model_name')}  n_pca={bc_bundle.get('n_pca')}  "
          f"threshold@P{int(args.bc_precision_target * 100)}={bc_threshold:.6f}")

    print(f"Loading NatFilter bundle: {args.nat_bundle}")
    nat_bundle = load_bundle(args.nat_bundle)
    print(f"  classes={nat_bundle.get('classes')}  meta_idx={nat_bundle.get('meta_idx')}")

    print(f"\nLoading embeddings: {args.embeddings}")
    df = pl.read_csv(args.embeddings, ignore_errors=True)
    print(f"  {len(df):,} rows")

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        sys.exit(f"Missing embedding columns, first: {missing[0]}")
    if ID_COL not in df.columns:
        sys.exit(f"ID column '{ID_COL}' not found")

    if not args.no_twist_filter:
        if TWIST_COL not in df.columns:
            results = pl.read_csv(args.results_csv, ignore_errors=True).select([ID_COL, TWIST_COL])
            df = df.join(results, on=ID_COL, how="left")
            print(f"  Joined '{TWIST_COL}' from {args.results_csv}")
        if TWIST_COL in df.columns:
            before = len(df)
            df = df.filter(pl.col(TWIST_COL).cast(pl.Utf8).str.to_lowercase() == "true")
            print(f"  Twist filter: {len(df):,} / {before:,} kept")

    n_total = len(df)
    print(f"  Scoring {n_total:,} sequences")

    has_label = LABEL_COL in df.columns
    if has_label:
        mapped = [LABEL_MAP.get(v, v) for v in df[LABEL_COL].to_list()]
        df = df.with_columns(pl.Series("label", mapped, dtype=pl.Int8))
        n_recovered = int((df["label"] == 0).sum())
        n_not = int((df["label"] == 1).sum())
        print(f"  Labels: {n_recovered} recovered (0) / {n_not} not-recovered (1)")
    else:
        print(f"  WARNING: '{LABEL_COL}' not found — no recovery breakdown in barplot")

    X = df.select(feature_cols).to_numpy()

    print("\nRunning predictions ...")
    bc_scores = predict_scores(bc_bundle, X)
    pred_tox_bc = (bc_scores >= bc_threshold).astype(int)
    # Base call from predict() (OvO voting), NOT proba.argmax -- see rescue_lib.apply_nat_ratio.
    pred_nat = predict_class(nat_bundle, X)
    if args.nat_threshold:
        pred_nat = apply_nat_ratio(predict_proba_class(nat_bundle, X), pred_nat,
                                   args.nat_threshold)
    # metagenomic OR uniref -- both are natural sources, so naturalness is "not
    # BindCraft" rather than "metagenomic". On this CAR-T set 2,692 sequences are
    # uniref-called, so the distinction moves the panel.
    natfilter_pass = pred_nat != BC_IDX

    n_nontox = int((pred_tox_bc == 0).sum())
    n_natural = int(natfilter_pass.sum())
    n_both = int(((pred_tox_bc == 0) & natfilter_pass).sum())
    print(f"  Predicted nontoxic:          {n_nontox:,} / {n_total:,}")
    print(f"  Predicted natural (meta+uniref): {n_natural:,} / {n_total:,}")
    print(f"  Both pass (double filter):   {n_both:,} / {n_total:,}")

    nat_str_map = {i: c for i, c in enumerate(NAT_CLASSES)}
    results = df.with_columns([
        pl.Series("bc_tox_score", bc_scores.tolist()),
        pl.Series("pred_tox_bcmodel", pred_tox_bc.tolist()),
        pl.Series("pred_nat", pred_nat.tolist()),
        pl.Series("pred_nat_str", [nat_str_map[p] for p in pred_nat]),
        pl.Series("natfilter_pass", natfilter_pass.tolist()),
    ])

    # Assign venn_region label
    def venn_region(row):
        nt = row["pred_tox_bcmodel"] == 0
        nat = row["natfilter_pass"]
        if nt and nat:
            return "both"
        if nt:
            return "nontoxic_only"
        if nat:
            return "natural_only"
        return "neither"

    results = results.with_columns(
        pl.struct(["pred_tox_bcmodel", "natfilter_pass"])
        .map_elements(venn_region, return_dtype=pl.Utf8)
        .alias("venn_region")
    )

    # Print per-region recovery summary
    print("\nVenn region summary:")
    for region in ["both", "nontoxic_only", "natural_only", "neither"]:
        sub = results.filter(pl.col("venn_region") == region)
        n = len(sub)
        if has_label and n > 0:
            nr = sub.filter(pl.col("label") == 0).height
            rate = nr / n
            print(f"  {region:20s}: n={n:5,}  recovery={nr}/{n} ({rate:.1%})")
        else:
            print(f"  {region:20s}: n={n:5,}")

    print(f"\nSaving outputs to {args.output_dir}/")

    # Predictions CSV
    save_cols = [ID_COL]
    if "sequence" in results.columns:
        save_cols.append("sequence")
    if has_label:
        save_cols.append("label")
    save_cols += ["bc_tox_score", "pred_tox_bcmodel", "pred_nat", "pred_nat_str",
                  "natfilter_pass", "venn_region"]
    results.select([c for c in save_cols if c in results.columns]).write_csv(
        os.path.join(args.output_dir, "predictions.csv")
    )
    print("  Saved: predictions.csv")

    # Per-region recovery counts CSV
    if has_label:
        region_rows = []
        for region in ["both", "nontoxic_only", "natural_only", "neither"]:
            sub = results.filter(pl.col("venn_region") == region)
            n = len(sub)
            nr = sub.filter(pl.col("label") == 0).height if n > 0 else 0
            region_rows.append({
                "venn_region": region,
                "n": n,
                "n_recovered": nr,
                "n_not_recovered": n - nr,
                "recovery_rate": nr / n if n > 0 else float("nan"),
            })
        pl.DataFrame(region_rows).write_csv(
            os.path.join(args.output_dir, "venn_region_recovery_counts.csv")
        )
        print("  Saved: venn_region_recovery_counts.csv")

    # Bundle summary
    pl.DataFrame([
        {"role": "BC ToxFilter", "path": args.bc_bundle,
         "model_name": bc_bundle.get("model_name"), "n_pca": bc_bundle.get("n_pca"),
         "precision_target": args.bc_precision_target, "threshold": bc_threshold},
        {"role": "NatFilter", "path": args.nat_bundle,
         "model_name": "SVM (legacy)", "n_pca": nat_bundle.get("pca").n_components_ if "pca" in nat_bundle else None,
         "precision_target": None, "threshold": nat_bundle.get("threshold")},
    ]).write_csv(os.path.join(args.output_dir, "bundle_summary.csv"))
    print("  Saved: bundle_summary.csv")

    print(f"\nDone. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
