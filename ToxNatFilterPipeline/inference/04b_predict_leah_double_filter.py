"""
ToxNatFilterPipeline/inference/04b_predict_leah_double_filter.py

Double-filter (focused BC ToxFilter + NatFilter, standard argmax) applied to the
Leah-12k MPNN embedding set.  Produces Venn diagram and companion barplot showing
actual sequence recovery per Venn region.

Usage:
    python 04b_predict_leah_double_filter.py
    python 04b_predict_leah_double_filter.py --no-twist-filter
    python 04b_predict_leah_double_filter.py --bc-precision-target 0.50
"""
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


_REPO = _find_repo_root()

import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib_venn import venn2, venn2_circles

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(_find_repo_root()))
from colors import GENERATED, NATURAL, NONTOXIC, TOXIC  # noqa: E402

# ==================== CONFIGURATION ====================
SCRIPT_DIR = Path(__file__).resolve().parent

# Fig 5c was produced from LEAH_MPNN_EMBEDDINGS (12k_esmc_embeddings_mpnn.csv) -- the same
# file 04_predict_leah.py uses and the one orchestrate_seed_sensitivity.py:441 passes.
# The default here used to be LEAH_GLOBALID_EMBEDDINGS, so a bare `python 04b_...py` scored
# a different embedding set than the shipped figure. Confirmed against the recorded CMD in
# outputs_model_training_0611/seed_5132030/logs/04b_predict_leah_double_filter.log.
from data_paths import LEAH_MPNN_EMBEDDINGS, LEAH_RESULTS   # noqa: E402
EMBEDDINGS_CSV = str(LEAH_MPNN_EMBEDDINGS)
RESULTS_CSV = str(LEAH_RESULTS)

BC_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")

NAT_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/natfilter_pca20.pkl")

# No "_addM" suffix: that directory has never existed on disk, while
# figures/fig5_cart/cart_doublefilter_recovery.py:53 and natfilter_alone_enrichment.py:34
# both read the un-suffixed dir. With the old default a bare run produced a fresh tree that
# Fig 5c would never look at, and left the real Fig 5c input untouched.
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
    return p.parse_args()


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _positive_scores(raw_scores):
    raw_scores = np.asarray(raw_scores)
    if raw_scores.ndim == 2:
        return raw_scores[:, 1]
    return raw_scores


def _legacy_estimator(bundle):
    clf = bundle["clf"]
    pca = bundle.get("pca")

    def transform(X):
        return pca.transform(X) if pca is not None else X

    return clf, transform


def predict_class(bundle, X):
    if "pipeline" in bundle:
        return bundle["pipeline"].predict(X)
    if "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        return clf.predict(transform(X))
    if hasattr(bundle, "predict"):
        return bundle.predict(X)
    raise TypeError("Unsupported bundle format")


def predict_scores(bundle, X):
    if "pipeline" in bundle:
        est = bundle["pipeline"]
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)[:, 1]
        if hasattr(est, "decision_function"):
            return _positive_scores(est.decision_function(X))
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        Xt = transform(X)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(Xt)[:, 1]
        if hasattr(clf, "decision_function"):
            return _positive_scores(clf.decision_function(Xt))
    raise TypeError("Unsupported bundle format for scoring")


def threshold_from_bundle(bundle, precision_target):
    thresholds = bundle.get("thresholds", {})
    for key in [precision_target, round(precision_target, 2), str(precision_target),
                f"{precision_target:.1f}", f"{precision_target:.2f}"]:
        if key in thresholds and thresholds[key] is not None and np.isfinite(thresholds[key]):
            return float(thresholds[key])
    if "threshold" in bundle and bundle["threshold"] is not None and np.isfinite(bundle["threshold"]):
        return float(bundle["threshold"])
    raise KeyError(f"No valid threshold for precision target {precision_target}")


def save_venn_diagram(n_nontox, n_natural, n_both, title, fname):
    n_nontox_only = n_nontox - n_both
    n_natural_only = n_natural - n_both
    fig, ax = plt.subplots(figsize=(7, 5))
    v = venn2(
        subsets=(1, 1, 1),
        set_labels=("Predicted non-toxic", "Predicted metagenomic-like"),
        set_colors=(NONTOXIC, NATURAL),
        alpha=0.55,
        ax=ax,
    )
    venn2_circles(subsets=(1, 1, 1), linewidth=1.0, color="#888888", ax=ax)
    for patch_id, count in [("10", n_nontox_only), ("01", n_natural_only), ("11", n_both)]:
        lbl = v.get_label_by_id(patch_id)
        if lbl is not None:
            lbl.set_text(str(count))
            lbl.set_fontsize(16)
            lbl.set_fontweight("bold")
    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def recovery_piecharts(df, out_dir, fname):
    """Three pie charts side by side, one per Venn region, showing recovery breakdown."""
    region_defs = [
        ("Nontoxic\nnot metagenomic-like",
         df.filter((pl.col("pred_tox_bcmodel") == 0) & ~pl.col("natfilter_pass_strict"))),
        ("Both filters\npass",
         df.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict"))),
        ("Metagenomic-like\nnot nontoxic",
         df.filter((pl.col("pred_tox_bcmodel") != 0) & pl.col("natfilter_pass_strict"))),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, (region_label, sub) in zip(axes, region_defs):
        n = len(sub)
        n_rec = sub.filter(pl.col("label") == 0).height
        n_not = sub.filter(pl.col("label") == 1).height
        if n == 0:
            ax.text(0.5, 0.5, "no sequences", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            ax.set_title(f"{region_label}\n(n=0)", fontsize=12)
            continue
        ax.pie(
            [n_rec, n_not],
            labels=[f"recovered\n(n={n_rec})", f"not recovered\n(n={n_not})"],
            autopct="%1.1f%%",
            colors=[NONTOXIC, TOXIC],
            startangle=90,
            wedgeprops=dict(edgecolor="white"),
        )
        ax.set_title(f"{region_label}\n(n={n:,})", fontsize=12)

    fig.suptitle("Sequence recovery by Venn region\n(Leah 12k, Twist-detected)", fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def main():
    args = parse_args()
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
    pred_nat = predict_class(nat_bundle, X)
    natfilter_pass = pred_nat == META_IDX

    n_nontox = int((pred_tox_bc == 0).sum())
    n_natural = int(natfilter_pass.sum())
    n_both = int(((pred_tox_bc == 0) & natfilter_pass).sum())
    print(f"  Predicted nontoxic:          {n_nontox:,} / {n_total:,}")
    print(f"  Predicted metagenomic-like:  {n_natural:,} / {n_total:,}")
    print(f"  Both pass (double filter):   {n_both:,} / {n_total:,}")

    nat_str_map = {i: c for i, c in enumerate(NAT_CLASSES)}
    results = df.with_columns([
        pl.Series("bc_tox_score", bc_scores.tolist()),
        pl.Series("pred_tox_bcmodel", pred_tox_bc.tolist()),
        pl.Series("pred_nat", pred_nat.tolist()),
        pl.Series("pred_nat_str", [nat_str_map[p] for p in pred_nat]),
        pl.Series("natfilter_pass_strict", natfilter_pass.tolist()),
    ])

    # Assign venn_region label
    def venn_region(row):
        nt = row["pred_tox_bcmodel"] == 0
        nat = row["natfilter_pass_strict"]
        if nt and nat:
            return "both"
        if nt:
            return "nontoxic_only"
        if nat:
            return "metagenomic_only"
        return "neither"

    results = results.with_columns(
        pl.struct(["pred_tox_bcmodel", "natfilter_pass_strict"])
        .map_elements(venn_region, return_dtype=pl.Utf8)
        .alias("venn_region")
    )

    # Print per-region recovery summary
    print("\nVenn region summary:")
    for region in ["both", "nontoxic_only", "metagenomic_only", "neither"]:
        sub = results.filter(pl.col("venn_region") == region)
        n = len(sub)
        if has_label and n > 0:
            nr = sub.filter(pl.col("label") == 0).height
            rate = nr / n
            print(f"  {region:20s}: n={n:5,}  recovery={nr}/{n} ({rate:.1%})")
        else:
            print(f"  {region:20s}: n={n:5,}")

    print(f"\nSaving outputs to {args.output_dir}/")

    # Venn diagram
    save_venn_diagram(
        n_nontox, n_natural, n_both,
        title=f"Leah 12k MPNN — double filter\n(focused BC ToxFilter P{int(args.bc_precision_target * 100)} + NatFilter argmax, n={n_total:,})",
        fname=os.path.join(args.output_dir, "venn_focused_bc_leah.png"),
    )

    # Recovery barplot
    if has_label:
        recovery_piecharts(results, args.output_dir, "venn_companion_recovery_breakdown.png")
    else:
        print("  Skipping recovery piecharts (no labels)")

    # Predictions CSV
    save_cols = [ID_COL]
    if "sequence" in results.columns:
        save_cols.append("sequence")
    if has_label:
        save_cols.append("label")
    save_cols += ["bc_tox_score", "pred_tox_bcmodel", "pred_nat", "pred_nat_str",
                  "natfilter_pass_strict", "venn_region"]
    results.select([c for c in save_cols if c in results.columns]).write_csv(
        os.path.join(args.output_dir, "predictions.csv")
    )
    print("  Saved: predictions.csv")

    # Per-region recovery counts CSV
    if has_label:
        region_rows = []
        for region in ["both", "nontoxic_only", "metagenomic_only", "neither"]:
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
