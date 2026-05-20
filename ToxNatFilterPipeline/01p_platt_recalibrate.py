"""
ToxNatFilterPipeline/01p_platt_recalibrate.py

Platt-scaling recalibration helper for SVM ToxFilter bundles.

Given one or more existing toxfilter_*_oof.pkl bundles whose winning model is
SVM (probability=False / decision_function scoring), this script:

  1. Loads the bundle and confirms the classifier is SVM.
  2. Reconstructs an identical SVM pipeline with probability=True.
  3. Runs cross_val_predict(method='predict_proba') via the same
     StratifiedGroupKFold strategy used in 01_train_toxfilter.py to produce
     OOF calibrated probability scores.
  4. Refits on the full training set.
  5. Re-runs the precision-target threshold sweep on OOF probabilities
     (same PREC_TARGETS as the original training run).
  6. Writes a new bundle and a new thresholds_summary_*.csv to a sibling
     output directory (default: <original_dir>_platt/).

Non-SVM bundles are skipped with a warning.
No plots are generated; use 01_train_toxfilter.py outputs for diagnostics.

Usage (standalone):
    python 01p_platt_recalibrate.py \\
        --bundle models/0513_run/seed_5132027/AP-based_BC/toxfilter_bc_pca*_oof.pkl \\
                 models/0513_run/seed_5132027/AP-based_META/toxfilter_meta_pca*_oof.pkl \\
        --splits-dir /stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0513_seed5132027

Invoked by aux_seed_sensitivity_full.py as step 01p.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# ── Defaults (mirror 01_train_toxfilter.py) ──────────────────────────────────
N_EMBED_DIMS = 960
N_CV_FOLDS   = 5
MIN_SUPPORT  = 20
N_JOBS       = 64
PREC_TARGETS_DEFAULT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--bundle", nargs="+", required=True,
                     help="One or more toxfilter_*_oof.pkl bundle paths.")
_parser.add_argument("--splits-dir", required=True,
                     help="Splits directory used during original training "
                          "(must contain Train_bindcraft.csv / Train_metagenomic.csv).")
_parser.add_argument("--output-models-dir", default=None,
                     help="Output dir for calibrated .pkl files. "
                          "Default: <original_dir>_platt/")
_parser.add_argument("--output-csv-dir", default=None,
                     help="Output dir for thresholds_summary_*.csv. "
                          "Default: <output-models-dir>/OOF_CV/")
_parser.add_argument("--seed", type=int, default=None,
                     help="RNG seed. Default: read from bundle['seed'].")
_parser.add_argument("--n-cv-folds", type=int, default=N_CV_FOLDS)
_parser.add_argument("--precision-targets", nargs="+", type=float,
                     default=PREC_TARGETS_DEFAULT)
_parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
_parser.add_argument("--n-jobs", type=int, default=N_JOBS)
_parser.add_argument("--dry-run", action="store_true",
                     help="Print plan without fitting or writing files.")
ARGS = _parser.parse_args()

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


# ── Data helpers ─────────────────────────────────────────────────────────────
def load_split(path: Path):
    df     = pl.read_csv(path)
    X      = df.select(feature_cols).to_numpy()
    y      = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return X, y, groups


# ── Score helpers ─────────────────────────────────────────────────────────────
def _positive_scores(y_score):
    scores = np.asarray(y_score)
    if scores.ndim == 2:
        return scores[:, 1]
    return scores


def threshold_for_precision(y_true, scores, target_precision, min_support=MIN_SUPPORT):
    """Lowest score threshold achieving target precision with >= min_support predictions."""
    precision, _, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
    for i, threshold in enumerate(thresholds):
        n_pred = int((scores >= threshold).sum())
        if n_pred < min_support:
            continue
        if precision[i] >= target_precision:
            return float(threshold)
    return float("nan")


def compute_metrics(y_true, scores, threshold, tag):
    y_pred = (scores >= threshold).astype(int)
    ap   = average_precision_score(y_true, scores, pos_label=1)
    auc  = roc_auc_score(y_true, scores)
    mcc  = matthews_corrcoef(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    f05  = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    print(f"  [{tag}] thr={threshold:.4f}  prec={prec:.3f}  rec={rec:.3f}  "
          f"f05={f05:.3f}  mcc={mcc:.3f}  AP={ap:.3f}  AUC={auc:.3f}")
    return {
        "precision": prec, "recall": rec, "f1": f1, "f05": f05,
        "mcc": mcc, "roc_auc": auc, "avg_precision": ap,
        "n_predicted_toxic": int(y_pred.sum()), "cm": cm,
    }


# ── Core recalibration ────────────────────────────────────────────────────────
def recalibrate_bundle(bundle_path: Path, splits_dir: Path,
                       output_models_dir: Path | None,
                       output_csv_dir: Path | None,
                       seed_override: int | None,
                       n_cv_folds: int,
                       prec_targets: list[float],
                       min_support: int,
                       n_jobs: int,
                       dry_run: bool) -> None:
    bundle_path = Path(bundle_path)
    print(f"\n{'='*60}")
    print(f"Bundle: {bundle_path}")

    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    model_name = bundle.get("model_name", "")
    head_name  = bundle.get("trained_on", "")

    # Resolve output dir (needed even on skip, so we can drop a marker file).
    if output_models_dir is None:
        output_models_dir_resolved = bundle_path.parent.parent / (bundle_path.parent.name + "_platt")
    else:
        output_models_dir_resolved = Path(output_models_dir)

    if model_name != "SVM":
        print(f"  [skip] model_name={model_name!r} — only SVM bundles are recalibrated.")
        if not dry_run:
            output_models_dir_resolved.mkdir(parents=True, exist_ok=True)
            short_for_marker = "bc" if head_name == "bindcraft" else ("meta" if head_name == "metagenomic" else "unknown")
            marker_path = output_models_dir_resolved / f"SKIPPED_non_svm_{short_for_marker}.txt"
            marker_path.write_text(
                f"head: {head_name}\n"
                f"model_name: {model_name}\n"
                f"source_bundle: {bundle_path}\n"
                f"reason: 01p_platt_recalibrate only acts on SVM-family winners.\n"
                f"Downstream should fall back to source_bundle for this head.\n"
            )
            print(f"  [marker] wrote: {marker_path}")
        return

    if head_name not in ("bindcraft", "metagenomic"):
        raise ValueError(f"Unexpected trained_on={head_name!r} in bundle.")
    short = "bc" if head_name == "bindcraft" else "meta"

    seed = seed_override if seed_override is not None else bundle.get("seed", 4152026)
    n_pca = bundle["n_pca"]

    output_models_dir = output_models_dir_resolved
    if output_csv_dir is None:
        output_csv_dir = output_models_dir / "OOF_CV"

    out_pkl  = output_models_dir / bundle_path.name
    out_csv  = output_csv_dir / f"thresholds_summary_{short}.csv"
    out_mf   = output_csv_dir / "run_manifest.json"

    print(f"  head:          {head_name}")
    print(f"  n_pca:         {n_pca}")
    print(f"  seed:          {seed}")
    print(f"  out bundle:    {out_pkl}")
    print(f"  out csv:       {out_csv}")

    if dry_run:
        print("  [dry-run] no files written.")
        return

    # Load splits
    train_csv = splits_dir / f"Train_{head_name}.csv"
    test_csv  = splits_dir / f"Test_{head_name}.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Train split not found: {train_csv}")
    if not test_csv.exists():
        raise FileNotFoundError(f"Test split not found: {test_csv}")

    X_train, y_train, groups_train = load_split(train_csv)
    X_test,  y_test,  _            = load_split(test_csv)
    print(f"  Train: {len(y_train):,}  ({int((y_train==0).sum()):,} nontoxic / {int((y_train==1).sum()):,} toxic)")
    print(f"  Test:  {len(y_test):,}  ({int((y_test==0).sum()):,} nontoxic / {int((y_test==1).sum()):,} toxic)")

    # Extract SVC hyperparameters from the fitted classifier
    orig_clf = bundle["pipeline"].named_steps["clf"]
    C          = orig_clf.C
    gamma      = orig_clf.gamma
    kernel     = orig_clf.kernel
    cache_size = orig_clf.cache_size
    class_weight = orig_clf.class_weight
    print(f"  SVC params: C={C}  gamma={gamma}  kernel={kernel}")

    # Build new pipeline with probability=True
    pipeline_platt = Pipeline([
        ("pca", PCA(n_components=n_pca, random_state=seed)),
        ("clf", SVC(
            kernel=kernel, C=C, gamma=gamma,
            probability=True,
            class_weight=class_weight,
            random_state=seed,
            cache_size=cache_size,
        )),
    ])

    # OOF calibrated probabilities via cross_val_predict
    cv = StratifiedGroupKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
    print(f"  Running cross_val_predict ({n_cv_folds}-fold, n_jobs={n_jobs}) ...")
    oof_raw = cross_val_predict(
        pipeline_platt, X_train, y_train,
        cv=cv, groups=groups_train,
        method="predict_proba", n_jobs=n_jobs,
    )
    oof_scores = _positive_scores(oof_raw)
    print(f"  OOF scores range: [{oof_scores.min():.4f}, {oof_scores.max():.4f}]")

    # Refit on full train
    print(f"  Refitting on full training set ...")
    pipeline_platt.fit(X_train, y_train)
    scores_test = _positive_scores(pipeline_platt.predict_proba(X_test))

    # Precision-target threshold sweep
    print(f"  Threshold sweep over {prec_targets} ...")
    sweep_results = []
    for p_target in prec_targets:
        t_p = threshold_for_precision(y_train, oof_scores, p_target, min_support=min_support)
        unreachable = np.isnan(t_p)
        if unreachable:
            print(f"  [{int(p_target*100):02d}%] UNREACHABLE (no threshold with n_pred>={min_support})")
            sweep_results.append({
                "target_p": p_target, "t_p": float("nan"), "unreachable": True,
                "oof_prec": float("nan"), "oof_rec": float("nan"),
                "oof_mcc":  float("nan"), "oof_f05": float("nan"), "oof_n_pred": 0,
                "test_prec": float("nan"), "test_rec": float("nan"),
                "test_mcc":  float("nan"), "test_f05": float("nan"), "test_n_pred": 0,
            })
            continue

        m_oof  = compute_metrics(y_train, oof_scores,  t_p, f"OOF  {p_target:.0%}")
        m_test = compute_metrics(y_test,  scores_test, t_p, f"Test {p_target:.0%}")
        sweep_results.append({
            "target_p": p_target, "t_p": t_p, "unreachable": False,
            "oof_prec":  m_oof["precision"],  "oof_rec":  m_oof["recall"],
            "oof_mcc":   m_oof["mcc"],        "oof_f05":  m_oof["f05"],
            "oof_n_pred": m_oof["n_predicted_toxic"],
            "test_prec": m_test["precision"], "test_rec": m_test["recall"],
            "test_mcc":  m_test["mcc"],       "test_f05": m_test["f05"],
            "test_n_pred": m_test["n_predicted_toxic"],
        })

    thresholds_dict = {row["target_p"]: row["t_p"] for row in sweep_results}

    # Write outputs
    output_models_dir.mkdir(parents=True, exist_ok=True)
    output_csv_dir.mkdir(parents=True, exist_ok=True)

    # New bundle: copy all keys from original, update changed fields
    new_bundle = dict(bundle)
    new_bundle["pipeline"]      = pipeline_platt
    new_bundle["thresholds"]    = thresholds_dict
    new_bundle["threshold"]     = float("nan")
    new_bundle["score_method"]  = "predict_proba"
    new_bundle["svm_probability"] = True
    new_bundle["recalibrated_from"] = str(bundle_path)
    new_bundle["recalibrated_at"]   = datetime.now().isoformat(timespec="seconds")

    with open(out_pkl, "wb") as f:
        pickle.dump(new_bundle, f)
    print(f"  [done] bundle written: {out_pkl}")

    # Thresholds summary CSV (same schema as 01_train_toxfilter.py line 937–940)
    pd.DataFrame(sweep_results).to_csv(out_csv, index=False)
    print(f"  [done] thresholds CSV: {out_csv}")

    # Run manifest
    manifest = {
        "timestamp":    datetime.now().isoformat(timespec="seconds"),
        "script":       str(Path(__file__).resolve()),
        "argv":         sys.argv,
        "source_bundle": str(bundle_path),
        "head":         head_name,
        "n_pca":        n_pca,
        "seed":         seed,
        "n_cv_folds":   n_cv_folds,
        "min_support":  min_support,
        "precision_targets": prec_targets,
        "svc_params":   {"C": C, "gamma": gamma, "kernel": kernel, "class_weight": str(class_weight)},
        "out_bundle":   str(out_pkl),
        "out_csv":      str(out_csv),
    }
    with open(out_mf, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"  [done] manifest:       {out_mf}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    splits_dir = Path(ARGS.splits_dir)
    if not splits_dir.exists():
        print(f"ERROR: splits-dir not found: {splits_dir}", file=sys.stderr)
        sys.exit(1)

    for bundle_path in ARGS.bundle:
        recalibrate_bundle(
            bundle_path          = Path(bundle_path),
            splits_dir           = splits_dir,
            output_models_dir    = Path(ARGS.output_models_dir) if ARGS.output_models_dir else None,
            output_csv_dir       = Path(ARGS.output_csv_dir)    if ARGS.output_csv_dir    else None,
            seed_override        = ARGS.seed,
            n_cv_folds           = ARGS.n_cv_folds,
            prec_targets         = sorted(ARGS.precision_targets),
            min_support          = ARGS.min_support,
            n_jobs               = ARGS.n_jobs,
            dry_run              = ARGS.dry_run,
        )

    print("\n=== 01p_platt_recalibrate: all bundles processed ===")


if __name__ == "__main__":
    main()
