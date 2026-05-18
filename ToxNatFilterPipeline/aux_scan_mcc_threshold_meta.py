"""
ToxNatFilterPipeline/aux_scan_mcc_threshold_meta.py

Scan OOF predictions for the META ToxFilter head to find the threshold
that maximizes OOF MCC. Uses honest cross-validation (StratifiedGroupKFold)
on the saved model's winning hyperparameters — does not re-run grid search.

Outputs:
  - oof_scores_meta.csv — honest OOF scores + labels + cluster_rep
  - mcc_threshold_scan_meta.csv — every candidate threshold, OOF MCC, test MCC
  - mcc_summary_meta.json — best threshold, MCC values, runtime, diagnostics

Usage:
    python aux_scan_mcc_threshold_meta.py \
      --bundle /path/to/toxfilter_meta_pca*.pkl \
      --splits-dir /path/to/holdoutDoubleFilter_splits_revamped_OOF_*_seed* \
      --output-dir /path/to/output_mcc_scan
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

# ==================== CONFIGURATION ====================
N_EMBED_DIMS = 960
# =======================================================

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def load_split(path):
    """Load a split CSV and return df, X, y, groups."""
    df = pl.read_csv(path)
    X = df.select(feature_cols).to_numpy()
    y = df["label"].to_numpy()
    groups = df["cluster_rep"].to_numpy()
    return df, X, y, groups


def _positive_scores(y_score):
    """Return positive-class score column from predict_proba/decision_function."""
    scores = np.asarray(y_score)
    if scores.ndim == 2:
        return scores[:, 1]
    return scores


def score_response_method(estimator):
    """Return the scoring method: predict_proba or decision_function."""
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise AttributeError("Estimator must expose predict_proba or decision_function.")


def estimator_scores(estimator, X):
    """Get positive-class scores from an estimator."""
    method = score_response_method(estimator)
    raw_scores = getattr(estimator, method)(X)
    return _positive_scores(raw_scores)


def cross_val_score_vector(estimator, X, y, groups, cv_splits, seed):
    """Run cross_val_predict to get honest OOF scores."""
    method = score_response_method(estimator)
    raw_scores = cross_val_predict(
        estimator, X, y,
        cv=StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=seed),
        groups=groups, method=method, n_jobs=-1,
    )
    return _positive_scores(raw_scores)


def scan_mcc_thresholds(y_true, scores):
    """
    Scan every unique score as a candidate threshold.
    Return: list of {threshold, mcc, n_pred_toxic}
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    # Get all unique scores as candidate thresholds
    unique_thresholds = np.unique(scores)
    unique_thresholds = np.sort(unique_thresholds)

    results = []
    for threshold in unique_thresholds:
        preds = (scores >= threshold).astype(int)
        mcc = matthews_corrcoef(y_true, preds)
        n_pred = int(preds.sum())
        results.append({
            "threshold": float(threshold),
            "mcc": float(mcc),
            "n_pred_toxic": n_pred,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Scan OOF scores for META ToxFilter to find MCC-optimal threshold"
    )
    parser.add_argument("--bundle", required=True,
                        help="Path to toxfilter_meta_pca*_oof.pkl")
    parser.add_argument("--splits-dir", required=True,
                        help="Path to splits directory containing Train_metagenomic.csv")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()

    # ── Load bundle ──────────────────────────────────────────────────────────
    print(f"Loading bundle from {args.bundle} ...")
    with open(args.bundle, "rb") as f:
        bundle = pickle.load(f)

    pipeline = bundle["pipeline"]
    bundle_seed = bundle.get("seed")
    n_pca = bundle.get("n_pca")

    print(f"  Bundle seed: {bundle_seed}")
    print(f"  PCA components: {n_pca}")
    print(f"  Model: {bundle.get('model_name')}")
    print(f"  Selected stage: {bundle.get('selected_stage')}")

    # ── Load train split ─────────────────────────────────────────────────────
    print(f"\nLoading train split from {args.splits_dir} ...")
    splits_path = Path(args.splits_dir)
    train_path = splits_path / "Train_metagenomic.csv"
    test_path = splits_path / "Test_metagenomic.csv"

    if not train_path.exists():
        sys.exit(f"Train split not found: {train_path}")
    if not test_path.exists():
        sys.exit(f"Test split not found: {test_path}")

    df_train, X_train, y_train, groups_train = load_split(train_path)
    df_test, X_test, y_test, _ = load_split(test_path)

    print(f"  Train: {len(df_train):,} samples ({(y_train == 1).sum()} toxic)")
    print(f"  Test:  {len(df_test):,} samples ({(y_test == 1).sum()} toxic)")

    # ── Get honest OOF scores via cross_val_predict ─────────────────────────
    print(f"\nRunning {5}-fold StratifiedGroupKFold with seed={bundle_seed} ...")
    print("  (This replicates the exact CV procedure from training)")
    oof_scores = cross_val_score_vector(
        clone(pipeline), X_train, y_train, groups_train,
        cv_splits=5, seed=bundle_seed
    )

    # ── Fit once on full train to get test scores ────────────────────────────
    print(f"Fitting on full train to score test set ...")
    pipeline.fit(X_train, y_train)
    test_scores = estimator_scores(pipeline, X_test)

    # ── Save OOF scores ──────────────────────────────────────────────────────
    print(f"\nSaving OOF scores ...")
    oof_df = pl.DataFrame({
        "ID": df_train["ID"].to_list(),
        "score": oof_scores.tolist(),
        "label": y_train.tolist(),
        "cluster_rep": df_train["cluster_rep"].to_list(),
    })
    oof_path = os.path.join(args.output_dir, "oof_scores_meta.csv")
    oof_df.write_csv(oof_path)
    print(f"  Saved: {oof_path}")

    # ── Scan OOF thresholds ──────────────────────────────────────────────────
    print(f"\nScanning OOF thresholds ({len(np.unique(oof_scores)):,} unique scores) ...")
    oof_scan = scan_mcc_thresholds(y_train, oof_scores)
    oof_scan_df = pd.DataFrame(oof_scan)

    best_oof_idx = oof_scan_df["mcc"].idxmax()
    best_oof_row = oof_scan_df.loc[best_oof_idx]
    best_threshold = float(best_oof_row["threshold"])
    best_oof_mcc = float(best_oof_row["mcc"])

    print(f"  Best OOF MCC: {best_oof_mcc:.4f} at threshold={best_threshold:.6g}")
    print(f"    Predicted {int(best_oof_row['n_pred_toxic']):,} toxic in train")

    # ── Get test MCC at best OOF threshold (no test-set tuning) ───────────────
    test_preds = (test_scores >= best_threshold).astype(int)
    test_mcc_at_best = matthews_corrcoef(y_test, test_preds)
    print(f"  Test MCC at best OOF threshold: {test_mcc_at_best:.4f}")
    print(f"    Predicted {test_preds.sum():,} toxic in test")

    # ── Scan test thresholds independently (diagnostic only) ─────────────────
    print(f"\nScanning test thresholds (diagnostic: find test-optimal, don't deploy) ...")
    test_scan = scan_mcc_thresholds(y_test, test_scores)
    test_scan_df = pd.DataFrame(test_scan)

    best_test_idx = test_scan_df["mcc"].idxmax()
    best_test_row = test_scan_df.loc[best_test_idx]
    best_test_threshold = float(best_test_row["threshold"])
    best_test_mcc = float(best_test_row["mcc"])

    print(f"  Best test MCC: {best_test_mcc:.4f} at threshold={best_test_threshold:.6g}")
    print(f"    (For diagnostics only — don't use this threshold for deployment)")

    overfit_gap = best_oof_mcc - best_test_mcc
    print(f"\n  Overfitting gap (OOF - test): {overfit_gap:+.4f}")
    if overfit_gap > 0.05:
        print(f"    ⚠️  Non-negligible gap — check if threshold is generalizing")

    # ── Save full scan results ───────────────────────────────────────────────
    print(f"\nSaving threshold scan results ...")
    oof_scan_df["split"] = "OOF"
    oof_scan_df["refit_target"] = "MCC"
    test_scan_df["split"] = "Test"
    test_scan_df["refit_target"] = "MCC"

    combined_scan_df = pd.concat([oof_scan_df, test_scan_df], ignore_index=True)
    scan_path = os.path.join(args.output_dir, "mcc_threshold_scan_meta.csv")
    combined_scan_df.to_csv(scan_path, index=False)
    print(f"  Saved: {scan_path}")

    # ── Save summary JSON ────────────────────────────────────────────────────
    elapsed_sec = time.time() - start_time
    summary = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "bundle_path": str(args.bundle),
        "splits_dir": str(args.splits_dir),
        "output_dir": str(args.output_dir),
        "bundle_seed": int(bundle_seed) if bundle_seed is not None else None,
        "bundle_n_pca": int(n_pca) if n_pca is not None else None,
        "bundle_model": bundle.get("model_name"),
        "bundle_selected_stage": bundle.get("selected_stage"),
        "train_samples": len(df_train),
        "train_toxic": int((y_train == 1).sum()),
        "test_samples": len(df_test),
        "test_toxic": int((y_test == 1).sum()),
        "cv_folds": 5,
        "best_oof_threshold": best_threshold,
        "best_oof_mcc": best_oof_mcc,
        "best_oof_n_pred": int(best_oof_row["n_pred_toxic"]),
        "test_mcc_at_best_oof": test_mcc_at_best,
        "test_n_pred_at_best_oof": int(test_preds.sum()),
        "best_test_threshold": best_test_threshold,
        "best_test_mcc": best_test_mcc,
        "overfitting_gap_oof_minus_test": overfit_gap,
        "runtime_sec": elapsed_sec,
        "n_candidate_thresholds": len(oof_scan_df),
    }
    summary_path = os.path.join(args.output_dir, "mcc_summary_meta.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {summary_path}")

    # ── Print final summary ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"SUMMARY: META ToxFilter MCC-optimal threshold")
    print(f"{'='*70}")
    print(f"Best OOF threshold: {best_threshold:.6g}")
    print(f"  OOF MCC:  {best_oof_mcc:.4f}  ({int(best_oof_row['n_pred_toxic']):,} predicted toxic)")
    print(f"  Test MCC: {test_mcc_at_best:.4f}  ({int(test_preds.sum()):,} predicted toxic)")
    print(f"\nOverfitting gap: {overfit_gap:+.4f}")
    print(f"Runtime: {elapsed_sec:.1f} seconds")
    print(f"\nOutputs:")
    print(f"  {oof_path}")
    print(f"  {scan_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
