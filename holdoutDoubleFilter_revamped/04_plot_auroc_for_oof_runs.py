"""
Plot AUROC curves for existing OOF ToxFilter runs.

For each output directory, this script finds pr_curves_<head>.csv files,
loads the corresponding saved best model bundle, recomputes:
  - OOF train scores using cross_val_predict on the saved best pipeline
  - held-out test scores using the saved fitted pipeline

It then writes auroc_curves_<head>.csv/.png next to the existing PR curves.

Usage:
    python 04_plot_auroc_for_oof_runs.py
    python 04_plot_auroc_for_oof_runs.py --output-dirs outputs_revamped_OOF outputs_revamped_OOF_multimetric
"""

# ==================== CONFIGURATION ====================
DEFAULT_OUTPUT_DIRS = [
    "/home/dhc837/ToxicityFilter_revamped/holdoutDoubleFilter_revamped/outputs_revamped_OOF",
    "/home/dhc837/ToxicityFilter_revamped/holdoutDoubleFilter_revamped/outputs_revamped_OOF_multimetric",
    "/home/dhc837/ToxicityFilter_revamped/holdoutDoubleFilter_revamped/outputs_revamped_OOF_multimetric_focused",
    "/home/dhc837/ToxicityFilter_revamped/holdoutDoubleFilter_revamped/outputs_revamped_OOF_multimetric_meta_pilot_lr",
]
DEFAULT_SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_revamped_OOF_0507"
DEFAULT_MODELS_ROOT = "/home/dhc837/ToxicityFilter_revamped/models"
N_EMBED_DIMS = 960
N_CV_FOLDS = 5
DEFAULT_N_JOBS = 4
SEED = 4152026
# =======================================================

import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import GENERATED, NATURAL  # noqa: E402


HEAD_NAME = {"bc": "bindcraft", "meta": "metagenomic"}
SHORT_NAME = {"bindcraft": "bc", "metagenomic": "meta"}
FEATURE_COLS = [f"column_{i}" for i in range(N_EMBED_DIMS)]


def parse_args():
    parser = argparse.ArgumentParser(description="Add AUROC plots to existing OOF ToxFilter run dirs.")
    parser.add_argument("--output-dirs", nargs="+", default=DEFAULT_OUTPUT_DIRS)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    return parser.parse_args()


def load_json_if_present(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def infer_models_dir(output_dir, models_root):
    manifest = load_json_if_present(os.path.join(output_dir, "OOF_CV", "run_manifest.json"))
    if manifest:
        models_dir = manifest.get("resolved_config", {}).get("models_dir")
        if models_dir:
            return models_dir

    name = os.path.basename(os.path.abspath(output_dir))
    if name.startswith("outputs_"):
        suffix = name[len("outputs_"):]
        return os.path.join(models_root, f"holdoutDoubleFilter_{suffix}")
    return os.path.join(models_root, name)


def infer_splits_dir(output_dir, default_splits_dir):
    manifest = load_json_if_present(os.path.join(output_dir, "OOF_CV", "run_manifest.json"))
    if manifest:
        splits_dir = manifest.get("resolved_config", {}).get("splits_dir")
        if splits_dir:
            return splits_dir
    return default_splits_dir


def load_split(splits_dir, head_short):
    head_name = HEAD_NAME[head_short]
    train_df = pl.read_csv(Path(splits_dir) / f"Train_{head_name}.csv")
    test_df = pl.read_csv(Path(splits_dir) / f"Test_{head_name}.csv")
    X_train = train_df.select(FEATURE_COLS).to_numpy()
    y_train = train_df["label"].to_numpy()
    groups_train = train_df["cluster_rep"].to_numpy()
    X_test = test_df.select(FEATURE_COLS).to_numpy()
    y_test = test_df["label"].to_numpy()
    return X_train, y_train, groups_train, X_test, y_test


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def model_candidates(models_dir, head_short):
    return sorted(glob.glob(os.path.join(models_dir, f"toxfilter_{head_short}_pca*_oof.pkl")))


def find_bundle_path(models_dir, head_short):
    candidates = model_candidates(models_dir, head_short)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f"Multiple candidate bundles for head={head_short} in {models_dir}: {candidates}. "
            "Please clean the model dir or run with one output dir at a time."
        )
    raise FileNotFoundError(f"No toxfilter_{head_short}_pca*_oof.pkl bundle found in {models_dir}")


def estimator_from_bundle(bundle):
    if isinstance(bundle, dict) and "pipeline" in bundle:
        return clone(bundle["pipeline"])
    if isinstance(bundle, dict) and "clf" in bundle:
        steps = []
        if bundle.get("pca") is not None:
            steps.append(("pca", clone(bundle["pca"])))
        steps.append(("clf", clone(bundle["clf"])))
        return Pipeline(steps)
    if hasattr(bundle, "fit"):
        return clone(bundle)
    raise TypeError("Unsupported model bundle: expected pipeline, clf/pca, or estimator.")


def fitted_estimator_from_bundle(bundle):
    if isinstance(bundle, dict) and "pipeline" in bundle:
        return bundle["pipeline"]
    if isinstance(bundle, dict) and "clf" in bundle:
        steps = []
        if bundle.get("pca") is not None:
            steps.append(("pca", bundle["pca"]))
        steps.append(("clf", bundle["clf"]))
        return Pipeline(steps)
    return bundle


def positive_scores(raw_scores):
    scores = np.asarray(raw_scores)
    if scores.ndim == 2:
        return scores[:, 1]
    return scores


def score_method(estimator):
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise AttributeError("Estimator must expose predict_proba or decision_function.")


def estimator_scores(estimator, X):
    return positive_scores(getattr(estimator, score_method(estimator))(X))


def roc_rows(y_true, scores, curve_label):
    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
    auc = roc_auc_score(y_true, scores)
    rows = []
    for f, t, thr in zip(fpr, tpr, thresholds):
        rows.append({
            "fpr": float(f),
            "tpr": float(t),
            "threshold": float(thr),
            "curve": curve_label,
            "roc_auc": float(auc),
        })
    return rows, auc


def plot_auroc(roc_df, auc_oof, auc_test, title, out_png, head_short="bc"):
    main_color = GENERATED if head_short == "bc" else NATURAL
    test_color = main_color + "80"
    rnd = pd.DataFrame({
        "fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
        "threshold": [float("nan"), float("nan")],
        "curve": ["Random classifier", "Random classifier"],
        "roc_auc": [0.5, 0.5],
    })
    plot_df = pl.from_pandas(pd.concat([roc_df, rnd], ignore_index=True))
    (
        pln.ggplot(plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
        + pln.geom_line(size=1)
        + pln.scale_color_manual(values={
            "OOF (train)": main_color,
            "Test": test_color,
            "Random classifier": "#CCCCCC",
        })
        + pln.scale_linetype_manual(values={
            "OOF (train)": "solid",
            "Test": "solid",
            "Random classifier": "dashed",
        })
        + pln.xlim(0, 1)
        + pln.ylim(0, 1)
        + pln.labs(
            title=f"{title}\nOOF AUC={auc_oof:.3f} | Test AUC={auc_test:.3f}",
            x="False positive rate",
            y="True positive rate",
            color="",
            linetype="",
        )
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(out_png, dpi=300)


def process_output_dir(output_dir, args):
    oof_dir = os.path.join(output_dir, "OOF_CV")
    pr_paths = sorted(glob.glob(os.path.join(oof_dir, "pr_curves_*.csv")))
    if not pr_paths:
        print(f"[skip] no pr_curves_*.csv files found in {oof_dir}")
        return

    splits_dir = infer_splits_dir(output_dir, args.splits_dir)
    models_dir = infer_models_dir(output_dir, args.models_root)
    print(f"\n== {output_dir}")
    print(f"  splits: {splits_dir}")
    print(f"  models: {models_dir}")

    for pr_path in pr_paths:
        head_short = Path(pr_path).stem.replace("pr_curves_", "")
        if head_short not in HEAD_NAME:
            print(f"  [skip] unknown head from {pr_path}")
            continue

        bundle_path = find_bundle_path(models_dir, head_short)
        bundle = load_bundle(bundle_path)
        cv_estimator = estimator_from_bundle(bundle)
        fitted_estimator = fitted_estimator_from_bundle(bundle)
        method = score_method(cv_estimator)

        X_train, y_train, groups_train, X_test, y_test = load_split(splits_dir, head_short)
        cv = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
        print(f"  {head_short}: recomputing OOF via {method} ({N_CV_FOLDS}-fold, n_jobs={args.n_jobs})")
        raw_oof = cross_val_predict(
            cv_estimator,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            method=method,
            n_jobs=args.n_jobs,
        )
        scores_oof = positive_scores(raw_oof)
        scores_test = estimator_scores(fitted_estimator, X_test)

        rows_oof, auc_oof = roc_rows(y_train, scores_oof, "OOF (train)")
        rows_test, auc_test = roc_rows(y_test, scores_test, "Test")
        roc_df = pd.DataFrame(rows_oof + rows_test)

        out_csv = os.path.join(oof_dir, f"auroc_curves_{head_short}.csv")
        out_png = os.path.join(oof_dir, f"auroc_curves_{head_short}.png")
        out_metrics = os.path.join(oof_dir, f"auroc_summary_{head_short}.csv")
        roc_df.to_csv(out_csv, index=False)
        pd.DataFrame([
            {"split": "OOF", "roc_auc": auc_oof, "n": len(y_train), "n_toxic": int((y_train == 1).sum())},
            {"split": "Test", "roc_auc": auc_test, "n": len(y_test), "n_toxic": int((y_test == 1).sum())},
        ]).to_csv(out_metrics, index=False)
        plot_auroc(
            roc_df,
            auc_oof,
            auc_test,
            title=f"AUROC Curves — {HEAD_NAME[head_short]} ToxFilter",
            out_png=out_png,
            head_short=head_short,
        )
        print(f"    bundle: {bundle_path}")
        print(f"    saved:  {out_csv}")
        print(f"    saved:  {out_png}")
        print(f"    saved:  {out_metrics}")


def main():
    args = parse_args()
    for output_dir in args.output_dirs:
        process_output_dir(output_dir, args)


if __name__ == "__main__":
    main()
