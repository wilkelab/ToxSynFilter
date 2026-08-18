"""
ToxNatFilterPipeline/train/01b_crosscheck_toxfilter.py

Cross-applies the current OOF-trained BindCraft and metagenomic ToxFilter
bundles to both revamped test splits.

The OOF bundles contain fitted sklearn Pipelines, including the selected PCA
step, so this script scores raw embedding columns directly through each bundle
pipeline. Current operating points:
  - BC:   CV threshold for 75% precision
  - META: MCC-optimal threshold. META has NO precision-target fallback — it comes
          from --meta-threshold, --meta-threshold-csv, or the bundle's own
          meta_mcc_threshold key, and raises if none of the three is available.
"""
from pathlib import Path

def _find_repo_root():
    """Repo root finder function, shared across scripts"""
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

sys.path.insert(0, str(_find_repo_root()))
from colors import GENERATED, NATURAL, TOX_CM_CMAP, META_CM_CMAP, NONTOXIC, TOXIC
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside
from figures.cm_plotnine import cm_style, CM_COUNT_SIZE, CM_PCT_SIZE

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# ==================== DEFAULTS (overridable via CLI) ====================

# Defaults point at the canonical mfix0611 bundle, representative seed 5132030.
# The orchestrator overrides these per seed; these matter only for a standalone run.
BC_BUNDLE_PATH_DEFAULT = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")
META_BUNDLE_PATH_DEFAULT = str(_REPO / "models/mfix0611/seed_5132030/AP-based_META/toxfilter_meta_pca300_oof.pkl")
from data_paths import CANONICAL_SPLITS                    # noqa: E402
SPLITS_DIR_DEFAULT = str(CANONICAL_SPLITS)   
OUTPUT_DIR_DEFAULT = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_01b_crosscheck_toxfilters")
N_EMBED_DIMS = 960

# BC only. META is deliberately absent: it must never resolve to a precision
# target, so there is no value here for it to fall back to.
OPERATING_PRECISION_TARGET = {
    "BC": 0.75,
}

_parser = argparse.ArgumentParser(description="Cross-apply BC and META ToxFilter bundles to both test splits.")
_parser.add_argument("--bc-bundle",   default=BC_BUNDLE_PATH_DEFAULT)
_parser.add_argument("--meta-bundle", default=META_BUNDLE_PATH_DEFAULT)
_parser.add_argument("--splits-dir",  default=SPLITS_DIR_DEFAULT)
_parser.add_argument("--output-dir",  default=OUTPUT_DIR_DEFAULT)
_parser.add_argument("--meta-threshold-csv", default=None,
                     help="Path to thresholds_summary_meta.csv. When given, META threshold "
                          "is the t_p from the row with the highest oof_mcc (unreachable "
                          "rows excluded). When omitted, META falls back to the bundle's "
                          "own meta_mcc_threshold key.")
_parser.add_argument("--meta-threshold", type=float, default=None,
                     help="Direct threshold value for META (overrides precision-target lookup). "
                          "Example: --meta-threshold 0.103435 for MCC-optimal threshold.")
_args = _parser.parse_args()

BC_BUNDLE_PATH      = _args.bc_bundle
META_BUNDLE_PATH    = _args.meta_bundle
SPLITS_DIR          = _args.splits_dir
OUTPUT_DIR          = _args.output_dir
META_THRESHOLD_CSV  = _args.meta_threshold_csv
META_THRESHOLD      = _args.meta_threshold

os.makedirs(OUTPUT_DIR, exist_ok=True)
for stale_path in Path(OUTPUT_DIR).glob("threshold_sweep_*"):
    stale_path.unlink()

# ==================== HELPERS ====================

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
MODEL_COLORS = {"BC": GENERATED, "META": NATURAL}
MODEL_DISPLAY = {"BC": "BindCraft", "META": "Metagenomic"}  # readable legend labels
SPLIT_COLORS = {"Bindcraft": GENERATED, "Metagenomic": NATURAL}
CM_CMAPS = {"BC": TOX_CM_CMAP, "META": META_CM_CMAP}
CLASS_LABELS = ["nontoxic", "toxic"]
MATCHED_SPLIT = {"BC": "Bindcraft", "META": "Metagenomic"}


def load_oof_bundle(tag, path):
    print(f"Loading {tag} bundle from {path} ...")
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    if "pipeline" not in bundle:
        raise KeyError(f"{path} does not contain a fitted 'pipeline' key.")

    if tag == "META":
        # META is always MCC-optimal, never a precision target. Sources in order:
        # explicit flag -> thresholds CSV -> the bundle's own meta_mcc_threshold.
        target_p = None
        if META_THRESHOLD is not None:
            threshold = float(META_THRESHOLD)
            print(f"  META threshold (direct override): {threshold:.6g}")
        elif META_THRESHOLD_CSV:
            import pandas as pd
            df = pd.read_csv(META_THRESHOLD_CSV)
            reachable = df[~df["unreachable"].astype(bool)]
            if reachable.empty:
                raise ValueError(f"No reachable rows in {META_THRESHOLD_CSV}")
            best = reachable.loc[reachable["oof_mcc"].idxmax()]
            threshold = float(best["t_p"])
            print(
                f"  META threshold selected by max OOF MCC from {META_THRESHOLD_CSV}: "
                f"target_p={float(best['target_p']):.2f}  oof_mcc={best['oof_mcc']:.3f}  "
                f"threshold={threshold:.6g}"
            )
        else:
            bundled = bundle.get("meta_mcc_threshold")
            if bundled is None or not np.isfinite(bundled):
                raise ValueError(
                    f"{path} has no usable meta_mcc_threshold "
                    f"(got {bundled!r}). Pass --meta-threshold or --meta-threshold-csv; "
                    f"META has no precision-target fallback."
                )
            threshold = float(bundled)
            print(f"  META threshold from bundle meta_mcc_threshold: {threshold:.6g}")
    else:
        target_p   = OPERATING_PRECISION_TARGET[tag]
        thresholds = bundle.get("thresholds", {})
        threshold  = thresholds.get(target_p, np.nan)
        if threshold is None or not np.isfinite(threshold):
            raise ValueError(
                f"{tag} bundle has no reachable threshold for precision target "
                f"{target_p:.3f}. Available thresholds: {thresholds}"
            )

    pipeline = bundle["pipeline"]
    n_pca = bundle.get("n_pca")
    if n_pca is None and "pca" in pipeline.named_steps:
        n_pca = pipeline.named_steps["pca"].n_components

    threshold_label = f"threshold@P{int(target_p * 100)}" if target_p is not None else "threshold"
    print(
        f"  trained_on={bundle.get('trained_on')}  model={bundle.get('model_name')}  "
        f"stage={bundle.get('selected_stage')}  n_pca={n_pca}  "
        f"{threshold_label}={threshold:.3f}"
    )
    print(f"  params={bundle.get('best_params')}")

    return {
        "tag": tag,
        "path": path,
        "bundle": bundle,
        "pipeline": pipeline,
        "threshold": float(threshold),
        "threshold_target": target_p,
        "n_pca": n_pca,
    }


def estimator_scores(pipeline, X):
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1], "predict_proba"
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X), "decision_function"
    return pipeline.predict(X), "predict"


def make_cm_plot(cm, model_name):
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_pct = np.divide(
        cm,
        col_sums,
        out=np.zeros_like(cm, dtype=float),
        where=col_sums != 0,
    ) * 100
    pcts = [float(cm_pct[0, 0]), float(cm_pct[0, 1]), float(cm_pct[1, 0]), float(cm_pct[1, 1])]
    cm_df = pl.DataFrame({
        "actual": [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        "predicted": [CLASS_LABELS[j] for j in [0, 1, 0, 1]],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": ["white" if p > 50 else "black" for p in pcts],
    }).with_columns([
        pl.col("count").cast(pl.Utf8).alias("count_label"),
        pl.concat_str([
            pl.lit("("),
            pl.col("percentage").round(1).cast(pl.Utf8),
            pl.lit("%)"),
        ]).alias("pct_label"),
    ])

    return (
        pln.ggplot(cm_df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="white", size=1.5)
        # Cell text from the shared CM constants (FS-derived). geom_text `size` is 1:1
        # with points in plotnine 0.15, so these are plain point values and the panel is
        # authored at its final width -- no compensating theme() block needed.
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(CM_CMAPS[model_name], limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.coord_equal()   # square tiles regardless of the legend's horizontal footprint
        + pln.labs(x="Predicted", y="Actual", fill="% of predicted")
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(
            axis_title=pln.element_text(size=15),
            axis_text=pln.element_text(size=13),
            legend_title=pln.element_text(size=12),
            legend_text=pln.element_text(size=11),
        )
    )


def plot_curve_overlay(curve_df, model_name, curve_type):
    if curve_type == "roc":
        x_col, y_col = "fpr", "tpr"
        title = f"Test ROC curves - {model_name} model"
        fname = f"roc_overlay_{model_name}.png"
        x_lab, y_lab = "False positive rate", "True positive rate"
        rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                            "split_label": ["Random classifier", "Random classifier"]})
        plot_data = pd.concat([curve_df, rnd], ignore_index=True)
        color_map = {**SPLIT_COLORS, "Random classifier": "#CCCCCC"}
        linetype_map = {**{k: "solid" for k in SPLIT_COLORS}, "Random classifier": "dashed"}
        p = (
            pln.ggplot(plot_data, pln.aes(x=x_col, y=y_col, color="split_label", linetype="split_label"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(values=color_map)
            + pln.scale_linetype_manual(values=linetype_map)
            + pln.labs(x=x_lab, y=y_lab, color="Test split", linetype="Test split")
            + pln.theme_bw()
            + paper_theme()
        )
    else:
        x_col, y_col = "recall", "precision"
        title = f"Test PR curves - {model_name} model"
        fname = f"pr_overlay_{model_name}.png"
        x_lab, y_lab = "Recall", "Precision"
        p = (
            pln.ggplot(curve_df, pln.aes(x=x_col, y=y_col, color="split_label"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(values=SPLIT_COLORS)
            + pln.labs(x=x_lab, y=y_lab, color="Test split")
            + pln.theme_bw()
            + paper_theme()
            + legend_inside()
        )
    save_plotnine(p, os.path.join(OUTPUT_DIR, fname[:-4]), width_class="one_col")
    print(f"  Saved: {fname[:-4]}.png")


def plot_matched_model_overlay(curve_df, curve_type):
    if curve_type == "roc":
        x_col, y_col = "fpr", "tpr"
        fname = "roc_overlay_matched_tests.png"
        x_lab, y_lab = "False positive rate", "True positive rate"
        matched_df = curve_df[curve_df["matched"]]
        rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                            "model_label": ["Random classifier", "Random classifier"],
                            "matched": [True, True]})
        plot_data = pd.concat([matched_df, rnd], ignore_index=True)
        color_map = {**MODEL_COLORS, "Random classifier": "#CCCCCC"}
        linetype_map = {**{k: "solid" for k in MODEL_COLORS}, "Random classifier": "dashed"}
        # readable legend labels, plus the baseline which has no MODEL_DISPLAY entry
        _roc_labels = {**MODEL_DISPLAY, "Random classifier": "Random classifier"}
        p = (
            pln.ggplot(plot_data, pln.aes(x=x_col, y=y_col, color="model_label", linetype="model_label"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(values=color_map, labels=_roc_labels)
            + pln.scale_linetype_manual(values=linetype_map, labels=_roc_labels)
            + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
            + pln.labs(x=x_lab, y=y_lab, color="Toxicity Classifier Model",
                       linetype="Toxicity Classifier Model")
            + pln.theme_bw()
            + paper_theme()
            + legend_inside(x=.98, y=.02, xj=1, yj=0)
        )
    else:
        x_col, y_col = "recall", "precision"
        fname = "pr_overlay_matched_tests.png"
        x_lab, y_lab = "Recall", "Precision"
        p = (
            pln.ggplot(curve_df[curve_df["matched"]], pln.aes(x=x_col, y=y_col, color="model_label"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(values=MODEL_COLORS, labels=MODEL_DISPLAY)
            + pln.labs(x=x_lab, y=y_lab, color="Toxicity Classifier Model")
            + pln.theme_bw()
            + paper_theme()
            + legend_inside()
        )
    # Both curves are manuscript-compliant: paper_theme fonts + 600-dpi PNG at a fixed
    # 2.56 x 2.24 in. The ROC branch used to bypass this (theme(figure_size=(6,4)) and a
    # 300-dpi p.save) while its PR twin did not, so the two panels of the same figure
    # disagreed on size, dpi and typography.
    save_plotnine(p, os.path.join(OUTPUT_DIR, fname[:-4]), width_in=2.56, aspect=0.875)
    print(f"  Saved: {fname[:-4]}.png")


def plot_score_distributions(predictions_df):
    plot_df = predictions_df.copy()
    plot_df["actual_label"] = np.where(plot_df["label"] == 1, "toxic", "nontoxic")
    plot_df["actual_label"] = pd.Categorical(
        plot_df["actual_label"],
        categories=["nontoxic", "toxic"],
        ordered=True,
    )
    threshold_df = (
        plot_df[["model", "split", "threshold"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    p = (
        pln.ggplot(plot_df, pln.aes(x="score", fill="actual_label"))
        + pln.geom_density(alpha=0.42, size=0.8)
        + pln.geom_vline(
            threshold_df,
            pln.aes(xintercept="threshold"),
            linetype="dashed",
            color="black",
            size=0.7,
            inherit_aes=False,
        )
        + pln.facet_grid("model ~ split")
        + pln.scale_fill_manual(values={"nontoxic": NONTOXIC, "toxic": TOXIC})
        + pln.labs(x="Toxic score", y="Density", fill="Actual label")
        + pln.theme_bw()
        + paper_theme()
    )
    # 2x2 facet grid, so it needs the intermediate column rather than one_col.
    save_plotnine(p, os.path.join(OUTPUT_DIR, "score_distribution_by_model_split"),
                  width_class="intermediate", aspect=0.75)
    print("  Saved: score_distribution_by_model_split.png")


# ==================== LOAD MODELS ====================

models = {
    "BC": load_oof_bundle("BC", BC_BUNDLE_PATH),
    "META": load_oof_bundle("META", META_BUNDLE_PATH),
}

# ==================== LOAD TEST SPLITS ====================

splits = {}
for tag, fname in [("Bindcraft", "Test_bindcraft.csv"), ("Metagenomic", "Test_metagenomic.csv")]:
    path = os.path.join(SPLITS_DIR, fname)
    print(f"\nLoading {tag} test split from {path} ...")
    df = pl.read_csv(path)
    missing = [c for c in feature_cols + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing[:10]}")
    print(f"  {len(df):,} sequences")
    splits[tag] = df

# ==================== PREDICT & EVALUATE ====================

metrics_rows = []
prediction_rows = []
roc_rows = []
pr_rows = []

for model_name, model_info in models.items():
    pipeline = model_info["pipeline"]
    threshold = model_info["threshold"]
    threshold_target = model_info["threshold_target"]

    for split_name, split_df in splits.items():
        print(f"\n{'=' * 50}")
        print(f"Model: {model_name}  |  Split: {split_name}  (n={len(split_df):,})")
        print(f"{'=' * 50}")

        X = split_df.select(feature_cols).to_numpy()
        y_true = split_df["label"].to_numpy()
        scores, score_method = estimator_scores(pipeline, X)
        preds = (scores >= threshold).astype(int)

        acc = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        f05 = fbeta_score(y_true, preds, beta=0.5, zero_division=0)
        mcc = matthews_corrcoef(y_true, preds)
        ap = average_precision_score(y_true, scores, pos_label=1)
        auc = roc_auc_score(y_true, scores)

        print(f"  Score method: {score_method}")
        threshold_label = f"(CV P{int(threshold_target * 100)})" if threshold_target is not None else "(direct override)"
        print(f"  Threshold:    {threshold:.3f}  {threshold_label}")
        print(f"  Accuracy:     {acc:.2%}")
        print(f"  Precision:    {prec:.3f}")
        print(f"  Recall:       {rec:.3f}")
        print(f"  F0.5:         {f05:.3f}")
        print(f"  F1:           {f1:.3f}")
        print(f"  MCC:          {mcc:.3f}")
        print(f"  AP:           {ap:.3f}")
        print(f"  ROC AUC:      {auc:.3f}")

        matched = split_name == MATCHED_SPLIT[model_name]
        metrics_rows.append({
            "model": model_name,
            "split": split_name,
            "matched": matched,
            "n": len(split_df),
            "n_toxic": int((y_true == 1).sum()),
            "n_predicted_toxic": int(preds.sum()),
            "threshold": threshold,
            "threshold_precision_target": threshold_target,
            "score_method": score_method,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f05": f05,
            "f1": f1,
            "mcc": mcc,
            "avg_precision": ap,
            "roc_auc": auc,
        })

        ids = split_df["ID"].to_list() if "ID" in split_df.columns else list(range(len(split_df)))
        prediction_rows.extend({
            "model": model_name,
            "split": split_name,
            "ID": ids[i],
            "label": int(y_true[i]),
            "score": float(scores[i]),
            "prediction": int(preds[i]),
            "threshold": threshold,
        } for i in range(len(y_true)))

        cm = confusion_matrix(y_true, preds)
        stem = os.path.join(OUTPUT_DIR, f"confusion_matrix_{model_name}_{split_name}")
        # Landscape canvas + coord_equal give square tiles with minimal whitespace;
        # width_in/aspect chosen so the balanced text sits legibly beside the legend.
        save_plotnine(make_cm_plot(cm, model_name), stem, width_in=6.0, aspect=0.82)
        print(f"  Saved: {os.path.basename(stem)}.png")

        fpr, tpr, roc_thresholds = roc_curve(y_true, scores, pos_label=1)
        for x, y, t in zip(fpr, tpr, roc_thresholds):
            roc_rows.append({
                "model": model_name,
                "model_label": model_name,
                "split": split_name,
                "split_label": split_name,
                "matched": matched,
                "fpr": float(x),
                "tpr": float(y),
                "threshold": float(t),
                "roc_auc": auc,
            })

        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true, scores, pos_label=1)
        thresholds_padded = np.r_[pr_thresholds, np.nan]
        for p, r, t in zip(pr_precision, pr_recall, thresholds_padded):
            pr_rows.append({
                "model": model_name,
                "model_label": model_name,
                "split": split_name,
                "split_label": split_name,
                "matched": matched,
                "precision": float(p),
                "recall": float(r),
                "threshold": float(t) if np.isfinite(t) else np.nan,
                "avg_precision": ap,
            })

# ==================== CURVE PLOTS ====================

roc_df = pd.DataFrame(roc_rows)
pr_df = pd.DataFrame(pr_rows)
roc_df.to_csv(os.path.join(OUTPUT_DIR, "roc_curves_crosscheck.csv"), index=False)
pr_df.to_csv(os.path.join(OUTPUT_DIR, "pr_curves_crosscheck.csv"), index=False)

for model_name in models:
    plot_curve_overlay(roc_df[roc_df["model"] == model_name], model_name, "roc")
    plot_curve_overlay(pr_df[pr_df["model"] == model_name], model_name, "pr")

plot_matched_model_overlay(roc_df, "roc")
plot_matched_model_overlay(pr_df, "pr")

# ==================== SAVE TABLES ====================

metrics_df = pd.DataFrame(metrics_rows)
predictions_df = pd.DataFrame(prediction_rows)

plot_score_distributions(predictions_df)

metrics_path = os.path.join(OUTPUT_DIR, "performance_metrics.csv")
predictions_path = os.path.join(OUTPUT_DIR, "crosscheck_predictions.csv")
bundle_summary_path = os.path.join(OUTPUT_DIR, "bundle_summary.csv")

metrics_df.to_csv(metrics_path, index=False)
predictions_df.to_csv(predictions_path, index=False)
pd.DataFrame([
    {
        "model": tag,
        "bundle_path": info["path"],
        "trained_on": info["bundle"].get("trained_on"),
        "model_name": info["bundle"].get("model_name"),
        "selected_stage": info["bundle"].get("selected_stage"),
        "n_pca": info["n_pca"],
        "threshold_precision_target": info["threshold_target"],
        "threshold": info["threshold"],
        "best_params": info["bundle"].get("best_params"),
    }
    for tag, info in models.items()
]).to_csv(bundle_summary_path, index=False)

print(f"\n{'=' * 50}")
print("ALL OUTPUTS SAVED")
print(f"{'=' * 50}")
print(f"Output directory: {OUTPUT_DIR}")
print(metrics_df)
