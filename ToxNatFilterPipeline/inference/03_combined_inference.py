"""Evaluate the focused BC ToxFilter with the three-class NatFilter on test splits.

Writes predictions, confusion matrices, counts, and toxicity performance.
Evaluates NatFilter argmax and a ratio override: change BindCraft to metagenomic
when P(meta)/(P(meta)+P(bc)) meets the threshold. UniRef calls are unchanged.
A sequence passes when ToxFilter calls nontoxic and NatFilter calls metagenomic or UniRef.
See FIGURES.md for the thresholded outputs used in the manuscript.
"""
from pathlib import Path

_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


# ==================== CONFIGURATION ====================
import sys as _sys                                        # noqa: E402
_sys.path.insert(0, str(_REPO))
from data_paths import CANONICAL_SPLITS                    # noqa: E402
SPLITS_DIR = str(CANONICAL_SPLITS)   # was holdoutDoubleFilter_splits_revamped_OOF_0513 (did not exist)


def _no_embed(df):
    """Drop embedding columns from prediction exports; embeddings remain in the splits."""
    cols = [c for c in df.columns if not c.startswith("column_")]
    return df.select(cols) if len(cols) != len(df.columns) else df
# Defaults point at the canonical mfix0611 bundle, representative seed 5132030.
# The orchestrator overrides these per seed; they matter only for a standalone run.
BC_TOX_MODEL = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")
NAT_MODEL = str(_REPO / "models/mfix0611/seed_5132030/natfilter_pca20.pkl")

OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_03_DoubleFilter_inference_p75")
OUTPUT_DIR_THRESH = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_03_thresh_p75")

N_EMBED_DIMS = 960
NAT_THRESHOLD = 0.2
TOX_PRECISION_TARGET = 0.75
# =======================================================

import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "ToxNatFilterPipeline" / "bindcraft_rescue_pipeline"))
from colors import naturalness_cm_colors
from figures.plotnine_style import save_plotnine  # noqa: E402
from figures.cm_plotnine import cm_style  # noqa: E402
import rescue_lib as _rescue_lib  # noqa: E402  single source of truth for the nat override


parser = argparse.ArgumentParser(description="Focused BC-ToxFilter + NatFilter combined inference")
parser.add_argument("--splits-dir", default=SPLITS_DIR)
parser.add_argument("--bc-tox-model", default=BC_TOX_MODEL)
parser.add_argument("--nat-model", default=NAT_MODEL)
parser.add_argument("--output-dir", default=OUTPUT_DIR)
parser.add_argument("--output-dir-thresh", default=OUTPUT_DIR_THRESH)
parser.add_argument("--nat-threshold", type=float, default=NAT_THRESHOLD)
parser.add_argument("--nat-arm", choices=["natural", "meta"], default="natural",
                    help="Which classes the ratio override promotes toward. 'natural' "
                         "(default, canonical) = metagenomic OR uniref. 'meta' = the legacy "
                         "metagenomic-only numerator that produced outputs_03_thresh_p75.")
parser.add_argument("--tox-precision-target", type=float, default=TOX_PRECISION_TARGET,
                    help="Precision target key used to pull threshold from the BC tox bundle.")
parser.add_argument("--bc-tox-threshold", type=float, default=None,
                    help="Override the BC tox threshold directly.")
args = parser.parse_args()

SPLITS_DIR = args.splits_dir
BC_TOX_MODEL = args.bc_tox_model
NAT_MODEL = args.nat_model
OUTPUT_DIR = args.output_dir
OUTPUT_DIR_THRESH = args.output_dir_thresh
NAT_THRESHOLD = args.nat_threshold
NAT_ARM = args.nat_arm
# The legacy meta-only tree keeps its shipped name; the canonical natural-arm tree gets its
# own, so a canonical run can never overwrite the published meta-only figures' inputs.
if NAT_ARM == "natural":
    OUTPUT_DIR_THRESH = OUTPUT_DIR_THRESH.replace("outputs_03_thresh_", "outputs_03_threshnat_")
TOX_PRECISION_TARGET = args.tox_precision_target

for d in [OUTPUT_DIR, OUTPUT_DIR_THRESH]:
    os.makedirs(d, exist_ok=True)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
NAT_DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]
NAT_LABEL_MAP = {cls: i for i, cls in enumerate(NAT_CLASSES)}
NAT_IDX_TO_STR = {i: cls for i, cls in enumerate(NAT_CLASSES)}
META_IDX = NAT_CLASSES.index("metagenomic")
BC_IDX = NAT_CLASSES.index("bindcraft")
UNIREF_IDX = NAT_CLASSES.index("uniref")


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _positive_scores(raw_scores):
    raw_scores = np.asarray(raw_scores)
    if raw_scores.ndim == 2:
        return raw_scores[:, 1]
    return raw_scores


def _legacy_estimator(bundle):
    """Return (estimator, transformed-X function) for old clf/pca bundles."""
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
    raise TypeError("Unsupported model bundle: no pipeline/clf/predict")


def predict_scores(bundle, X):
    """Positive-class score. Probability when available, otherwise decision score."""
    if "pipeline" in bundle:
        estimator = bundle["pipeline"]
        if hasattr(estimator, "predict_proba"):
            return estimator.predict_proba(X)[:, 1]
        if hasattr(estimator, "decision_function"):
            return _positive_scores(estimator.decision_function(X))
    elif "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        Xt = transform(X)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(Xt)[:, 1]
        if hasattr(clf, "decision_function"):
            return _positive_scores(clf.decision_function(Xt))
    elif hasattr(bundle, "predict_proba"):
        return bundle.predict_proba(X)[:, 1]
    elif hasattr(bundle, "decision_function"):
        return _positive_scores(bundle.decision_function(X))
    raise TypeError("Unsupported model bundle: no score method")


def predict_proba_multiclass(bundle, X):
    if "pipeline" in bundle:
        return bundle["pipeline"].predict_proba(X)
    if "clf" in bundle:
        clf, transform = _legacy_estimator(bundle)
        return clf.predict_proba(transform(X))
    return bundle.predict_proba(X)


def threshold_from_bundle(bundle, precision_target, explicit_threshold=None):
    if explicit_threshold is not None:
        return float(explicit_threshold), "explicit"

    thresholds = bundle.get("thresholds", {}) if isinstance(bundle, dict) else {}
    keys_to_try = [
        precision_target,
        round(precision_target, 2),
        str(precision_target),
        f"{precision_target:.1f}",
        f"{precision_target:.2f}",
    ]
    for key in keys_to_try:
        if key in thresholds:
            val = thresholds[key]
            if pd.isna(val) or not np.isfinite(val):
                raise ValueError(
                    f"Bundle threshold for precision target {precision_target} "
                    f"(key {key!r}) is non-finite ({val}). This usually means the "
                    "precision target was unreachable during training. Choose a "
                    "lower --tox-precision-target or pass --bc-tox-threshold explicitly."
                )
            return float(val), f"bundle thresholds[{key!r}]"

    if isinstance(bundle, dict) and "threshold" in bundle and not pd.isna(bundle["threshold"]):
        return float(bundle["threshold"]), "bundle scalar threshold"

    raise KeyError(
        f"Could not find threshold for precision target {precision_target}. "
        "Pass --bc-tox-threshold explicitly."
    )


def apply_ratio_threshold(proba, base_pred, threshold, arm="natural"):
    """Delegate to rescue_lib.apply_nat_ratio -- see there for the full contract.

    arm="natural" (CANONICAL): ratio over BOTH natural classes, == P(bc) <= 1 - threshold,
                               and overrides are labelled argmax(metagenomic, uniref).
    arm="meta"    (LEGACY):    metagenomic-only numerator, overrides labelled metagenomic;
                               reproduces outputs_03_thresh_p75 byte-for-byte.

    This used to re-implement the rule while claiming to wrap it, which is how the
    hardcoded metagenomic destination survived here after being questioned in rescue_lib.
    One implementation only -- do not inline it again.
    """
    return _rescue_lib.apply_nat_ratio(proba, base_pred, threshold, arm=arm)


def nat_cm_plot(y_true, y_pred, out_dir):
    # Short axis tick labels for the CM (kept separate from NAT_DISPLAY_LABELS,
    # which is still used by the classification_report).
    nat_cm_labels = ["BindCraft", "Metagenomic", "Uniref50"]
    nat_cm = confusion_matrix(y_true, y_pred, labels=list(range(len(NAT_CLASSES))))
    nat_cm_pct = nat_cm / np.maximum(nat_cm.sum(axis=0, keepdims=True), 1) * 100
    rows = []
    for i, actual in enumerate(nat_cm_labels):
        for j, predicted in enumerate(nat_cm_labels):
            pct = float(nat_cm_pct[i, j])
            rows.append({
                "actual": actual,
                "predicted": predicted,
                "count": int(nat_cm[i, j]),
                "percentage": pct,
                "text_color": "white" if pct > 50 else "black",
                "count_label": str(int(nat_cm[i, j])),
                "pct_label": f"({pct:.1f}%)",
            })
    p = (
        pln.ggplot(pl.DataFrame(rows), pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="#888888", size=1.0)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.18)
        + pln.scale_color_identity()
        + pln.scale_fill_gradientn(colors=naturalness_cm_colors())
        + pln.scale_x_discrete(limits=nat_cm_labels)
        + pln.scale_y_discrete(limits=list(reversed(nat_cm_labels)))
        + pln.labs(x="Predicted", y="Actual", fill="Precision\n(%)")
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(
            axis_title=pln.element_text(size=15),
            axis_text=pln.element_text(size=13),
            axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
            legend_title=pln.element_text(size=12),
            legend_text=pln.element_text(size=11),
        )
    )
    # Class names are the long NAT_DISPLAY_LABELS, so this 3x3 needs the wider column
    # -- same reason natgen and 02's CM do.
    save_plotnine(p, os.path.join(out_dir, "confusion_matrix_natfilter"),
                  width_in=5.625, aspect=0.95)
    print("  Saved: confusion_matrix_natfilter.png")


def run_analysis(test_df, pred_nat, pred_tox_bc, bc_tox_scores, y_nat_true_all, out_dir, tag):
    """Write predictions, NatFilter confusion matrix, and summary counts to out_dir.

    Manuscript consumers use the thresholded output directory. Toxicity performance
    is written separately once to the standard output directory.
    """
    # Both metagenomic and UniRef calls count as natural.
    natfilter_pass = pred_nat != BC_IDX

    results = test_df.with_columns([
        pl.Series("bc_tox_score", bc_tox_scores.tolist()),
        pl.Series("pred_tox_bcmodel", pred_tox_bc.tolist()),
        pl.Series("pred_tox_bc_label", ["nontoxic" if p == 0 else "toxic" for p in pred_tox_bc]),
        pl.Series("pred_nat", pred_nat.tolist()),
        pl.Series("pred_nat_str", [NAT_IDX_TO_STR[p] for p in pred_nat]),
        pl.Series("natfilter_pass", natfilter_pass.tolist()),
    ])
    _no_embed(results).write_csv(os.path.join(out_dir, "test_combined_all_predictions.csv"))

    nat_acc = accuracy_score(y_nat_true_all, pred_nat)
    nat_prec = precision_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    nat_rec = recall_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    nat_f1 = f1_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    print(f"\n  NatFilter [{tag}] acc={nat_acc:.2%} prec={nat_prec:.3f} rec={nat_rec:.3f} f1={nat_f1:.3f}")
    print(classification_report(y_nat_true_all, pred_nat, target_names=NAT_DISPLAY_LABELS))
    nat_cm_plot(y_nat_true_all, pred_nat, out_dir)

    group_double = results.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass"))
    nontox_bc_but_bc_nat = results.filter(
        (pl.col("pred_tox_bcmodel") == 0) & (pl.col("pred_nat_str") == "bindcraft")
    )

    # This step reports group SIZES only (summary_counts.csv + the SUMMARY block); it does
    # not dump per-group members or plot them.
    for label, grp in [
        ("Focused BC-Tox + NatFilter (double pass)", group_double),
    ]:
        print(f"\n  {label}: {len(grp):,}")
        labeled = grp.filter(pl.col("label").is_not_null())
        if len(labeled):
            print("  Actual toxicity among labeled rows:")
            print(labeled["label"].value_counts())

    total = len(results)
    bc_count = results.filter(pl.col("source_class") == "bindcraft").height
    meta_count = results.filter(pl.col("source_class") == "metagenomic").height
    uni_count = results.filter(pl.col("source_class") == "uniref").height
    summary_rows = []
    for lbl, grp in [
        ("double_pass", group_double),
        ("nontoxic_bc_natfilter_bindcraft", nontox_bc_but_bc_nat),
    ]:
        summary_rows.append({
            "group": lbl,
            "n": len(grp),
            "bindcraft": grp.filter(pl.col("source_class") == "bindcraft").height,
            "metagenomic": grp.filter(pl.col("source_class") == "metagenomic").height,
            "uniref": grp.filter(pl.col("source_class") == "uniref").height,
        })
    pl.DataFrame(summary_rows).write_csv(os.path.join(out_dir, "summary_counts.csv"))

    print(f"\n{'=' * 60}\nSUMMARY [{tag}]\n{'=' * 60}")
    for row in summary_rows:
        print(
            f"  {row['group']:30s} {row['n']:>6,} "
            f"bc:{row['bindcraft']}/{bc_count} meta:{row['metagenomic']}/{meta_count} uni:{row['uniref']}/{uni_count}"
        )
    print(f"  Total: {total:,} ({bc_count:,} bc / {meta_count:,} meta / {uni_count:,} uni)")
    print(f"  Outputs -> {out_dir}")


print("Loading models ...")
tox_bc = load_bundle(BC_TOX_MODEL)
nat = load_bundle(NAT_MODEL)
bc_threshold, threshold_source = threshold_from_bundle(
    tox_bc,
    TOX_PRECISION_TARGET,
    explicit_threshold=args.bc_tox_threshold,
)
print(f"  Focused BC ToxFilter: {BC_TOX_MODEL}")
if isinstance(tox_bc, dict):
    print(f"    model_name={tox_bc.get('model_name')} trained_on={tox_bc.get('trained_on')} n_pca={tox_bc.get('n_pca')}")
print(f"    threshold={bc_threshold:.6g} ({threshold_source}; precision target={TOX_PRECISION_TARGET:.0%})")
print(f"  NatFilter: {NAT_MODEL}")

print(f"\nLoading Test_combined.csv from {SPLITS_DIR} ...")
test_df = pl.read_csv(Path(SPLITS_DIR) / "Test_combined.csv")
print(f"  {len(test_df):,} sequences")
print(test_df["source_class"].value_counts())

has_label = test_df.filter(pl.col("label").is_not_null())
X_raw = test_df.select(feature_cols).to_numpy()
X_raw_label = has_label.select(feature_cols).to_numpy()
y_tox_true = has_label["label"].to_numpy()
print(f"  Rows with toxicity label: {len(has_label):,}")

print("\nRunning predictions ...")
bc_tox_scores = predict_scores(tox_bc, X_raw)
pred_tox_bc = (bc_tox_scores >= bc_threshold).astype(int)
pred_nat = predict_class(nat, X_raw)
proba_nat = predict_proba_multiclass(nat, X_raw)
pred_nat_thresh = apply_ratio_threshold(proba_nat, pred_nat, NAT_THRESHOLD, NAT_ARM)
# != BC_IDX, not == META_IDX: under the canonical arm an override may land on uniref.
n_overridden = int(((pred_nat == BC_IDX) & (pred_nat_thresh != BC_IDX)).sum())
print(f"  Ratio threshold {NAT_THRESHOLD} (arm={NAT_ARM}): {n_overridden} "
      f"bindcraft->natural overrides -> {OUTPUT_DIR_THRESH}")

y_nat_true_all = test_df["source_class"].map_elements(
    lambda c: NAT_LABEL_MAP.get(c, -1), return_dtype=pl.Int32
).to_numpy()

bc_scores_labeled = predict_scores(tox_bc, X_raw_label)
pred_tox_bc_labeled = (bc_scores_labeled >= bc_threshold).astype(int)
acc = accuracy_score(y_tox_true, pred_tox_bc_labeled)
prec = precision_score(y_tox_true, pred_tox_bc_labeled, zero_division=0)
rec = recall_score(y_tox_true, pred_tox_bc_labeled, zero_division=0)
f1 = f1_score(y_tox_true, pred_tox_bc_labeled, zero_division=0)
mcc = matthews_corrcoef(y_tox_true, pred_tox_bc_labeled)
cm = confusion_matrix(y_tox_true, pred_tox_bc_labeled)
print(f"\n{'=' * 60}\nFOCUSED BC TOXFILTER PERFORMANCE (labeled rows only)\n{'=' * 60}")
print(f"  acc={acc:.2%} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} mcc={mcc:.3f}")
print(f"  CM (nontoxic=0/toxic=1): {cm}")
pl.DataFrame([{
    "Model": "Focused BC ToxFilter",
    "Threshold": bc_threshold,
    "ThresholdSource": threshold_source,
    "PrecisionTarget": TOX_PRECISION_TARGET,
    "Accuracy": acc,
    "Precision": prec,
    "Recall": rec,
    "F1": f1,
    "MCC": mcc,
}]).write_csv(os.path.join(OUTPUT_DIR, "toxfilter_performance.csv"))

print(f"\n{'=' * 60}\nSTANDARD NATFILTER (argmax)\n{'=' * 60}")
run_analysis(
    test_df, pred_nat, pred_tox_bc, bc_tox_scores,
    y_nat_true_all, OUTPUT_DIR, tag="standard",
)

print(f"\n{'=' * 60}\nTHRESHOLDED NATFILTER (ratio={NAT_THRESHOLD}, arm={NAT_ARM})\n{'=' * 60}")
run_analysis(
    test_df, pred_nat_thresh, pred_tox_bc, bc_tox_scores,
    y_nat_true_all, OUTPUT_DIR_THRESH, tag=f"thresh={NAT_THRESHOLD},arm={NAT_ARM}",
)

print("\nAll outputs saved.")
print(f"  Standard:    {OUTPUT_DIR}")
print(f"  Thresholded: {OUTPUT_DIR_THRESH}")
