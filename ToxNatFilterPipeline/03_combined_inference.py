"""
ToxNatFilterPipeline/03_combined_inference.py

Combined inference using:
  - one focused BindCraft-trained ToxFilter bundle
  - the existing 3-class NatFilter

This version intentionally does not load or use a metagenomic-trained
toxicity head. A sequence passes the double filter when it is predicted
nontoxic by the focused BC ToxFilter and predicted metagenomic/natural by
NatFilter.

NatFilter decision modes:
  Standard    — argmax predicted class
  Thresholded — Option B ratio threshold:
                  if argmax==bindcraft AND P(meta)/(P(meta)+P(bc)) >= threshold,
                  override to metagenomic. UniRef predictions are not overridden.

Usage:
    python 03_combined_inference.py
    python 03_combined_inference.py --tox-precision-target 0.60
    python 03_combined_inference.py --bc-tox-threshold 0.6672902402219302
"""
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]

# ==================== CONFIGURATION ====================
import sys as _sys                                        # noqa: E402
_sys.path.insert(0, str(_REPO))
from data_paths import CANONICAL_SPLITS                    # noqa: E402
SPLITS_DIR = str(CANONICAL_SPLITS)   # was holdoutDoubleFilter_splits_revamped_OOF_0513 (did not exist)


def _no_embed(df):
    """Drop the 960 ESMC embedding columns before writing a per-sequence CSV.

    Every row here is ~12,500 bytes, of which ~12,300 is the embedding re-serialised as
    ASCII floats. The script writes several overlapping subsets of the same table, so the
    embeddings were being written out four times per run, six threshold variants per seed,
    five seeds -- 26 GB where the actual predictions are ~0.5 GB.

    Nothing reads them back: the five external consumers of these files
    (panel_toxicity_funnel_5seed.py, aux_perseed_filter_2x2.py, collate_seed_predictions.py,
    09_shap_pc_property_analysis.py) all use the prediction columns, and 09 re-derives PC
    scores from the split CSVs rather than from here. The embeddings remain available in
    the splits and in df_original.
    """
    cols = [c for c in df.columns if not c.startswith("column_")]
    return df.select(cols) if len(cols) != len(df.columns) else df
# Defaults point at the canonical mfix0611 bundle, representative seed 5132030.
# The orchestrator overrides these per seed; they matter only for a standalone run.
BC_TOX_MODEL = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")
NAT_MODEL = str(_REPO / "models/mfix0611/seed_5132030/natfilter_pca20.pkl")

OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_03_DoubleFilter_inference_p75")
OUTPUT_DIR_THRESH = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_03_thresh_p75")

T2_BINDCRAFT_CSV = str(_REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_7k.csv")
T2_META_CSV = str(_REPO / "data/T2_M1_vs_M2_DESeq2_shrunken_30k.csv")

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
import matplotlib.pyplot as plt
from matplotlib_venn import venn2, venn2_circles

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import (  # noqa: E402
    GENERATED,
    NATURAL,
    NATURALNESS_CM_PALETTE,
    NONTOXIC,
    TOXIC,
)
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402


parser = argparse.ArgumentParser(description="Focused BC-ToxFilter + NatFilter combined inference")
parser.add_argument("--splits-dir", default=SPLITS_DIR)
parser.add_argument("--bc-tox-model", default=BC_TOX_MODEL)
parser.add_argument("--nat-model", default=NAT_MODEL)
parser.add_argument("--output-dir", default=OUTPUT_DIR)
parser.add_argument("--output-dir-thresh", default=OUTPUT_DIR_THRESH)
parser.add_argument("--nat-threshold", type=float, default=NAT_THRESHOLD)
parser.add_argument("--tox-precision-target", type=float, default=TOX_PRECISION_TARGET,
                    help="Precision target key used to pull threshold from the BC tox bundle.")
parser.add_argument("--bc-tox-threshold", type=float, default=None,
                    help="Override the BC tox threshold directly.")
parser.add_argument("--t2-bindcraft-csv", default=T2_BINDCRAFT_CSV)
parser.add_argument("--t2-meta-csv", default=T2_META_CSV)
args = parser.parse_args()

SPLITS_DIR = args.splits_dir
BC_TOX_MODEL = args.bc_tox_model
NAT_MODEL = args.nat_model
OUTPUT_DIR = args.output_dir
OUTPUT_DIR_THRESH = args.output_dir_thresh
NAT_THRESHOLD = args.nat_threshold
TOX_PRECISION_TARGET = args.tox_precision_target
T2_BINDCRAFT_CSV = args.t2_bindcraft_csv
T2_META_CSV = args.t2_meta_csv

for d in [OUTPUT_DIR, OUTPUT_DIR_THRESH]:
    os.makedirs(d, exist_ok=True)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

NAT_CLASSES = ["bindcraft", "metagenomic", "uniref"]
NAT_DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]
NAT_LABEL_MAP = {cls: i for i, cls in enumerate(NAT_CLASSES)}
NAT_IDX_TO_STR = {i: cls for i, cls in enumerate(NAT_CLASSES)}
META_IDX = NAT_CLASSES.index("metagenomic")
BC_IDX = NAT_CLASSES.index("bindcraft")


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


def apply_ratio_threshold(proba, base_pred, threshold):
    ratio = proba[:, META_IDX] / (proba[:, META_IDX] + proba[:, BC_IDX] + 1e-12)
    return np.where((base_pred == BC_IDX) & (ratio >= threshold), META_IDX, base_pred)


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
    venn2_circles(subsets=(1, 1, 1),
                  linewidth=1.0, color="#888888", ax=ax)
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


def _venn_companion_barplot(bc_results, out_dir, fname):
    """Three pie charts, one per Venn region (labeled BindCraft sequences only)."""
    region_defs = [
        ("Nontoxic\nnot metagenomic-like", bc_results.filter(
            (pl.col("pred_tox_bcmodel") == 0) & ~pl.col("natfilter_pass_strict")
        )),
        ("Both filters\npass", bc_results.filter(
            (pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict")
        )),
        ("Metagenomic-like\nnot nontoxic", bc_results.filter(
            (pl.col("pred_tox_bcmodel") != 0) & pl.col("natfilter_pass_strict")
        )),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, (region_label, sub) in zip(axes, region_defs):
        labeled = sub.filter(pl.col("label").is_not_null())
        n = len(labeled)
        n_nontox = labeled.filter(pl.col("label") == 0).height
        n_tox = labeled.filter(pl.col("label") == 1).height
        if n_nontox + n_tox == 0:
            ax.text(0.5, 0.5, "no labeled\nsequences",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=11, color="#888888")
            ax.set_axis_off()
        else:
            ax.pie(
                [n_nontox, n_tox],
                labels=[f"nontoxic\n(n={n_nontox})", f"toxic\n(n={n_tox})"],
                autopct="%1.1f%%",
                colors=[NONTOXIC, TOXIC],
                startangle=90,
                wedgeprops=dict(edgecolor="white"),
            )
        ax.set_title(f"{region_label}\n(n={n:,})", fontsize=12)

    fig.suptitle("Actual toxicity by Venn region\n(labeled BindCraft sequences)", fontsize=14, y=1.05)
    plt.tight_layout()
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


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
        + pln.scale_fill_distiller(type="seq", palette=NATURALNESS_CM_PALETTE, direction=1)
        + pln.scale_x_discrete(limits=nat_cm_labels)
        + pln.scale_y_discrete(limits=list(reversed(nat_cm_labels)))
        + pln.labs(x="Predicted", y="Actual", fill="Precision\n(%)")
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + paper_theme()
        + pln.theme(
            axis_title=pln.element_text(size=15),
            axis_text=pln.element_text(size=13),
            axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
            legend_title=pln.element_text(size=12),
            legend_text=pln.element_text(size=11),
        )
    )
    save_plotnine(p, os.path.join(out_dir, "confusion_matrix_natfilter"),
                  width_in=5.625, aspect=0.95)
    print("  Saved: confusion_matrix_natfilter.png")


def _tox_breakdown_plot(df, tox_label_col, title, fname, out_dir):
    df = df.filter(pl.col("label").is_not_null())
    if len(df) == 0:
        return
    df2 = df.with_columns(
        pl.when(pl.col("label") == 0)
        .then(pl.lit("nontoxic (actual)"))
        .otherwise(pl.lit("toxic (actual)"))
        .alias("actual_tox_label")
    )
    counts = df2.group_by([tox_label_col, "actual_tox_label"]).agg(pl.len().alias("n")).to_pandas()
    (
        pln.ggplot(counts, pln.aes(x=tox_label_col, y="n", fill="actual_tox_label"))
        + pln.geom_bar(stat="identity", position="stack", color="white", size=0.3)
        + pln.scale_fill_manual(values={
            "nontoxic (actual)": NONTOXIC,
            "toxic (actual)": TOXIC,
        }, limits=["nontoxic (actual)", "toxic (actual)"])
        + pln.labs(x="Predicted Toxicity", y="Count", fill="Actual Toxicity", title=title)
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 4))
    ).save(os.path.join(out_dir, fname), dpi=300)
    print(f"  Saved: {fname}")


def _nontox_nat_ratio_plot(nontox_meta_like_df, nontox_bindcraft_like_df, out_dir, fname):
    """Compare actual toxicity among BC-ToxFilter nontoxic rows that pass/fail NatFilter strict."""
    n_pass = len(nontox_meta_like_df)
    n_fail = len(nontox_bindcraft_like_df)
    pass_label = f"Nontoxic + metagenomic-like\n(n={n_pass})"
    fail_label = f"Nontoxic + bindcraft-like\n(n={n_fail})"

    def annotate_tox(df, label):
        return df.filter(pl.col("label").is_not_null()).with_columns([
            pl.when(pl.col("label") == 0)
            .then(pl.lit("nontoxic (actual)"))
            .otherwise(pl.lit("toxic (actual)"))
            .alias("actual_tox_label"),
            pl.lit(label).alias("group"),
        ])

    combined = pl.concat([
        annotate_tox(nontox_meta_like_df, pass_label),
        annotate_tox(nontox_bindcraft_like_df, fail_label),
    ])
    if len(combined) == 0:
        return

    counts = combined.group_by(["group", "actual_tox_label"]).agg(pl.len().alias("n"))
    totals = combined.group_by("group").agg(pl.len().alias("total"))
    plot_df = (
        counts.join(totals, on="group")
        .with_columns((pl.col("n") / pl.col("total")).alias("proportion"))
        .to_pandas()
    )

    actual_order = ["nontoxic (actual)", "toxic (actual)"]
    actual_colors = {
        "nontoxic (actual)": NONTOXIC,
        "toxic (actual)": TOXIC,
    }
    (
        pln.ggplot(plot_df, pln.aes(x="group", y="proportion", fill="actual_tox_label"))
        + pln.geom_bar(stat="identity", position="stack", color="white", size=0.3)
        + pln.scale_fill_manual(values=actual_colors, limits=actual_order)
        + pln.scale_x_discrete(limits=[pass_label, fail_label])
        + pln.labs(
            x="",
            y="Proportion",
            fill="Actual Toxicity",
            title="Focused BC-ToxFilter nontoxic rows:\nNatFilter pass vs bindcraft-like fail",
        )
        + pln.theme_minimal()
        + pln.theme(figure_size=(6, 4))
    ).save(os.path.join(out_dir, fname), dpi=300)
    print(f"  Saved: {fname}")


def _natfilter_misclassification_report(results, out_dir, tag):
    print(f"\n--- NatFilter source flips [{tag}] ---")

    pred_meta_act_bc = results.filter(
        (pl.col("pred_nat_str") == "metagenomic") & (pl.col("source_class") == "bindcraft")
    )
    pred_bc_act_meta = results.filter(
        (pl.col("pred_nat_str") == "bindcraft") & (pl.col("source_class") == "metagenomic")
    )

    print(f"\n  Pred-metagenomic / Actually-BindCraft: {len(pred_meta_act_bc):,}")
    if len(pred_meta_act_bc) > 0:
        _no_embed(pred_meta_act_bc).write_csv(os.path.join(out_dir, "natfilter_pred_meta_actual_bindcraft.csv"))
        print(f"    Focused BC-ToxFilter predictions:\n{pred_meta_act_bc['pred_tox_bc_label'].value_counts()}")
        labeled = pred_meta_act_bc.filter(pl.col("label").is_not_null())
        if len(labeled):
            print(f"    Actual toxicity (n={len(labeled)} labeled):\n{labeled['label'].value_counts()}")
        print("    Saved: natfilter_pred_meta_actual_bindcraft.csv")
    _tox_breakdown_plot(
        pred_meta_act_bc,
        "pred_tox_bc_label",
        "Pred-metagenomic / Actually-BindCraft\n(Focused BC ToxFilter)",
        "natfilter_pred_meta_actual_bindcraft_tox_breakdown.png",
        out_dir,
    )

    print(f"\n  Pred-BindCraft / Actually-metagenomic: {len(pred_bc_act_meta):,}")
    if len(pred_bc_act_meta) > 0:
        _no_embed(pred_bc_act_meta).write_csv(os.path.join(out_dir, "natfilter_pred_bindcraft_actual_meta.csv"))
        print(f"    Focused BC-ToxFilter predictions:\n{pred_bc_act_meta['pred_tox_bc_label'].value_counts()}")
        labeled = pred_bc_act_meta.filter(pl.col("label").is_not_null())
        if len(labeled):
            print(f"    Actual toxicity (n={len(labeled)} labeled):\n{labeled['label'].value_counts()}")
        print("    Saved: natfilter_pred_bindcraft_actual_meta.csv")
    _tox_breakdown_plot(
        pred_bc_act_meta,
        "pred_tox_bc_label",
        "Pred-BindCraft / Actually-Metagenomic\n(Focused BC ToxFilter)",
        "natfilter_pred_bindcraft_actual_meta_tox_breakdown.png",
        out_dir,
    )


def run_analysis(test_df, pred_nat, pred_tox_bc, bc_tox_scores, y_nat_true_all, out_dir, tag, t2_data=None):
    pred_nat_pass_strict = pred_nat == META_IDX
    pred_nat_pass_lenient = pred_nat != BC_IDX

    results = test_df.with_columns([
        pl.Series("bc_tox_score", bc_tox_scores.tolist()),
        pl.Series("pred_tox_bcmodel", pred_tox_bc.tolist()),
        pl.Series("pred_tox_bc_label", ["nontoxic" if p == 0 else "toxic" for p in pred_tox_bc]),
        pl.Series("pred_nat", pred_nat.tolist()),
        pl.Series("pred_nat_str", [NAT_IDX_TO_STR[p] for p in pred_nat]),
        pl.Series("natfilter_pass_strict", pred_nat_pass_strict.tolist()),
        pl.Series("natfilter_pass_lenient", pred_nat_pass_lenient.tolist()),
    ])
    _no_embed(results).write_csv(os.path.join(out_dir, "test_combined_all_predictions.csv"))

    nat_acc = accuracy_score(y_nat_true_all, pred_nat)
    nat_prec = precision_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    nat_rec = recall_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    nat_f1 = f1_score(y_nat_true_all, pred_nat, average="macro", zero_division=0)
    print(f"\n  NatFilter [{tag}] acc={nat_acc:.2%} prec={nat_prec:.3f} rec={nat_rec:.3f} f1={nat_f1:.3f}")
    print(classification_report(y_nat_true_all, pred_nat, target_names=NAT_DISPLAY_LABELS))
    nat_cm_plot(y_nat_true_all, pred_nat, out_dir)

    group_strict = results.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict"))
    group_lenient = results.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_lenient"))
    nontox_bc_but_bc_nat = results.filter(
        (pl.col("pred_tox_bcmodel") == 0) & (pl.col("pred_nat_str") == "bindcraft")
    )

    for label, grp, fname in [
        ("Focused BC-Tox + NatFilter strict", group_strict, "double_filter_focused_bc_strict.csv"),
        ("Focused BC-Tox + NatFilter lenient", group_lenient, "double_filter_focused_bc_lenient.csv"),
    ]:
        print(f"\n  {label}: {len(grp):,}")
        print("  source_class breakdown:")
        print(grp["source_class"].value_counts())
        labeled = grp.filter(pl.col("label").is_not_null())
        if len(labeled):
            print("  Actual toxicity among labeled rows:")
            print(labeled["label"].value_counts())
        _no_embed(grp).write_csv(os.path.join(out_dir, fname))
        print(f"  Saved: {fname}")

    _no_embed(group_strict).write_csv(os.path.join(out_dir, "nontoxic_metagenomic_like_focused_bc.csv"))
    _no_embed(group_lenient).write_csv(os.path.join(out_dir, "nontoxic_metagenomic_or_uniref_like_focused_bc.csv"))
    _no_embed(nontox_bc_but_bc_nat).write_csv(os.path.join(out_dir, "nontoxic_bindcraft_like_focused_bc.csv"))
    print("\n  Focused BC candidate inspection files:")
    print("  Saved: nontoxic_metagenomic_like_focused_bc.csv")
    print("  Saved: nontoxic_metagenomic_or_uniref_like_focused_bc.csv")
    print("  Saved: nontoxic_bindcraft_like_focused_bc.csv")

    _nontox_nat_ratio_plot(
        group_strict,
        nontox_bc_but_bc_nat,
        out_dir,
        "nontoxic_metagenomic_like_vs_bindcraft_like.png",
    )

    # Venn over BindCraft rows, matching the original script's most-used sanity plot.
    bc_results = results.filter(pl.col("source_class") == "bindcraft")
    n_bc_nontoxic = bc_results.filter(pl.col("pred_tox_bcmodel") == 0).height
    n_bc_natural = bc_results.filter(pl.col("natfilter_pass_strict")).height
    n_bc_both = bc_results.filter(
        (pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict")
    ).height
    save_venn_diagram(
        n_bc_nontoxic,
        n_bc_natural,
        n_bc_both,
        title=f"BindCraft pass sets (n={len(bc_results)})\nFocused BC ToxFilter + NatFilter ({tag})",
        fname=os.path.join(out_dir, "venn_focused_bc_bindcraft_only.png"),
    )
    _venn_companion_barplot(bc_results, out_dir, "venn_companion_tox_breakdown.png")

    _tox_breakdown_plot(
        group_strict,
        "pred_tox_bc_label",
        f"Double-filter strict pass toxicity breakdown\n(n={len(group_strict)})",
        "double_filter_strict_tox_breakdown.png",
        out_dir,
    )
    _tox_breakdown_plot(
        nontox_bc_but_bc_nat,
        "pred_tox_bc_label",
        f"Nontoxic by focused BC ToxFilter, NatFilter=bindcraft\n(n={len(nontox_bc_but_bc_nat)})",
        "nontox_but_natfilter_bindcraft_breakdown.png",
        out_dir,
    )

    if t2_data is not None and len(group_strict) > 0:
        joined = group_strict.join(t2_data, on="ID", how="inner")
        if len(joined):
            _no_embed(joined).write_csv(os.path.join(out_dir, "double_filter_focused_bc_strict_t2_data.csv"))
            print(f"\n  Strict double-filter T2 overlap: {len(joined):,}")
            stat_cols = [c for c in ["source_class", "ID", "baseMean", "log2FoldChange", "padj"]
                         if c in joined.columns]
            if stat_cols:
                print(joined.select(stat_cols).sort("log2FoldChange", descending=True).head(5))

    _natfilter_misclassification_report(results, out_dir, tag)

    total = len(results)
    bc_count = results.filter(pl.col("source_class") == "bindcraft").height
    meta_count = results.filter(pl.col("source_class") == "metagenomic").height
    uni_count = results.filter(pl.col("source_class") == "uniref").height
    summary_rows = []
    for lbl, grp in [
        ("strict", group_strict),
        ("lenient", group_lenient),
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
pred_nat_thresh = apply_ratio_threshold(proba_nat, pred_nat, NAT_THRESHOLD)
n_overridden = int(((pred_nat == BC_IDX) & (pred_nat_thresh == META_IDX)).sum())
print(f"  Ratio threshold {NAT_THRESHOLD}: {n_overridden} bindcraft->metagenomic overrides")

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

t2_data = None
try:
    t2_bc = pl.read_csv(T2_BINDCRAFT_CSV, ignore_errors=True)
    t2_meta = pl.read_csv(T2_META_CSV, ignore_errors=True)
    t2_data = pl.concat([t2_bc, t2_meta], how="diagonal")
    print(f"\n  Loaded T2 data: {len(t2_bc):,} bindcraft + {len(t2_meta):,} metagenomic")
except FileNotFoundError as exc:
    print(f"\n  WARNING: T2 data file not found ({exc}) -- skipping cross-reference.")

print(f"\n{'=' * 60}\nSTANDARD NATFILTER (argmax)\n{'=' * 60}")
run_analysis(
    test_df, pred_nat, pred_tox_bc, bc_tox_scores,
    y_nat_true_all, OUTPUT_DIR, tag="standard", t2_data=t2_data,
)

print(f"\n{'=' * 60}\nTHRESHOLDED NATFILTER (ratio={NAT_THRESHOLD})\n{'=' * 60}")
run_analysis(
    test_df, pred_nat_thresh, pred_tox_bc, bc_tox_scores,
    y_nat_true_all, OUTPUT_DIR_THRESH, tag=f"thresh={NAT_THRESHOLD}", t2_data=t2_data,
)

print("\nAll outputs saved.")
print(f"  Standard:    {OUTPUT_DIR}")
print(f"  Thresholded: {OUTPUT_DIR_THRESH}")
