"""
ToxNatFilterPipeline/inference/04_predict_leah.py

Applies the current OOF-trained BindCraft and metagenomic ToxFilter bundles to
the Leah 12k embeddings. The bundles contain fitted sklearn Pipelines, including
the selected PCA step, so this script scores raw embedding columns directly.

Operating points:
  - BC:   CV threshold for 70% precision
  - META: OOF threshold giving highest MCC (best_oof_threshold from the
          mcc_summary_meta.json produced by the MCC threshold scan)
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
import json
import os
import pickle
import sys

sys.path.insert(0, str(_find_repo_root()))
from colors import GENERATED, NATURAL, TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP
from figures.figure_style import FS
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside
from figures.cm_plotnine import cm_style, CM_COUNT_SIZE, CM_PCT_SIZE

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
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


def _darken(hex_color: str, factor: float = 0.6) -> str:
    """Return an opaque, lower-luminance version of a fill hex.

    Accepts #RRGGBB or #RRGGBBAA (the alpha byte is dropped) and multiplies the
    RGB channels by `factor` so violin/boxplot borders read as a darker shade of
    the fill already in place.
    """
    h = hex_color.lstrip("#")[:6]
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, round(c * factor))) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


# ==================== CONFIGURATION ====================

SCRIPT_DIR = Path(__file__).resolve().parent

# Default = m_conditional (non-addM) Leah embeddings: the manuscript run (218 predicted
# toxic at P75). The addM variant embeds with a prepended Met and lands 343 toxic in
# outputs_04_LEAH_mpnn_addM; it is NOT the figure we show.
from data_paths import LEAH_MPNN_EMBEDDINGS, LEAH_RESULTS   # noqa: E402
EMBEDDINGS_CSV = str(LEAH_MPNN_EMBEDDINGS)
RESULTS_CSV = str(LEAH_RESULTS)
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_04_LEAH_mpnn")

BC_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")
META_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/AP-based_META/toxfilter_meta_pca300_oof.pkl")
META_MCC_JSON = str(_REPO / "ToxNatFilterPipeline/outputs_model_training_0611/seed_5132030/outputs_01_AP_META_Training_OOF/OOF_CV/mcc_summary_meta.json")

ID_COL = "global_id"
SEQ_COL = "sequence"
LABEL_COL = "leah_12k_detected"
TWIST_COL = "leah_12k_twist_dna_detected"
N_EMBED_DIMS = 960

# Leah label convention:
#   True  = detected/recovered = nontoxic (0)
#   False = not detected       = toxic    (1)
LABEL_MAP = {True: 0, False: 1, "true": 0, "false": 1, "True": 0, "False": 1}

OPERATING_PRECISION_TARGET = {
    "BC": 0.75,
}

MODEL_COLORS = {"BC": TOX_CM_CMAP, "META": META_CM_CMAP}
LINE_COLORS = {"BC": GENERATED, "META": NATURAL}
MODEL_DISPLAY = {"BC": "BindCraft", "META": "Metagenomic"}  # readable legend labels
CLASS_LABELS = ["recovered", "not recovered"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=EMBEDDINGS_CSV)
    parser.add_argument("--results-csv", default=RESULTS_CSV)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--bc-bundle", default=BC_BUNDLE_PATH)
    parser.add_argument("--meta-bundle", default=META_BUNDLE_PATH)
    parser.add_argument("--id-col", default=ID_COL)
    parser.add_argument("--label", default=LABEL_COL, dest="label_col")
    parser.add_argument("--no-twist-filter", action="store_true")
    parser.add_argument("--meta-mcc-json", default=META_MCC_JSON,
                        help="Path to mcc_summary_meta.json. META threshold is the "
                             "'best_oof_threshold' (highest-MCC OOF threshold) from this file.")
    parser.add_argument("--meta-threshold", type=float, default=None,
                        help="Direct threshold value for META (overrides --meta-mcc-json). "
                             "Example: --meta-threshold 0.103435")
    return parser.parse_args()


def load_oof_bundle(tag, path, meta_mcc_json=None, meta_threshold=None):
    print(f"Loading {tag} bundle from {path} ...")
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    if "pipeline" not in bundle:
        raise KeyError(f"{path} does not contain a fitted 'pipeline' key.")

    if tag == "META" and meta_threshold is not None:
        threshold = float(meta_threshold)
        target_p = None
        print(f"  META threshold (direct override): {threshold:.6g}")
    elif tag == "META":
        if not meta_mcc_json:
            raise ValueError(
                "META requires --meta-mcc-json (or --meta-threshold). "
                "No threshold source provided."
            )
        with open(meta_mcc_json) as f:
            scan = json.load(f)
        threshold = float(scan["best_oof_threshold"])
        target_p = None
        print(
            f"  META threshold selected by max OOF MCC from {meta_mcc_json}: "
            f"oof_mcc={scan.get('best_oof_mcc'):.3f}  threshold={threshold:.6g}"
        )
    else:
        target_p = OPERATING_PRECISION_TARGET[tag]
        threshold = bundle.get("thresholds", {}).get(target_p, np.nan)
        if threshold is None or not np.isfinite(threshold):
            raise ValueError(
                f"{tag} bundle has no reachable threshold for precision target "
                f"{target_p:.3f}."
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
    cm_plot_df = pl.DataFrame({
        "actual": [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        "predicted": ["nontoxic", "toxic", "nontoxic", "toxic"],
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
        pln.ggplot(cm_plot_df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="white", size=1.5)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13, nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(MODEL_COLORS[model_name], limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["recovered", "not recovered"])
        + pln.labs(x="Predicted", y="Actual", fill="% of predicted")
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(
            axis_title=pln.element_text(size=15),
            axis_text=pln.element_text(size=13),
            legend_title=pln.element_text(size=12),
            legend_text=pln.element_text(size=11),
        )
    )


def compute_ke_ratio(seq: str) -> float:
    s = (seq or "").upper()
    return (s.count("K") + s.count("E")) / len(s) if s else 0.0


def plot_ke_by_cm_cell(pred_df: pd.DataFrame, output_dir: str):
    """Violin+boxplot of K+E ratio for each of the 4 BC confusion matrix cells."""
    df = pred_df.dropna(subset=["label", "pred_BC", "sequence"]).copy()
    df["ratio_KE"] = df["sequence"].apply(compute_ke_ratio)

    # CM cell labels matching the confusion matrix: (actual_label, predicted)
    def _cell(row):
        lbl = "not recovered" if row["label"] == 1 else "recovered"
        pred = "toxic" if row["pred_BC"] == 1 else "nontoxic"
        return f"{pred}\n{lbl}"

    df["cm_cell"] = df.apply(_cell, axis=1)
    df["predicted"] = df["pred_BC"].map({1: "toxic", 0: "nontoxic"})

    cell_order = [
        "toxic\nnot recovered",
        "nontoxic\nnot recovered",
        "toxic\nrecovered",
        "nontoxic\nrecovered",
    ]
    df["cm_cell"] = pd.Categorical(df["cm_cell"], categories=cell_order, ordered=True)

    # Pairwise Mann-Whitney with BH-FDR across all 6 pairs
    cells = [c for c in cell_order if c in df["cm_cell"].cat.categories]
    pairs, pvals = [], []
    for i, ca in enumerate(cells):
        for cb in cells[i+1:]:
            a = df[df["cm_cell"] == ca]["ratio_KE"].values
            b = df[df["cm_cell"] == cb]["ratio_KE"].values
            if len(a) >= 2 and len(b) >= 2:
                _, p = mannwhitneyu(a, b, alternative="two-sided")
                pairs.append((ca, cb))
                pvals.append(p)

    stats_rows = []
    if pvals:
        _, p_fdr, _, _ = multipletests(pvals, method="fdr_bh")
        for (ca, cb), p_raw, p_adj in zip(pairs, pvals, p_fdr):
            a = df[df["cm_cell"] == ca]["ratio_KE"].values
            b = df[df["cm_cell"] == cb]["ratio_KE"].values
            stats_rows.append({
                "group_a": ca.replace("\n", "/"),
                "group_b": cb.replace("\n", "/"),
                "n_a": len(a),
                "n_b": len(b),
                "mean_a": float(a.mean()),
                "mean_b": float(b.mean()),
                "p_value": p_raw,
                "p_fdr": p_adj,
                "significant": p_adj < 0.05,
            })

    stats_df = pd.DataFrame(stats_rows)
    stats_path = os.path.join(output_dir, "ke_by_cm_cell_BC_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"  Saved: {stats_path}")

    # Count per cell for x-axis labels
    counts = df.groupby("cm_cell", observed=True).size().to_dict()
    df["x_label"] = df["cm_cell"].apply(
        lambda c: f"{c}\n(n={counts.get(c, 0):,})"
    )
    label_order = [f"{c}\n(n={counts.get(c, 0):,})" for c in cell_order if c in counts]

    plot_df = df.copy()
    plot_df["x_label"] = pd.Categorical(plot_df["x_label"], categories=label_order, ordered=True)

    p = (
        pln.ggplot(plot_df, pln.aes(x="x_label", y="ratio_KE", fill="predicted"))
        + pln.geom_violin(alpha=0.6, trim=True)
        + pln.geom_boxplot(width=0.08, fill="white", outlier_alpha=0)
        + pln.scale_fill_manual(values={"toxic": TOXIC, "nontoxic": NONTOXIC})
        + pln.labs(
            title="K+E ratio by BC model confusion matrix cell",
            x="Predicted | Actual",
            y="K+E fraction",
            fill="Predicted",
        )
        + pln.theme_bw()
        + paper_theme()
    )
    save_plotnine(p, os.path.join(output_dir, "ke_by_cm_cell_BC"),
                  width_class="intermediate", aspect=0.75)
    print("  Saved: ke_by_cm_cell_BC.png")


def plot_ke_pred_vs_nontox(pred_df: pd.DataFrame, output_dir: str):
    """Violin+boxplot of K+E ratio for predicted toxic vs predicted nontoxic (BC model)."""
    df = pred_df.dropna(subset=["pred_BC", "sequence"]).copy()
    df["ratio_KE"] = df["sequence"].apply(compute_ke_ratio)
    df["predicted"] = df["pred_BC"].map({1: "toxic", 0: "nontoxic"})
    df["predicted"] = pd.Categorical(df["predicted"], categories=["toxic", "nontoxic"], ordered=True)

    a = df[df["pred_BC"] == 1]["ratio_KE"].values
    b = df[df["pred_BC"] == 0]["ratio_KE"].values
    p_val = np.nan
    if len(a) >= 2 and len(b) >= 2:
        _, p_val = mannwhitneyu(a, b, alternative="two-sided")

    n_toxic = len(a)
    n_nontoxic = len(b)

    stats_df = pd.DataFrame([{
        "group_a": "toxic",
        "group_b": "nontoxic",
        "n_a": n_toxic,
        "n_b": n_nontoxic,
        "mean_a": float(a.mean()) if len(a) else np.nan,
        "mean_b": float(b.mean()) if len(b) else np.nan,
        "p_value": p_val,
    }])
    stats_path = os.path.join(output_dir, "ke_predicted_BC_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"  Saved: {stats_path}")

    # Pairwise significance shown as a bracket + stars (from the Mann-Whitney p above),
    # not a p-value subtitle.
    def _sig_stars(pv):
        if not np.isfinite(pv):
            return "n.s."
        for thr, s in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (5e-2, "*")):
            if pv < thr:
                return s
        return "n.s."

    counts = {"toxic": n_toxic, "nontoxic": n_nontoxic}
    df["x_label"] = df["predicted"].apply(lambda c: f"{c}\n(n={counts[c]:,})")
    label_order = [f"toxic\n(n={n_toxic:,})", f"nontoxic\n(n={n_nontoxic:,})"]
    df["x_label"] = pd.Categorical(df["x_label"], categories=label_order, ordered=True)

    # Bracket connecting the two categories (discrete x positions 1 and 2), just above data.
    y_top = float(df["ratio_KE"].max())
    bar_y = y_top + 0.04
    tick = 0.02
    bracket = pd.DataFrame({
        "x":    [1.0, 1.0, 2.0],
        "xend": [2.0, 1.0, 2.0],
        "y":    [bar_y, bar_y, bar_y],
        "yend": [bar_y, bar_y - tick, bar_y - tick],
    })

    p = (
        pln.ggplot(df, pln.aes(x="x_label", y="ratio_KE", fill="predicted", color="predicted"))
        + pln.geom_violin(alpha=0.6, trim=True)
        + pln.geom_boxplot(width=0.08, fill="white", outlier_alpha=0)
        + pln.scale_fill_manual(values={"toxic": TOXIC, "nontoxic": NONTOXIC})
        + pln.scale_color_manual(
            values={"toxic": _darken(TOXIC), "nontoxic": _darken(NONTOXIC)}, guide=None)
        + pln.geom_segment(pln.aes(x="x", xend="xend", y="y", yend="yend"),
                           data=bracket, inherit_aes=False, size=0.5)
        + pln.annotate("text", x=1.5, y=bar_y + 0.025, label=_sig_stars(p_val),
                       size=FS["annot"])
        + pln.expand_limits(y=bar_y + 0.08)
        + pln.labs(
            x="Predicted",
            y="K+E fraction",
            fill="Predicted",
        )
        + pln.theme_bw()
        + paper_theme()
    )
    # Figure 5c. bbox_inches='tight' dropped -- figures/CLAUDE.md forbids it because it
    # silently changes the physical width, which is the whole point of a width class.
    save_plotnine(p, os.path.join(output_dir, "ke_predicted_toxic_vs_nontoxic_BC"),
                  width_class="one_col", aspect=1.0)
    print("  Saved: ke_predicted_toxic_vs_nontoxic_BC.png")


# One width for the PR and ROC panels, matching figures/scripts/replot_01_curves.py.
# The ROC needs 3.6 in because it carries per-model AUC annotations AND a titled legend,
# which crowd each other at the repo's usual 2.56 in; the PR would fit at 2.56, but the two
# are read as a pair and a narrower PR beside a wider ROC reads as a rendering mistake.
# Point sizes are absolute, so identical FS text also looks larger in the narrower panel.
CURVE_W_IN, CURVE_ASPECT = 3.6, 0.875


def _metric_labels(curve_df, metric_col, metric_name, extra=None):
    """Legend labels with each model's headline metric folded in.

    The number goes in the legend rather than in a corner annotation. A ROC curve hugs the
    top-left and a PR curve occupies the middle band, so a free-floating text block in any
    corner collides with the data as soon as the numbers change -- which is exactly what
    happened when these AUCs were annotated at the top left. The legend is the one box on
    the panel that is reserved and guaranteed curve-free.

    Both metrics are constant per model in the CSVs, so .first() is the whole value.
    """
    if metric_col not in curve_df.columns:
        return dict(extra or {})
    labels = {m: f"{MODEL_DISPLAY.get(m, m)} ({metric_name} = {v:.3f})"
              for m, v in curve_df.groupby("model")[metric_col].first().items()}
    labels.update(extra or {})
    return labels


def _roc_legend_corner(output_dir):
    """Where the ROC legend goes, as legend_inside() kwargs.

    Bottom-right everywhere EXCEPT the no-MPNN arm. That arm's curves sit at or below the
    diagonal (BC AUC 0.342, META 0.469), so both of them plus the random-classifier line
    run straight through the bottom-right corner and the legend lands on top of the data.
    Top-LEFT is the corner they leave empty -- top-right is not, because every curve
    converges on (1, 1) there. The MPNN arm's curves bow above the diagonal and leave the
    bottom-right empty, which is why it keeps the repo-standard placement. Keyed off the
    output directory because the two arms are the same script invoked twice with a
    different --output-dir.
    """
    if "no_mpnn" in os.path.basename(os.path.normpath(output_dir)):
        return dict(x=.02, y=.98, xj=0, yj=1)   # top-left
    return dict(x=.98, y=.02, xj=1, yj=0)       # bottom-right


def plot_curves(curve_df, curve_type, output_dir):
    # Same spec as the matched overlays in 01b / aux_replot_pr_overlay_matched and as
    # replot_01_curves.py: theme_bw + paper_theme, no title, geom_line 1.1, dashed #CCCCCC
    # baseline, xlim(0,1) with y free, legend inside, 600-dpi PNG at CURVE_W_IN.
    if curve_type == "roc":
        x_col, y_col = "fpr", "tpr"
        fname = "roc_overlay_leah"
        x_lab, y_lab = "False positive rate", "True positive rate"
        rnd = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                            "model": ["Random classifier", "Random classifier"]})
        plot_data = pd.concat([curve_df, rnd], ignore_index=True)
        color_map = {**LINE_COLORS, "Random classifier": "#CCCCCC"}
        linetype_map = {**{k: "solid" for k in LINE_COLORS}, "Random classifier": "dashed"}
        labels = _metric_labels(curve_df, "roc_auc", "AUC",
                                {"Random classifier": "Random classifier"})
        p = (
            pln.ggplot(plot_data, pln.aes(x=x_col, y=y_col, color="model", linetype="model"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(values=color_map, labels=labels)
            + pln.scale_linetype_manual(values=linetype_map, labels=labels)
            + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
            + pln.labs(x=x_lab, y=y_lab, color="Toxicity Classifier Model",
                       linetype="Toxicity Classifier Model")
            + pln.theme_bw()
            + paper_theme()
            + legend_inside(**_roc_legend_corner(output_dir))
        )
    else:
        x_col, y_col = "recall", "precision"
        fname = "pr_overlay_leah"
        x_lab, y_lab = "Recall", "Precision"
        p = (
            pln.ggplot(curve_df, pln.aes(x=x_col, y=y_col, color="model"))
            + pln.geom_line(size=1.1)
            + pln.scale_color_manual(
                values=LINE_COLORS,
                labels=_metric_labels(curve_df, "avg_precision", "AP"))
            + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
            + pln.labs(x=x_lab, y=y_lab, color="Toxicity Classifier Model")
            + pln.theme_bw()
            + paper_theme()
            + legend_inside()
        )
    save_plotnine(p, os.path.join(output_dir, fname),
                  width_in=CURVE_W_IN, aspect=CURVE_ASPECT)
    print(f"  Saved: {fname}.png")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
    models = {
        "BC": load_oof_bundle("BC", args.bc_bundle),
        "META": load_oof_bundle("META", args.meta_bundle,
                                meta_mcc_json=args.meta_mcc_json,
                                meta_threshold=args.meta_threshold),
    }

    print(f"\nLoading embeddings from {args.embeddings} ...")
    df = pl.read_csv(args.embeddings, ignore_errors=True)

    missing_embed = [c for c in feature_cols if c not in df.columns]
    if missing_embed:
        sys.exit(f"Embedding columns missing from CSV. First missing: {missing_embed[0]}")
    if args.id_col not in df.columns:
        sys.exit(f"ID column '{args.id_col}' not found.")

    print(f"  {len(df):,} sequences")

    if not args.no_twist_filter:
        if TWIST_COL not in df.columns:
            results = pl.read_csv(args.results_csv, ignore_errors=True).select([args.id_col, TWIST_COL])
            df = df.join(results, on=args.id_col, how="left")
            print(f"  Joined '{TWIST_COL}' from {args.results_csv}")
        if TWIST_COL in df.columns:
            before = len(df)
            df = df.filter(pl.col(TWIST_COL).cast(pl.Utf8).str.to_lowercase() == "true")
            print(f"  Twist DNA detected filter: {len(df):,} / {before:,} rows kept")

    has_labels = bool(args.label_col) and args.label_col in df.columns
    if args.label_col and not has_labels:
        print(f"  WARNING: label column '{args.label_col}' not found - skipping metrics.")

    y_true = None
    if has_labels:
        mapped = [LABEL_MAP.get(v, v) for v in df[args.label_col].to_list()]
        df = df.with_columns(pl.Series("_label", mapped, dtype=pl.Int8))
        y_true = df["_label"].to_numpy()
        print(f"  Labels: {int((y_true == 1).sum())} toxic / {int((y_true == 0).sum())} nontoxic")

    X_raw = df.select(feature_cols).to_numpy()
    ids = df[args.id_col].to_list()
    seqs = df[SEQ_COL].to_list() if SEQ_COL in df.columns else [None] * len(ids)

    pred_df = pd.DataFrame({args.id_col: ids, "sequence": seqs})
    if has_labels:
        pred_df["label"] = y_true
    metrics_rows = []
    long_prediction_rows = []
    roc_rows = []
    pr_rows = []

    for model_name, model_info in models.items():
        print(f"\n{'=' * 50}\nModel: {model_name}  (n={len(df):,})\n{'=' * 50}")

        scores, score_method = estimator_scores(model_info["pipeline"], X_raw)
        preds = (scores >= model_info["threshold"]).astype(int)

        pred_df[f"pred_{model_name}"] = preds
        pred_df[f"score_toxic_{model_name}"] = scores
        pred_df[f"threshold_{model_name}"] = model_info["threshold"]

        long_prediction_rows.extend({
            "model": model_name,
            args.id_col: ids[i],
            "score": float(scores[i]),
            "prediction": int(preds[i]),
            "threshold": model_info["threshold"],
            "threshold_precision_target": model_info["threshold_target"],
            **({"label": int(y_true[i])} if has_labels else {}),
        } for i in range(len(ids)))

        print(f"  Score method: {score_method}")
        tgt = model_info["threshold_target"]
        tgt_label = f"CV P{int(tgt * 100)}" if tgt is not None else "MCC-optimal"
        print(f"  Threshold:    {model_info['threshold']:.3f} ({tgt_label})")
        print(f"  Predicted toxic: {int(preds.sum()):,} / {len(preds):,}")

        if has_labels:
            acc = accuracy_score(y_true, preds)
            prec = precision_score(y_true, preds, zero_division=0)
            rec = recall_score(y_true, preds, zero_division=0)
            f05 = fbeta_score(y_true, preds, beta=0.5, zero_division=0)
            f1 = f1_score(y_true, preds, zero_division=0)
            mcc = matthews_corrcoef(y_true, preds)
            ap = average_precision_score(y_true, scores, pos_label=1)
            auc = roc_auc_score(y_true, scores)

            print(
                f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  "
                f"f05={f05:.3f}  f1={f1:.3f}  mcc={mcc:.3f}  AP={ap:.3f}  AUC={auc:.3f}"
            )
            metrics_rows.append({
                "model": model_name,
                "n": len(df),
                "n_toxic": int((y_true == 1).sum()),
                "n_predicted_toxic": int(preds.sum()),
                "threshold": model_info["threshold"],
                "threshold_precision_target": model_info["threshold_target"],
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

            cm = confusion_matrix(y_true, preds)
            stem = os.path.join(args.output_dir, f"confusion_matrix_{model_name}")
            save_plotnine(make_cm_plot(cm, model_name),
                          stem, width_in=6.0, aspect=0.82)
            print(f"  Saved: {os.path.basename(stem)}.png")

            if model_name == "BC":
                plot_ke_by_cm_cell(pred_df, args.output_dir)

        if model_name == "BC":
            plot_ke_pred_vs_nontox(pred_df, args.output_dir)

        if has_labels:
            fpr, tpr, roc_thresholds = roc_curve(y_true, scores, pos_label=1)
            for x, y, t in zip(fpr, tpr, roc_thresholds):
                roc_rows.append({
                    "model": model_name,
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
                    "precision": float(p),
                    "recall": float(r),
                    "threshold": float(t) if np.isfinite(t) else np.nan,
                    "avg_precision": ap,
                })

    predictions_path = os.path.join(args.output_dir, "predictions.csv")
    long_predictions_path = os.path.join(args.output_dir, "predictions_long.csv")
    bundle_summary_path = os.path.join(args.output_dir, "bundle_summary.csv")
    pred_df.to_csv(predictions_path, index=False)
    pd.DataFrame(long_prediction_rows).to_csv(long_predictions_path, index=False)
    print(f"\nSaved predictions -> {predictions_path}")
    print(f"Saved long predictions -> {long_predictions_path}")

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

    if metrics_rows:
        metrics_path = os.path.join(args.output_dir, "performance_metrics.csv")
        pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
        pd.DataFrame(roc_rows).to_csv(os.path.join(args.output_dir, "roc_curves_leah.csv"), index=False)
        pd.DataFrame(pr_rows).to_csv(os.path.join(args.output_dir, "pr_curves_leah.csv"), index=False)
        plot_curves(pd.DataFrame(roc_rows), "roc", args.output_dir)
        plot_curves(pd.DataFrame(pr_rows), "pr", args.output_dir)
        print(f"Saved metrics -> {metrics_path}")

    print(f"\nDone. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
