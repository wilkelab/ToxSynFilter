"""
ToxNatFilterPipeline/04c_predict_kaci_ivtt.py

Single-seed ToxFilter inference on Kaci's IVTT panel, scored against the
"IVTT toxicity" column as ground truth.

Mirrors 04_predict_leah.py (seed 5132030 BC head, precision target 0.75) but swaps
the Leah recovery label for the IVTT yes/no call:

    IVTT toxicity == "yes"  ->  1 (toxic)
    IVTT toxicity == "no"   ->  0 (nontoxic)

Note this is a DIFFERENT ground truth from the GSAF NGS depletion label the model was
trained on: IVTT toxicity is a cell-free translation readout, the training label is an
in-vivo pooled growth-depletion phenotype. See 04d_kaci_ivtt_vs_ngs.py for the direct
comparison of the two labels.

Embeddings: reuses validation/kaci_ivtt/Kaci_ivtt_tox_embeddings.csv as-is. Those were
built from the raw sheet, so '*' and stray spaces tokenize to <unk> (97/116 sequences,
mean 0.9% of the pooled vector). Deliberate choice to stay consistent with the
already-generated predictions_per_seed.csv.

Usage:
    python 04c_predict_kaci_ivtt.py
    python 04c_predict_kaci_ivtt.py --bc-threshold 0.75
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

SCRIPT_DIR = Path(__file__).resolve().parent
_REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(_REPO))

from colors import TOX_CM_CMAP, TOXIC, NONTOXIC          # noqa: E402
from figures.cm_plotnine import cm_style                  # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine  # noqa: E402

# ==================== CONFIGURATION ====================

EMBEDDINGS_CSV = str(_REPO / "validation/kaci_ivtt/Kaci_ivtt_tox_embeddings.csv")
SHEET_CSV = str(_REPO / "validation/kaci_ivtt/Kaci_ivtt_tox.csv")
OUTPUT_DIR = str(_REPO / "ToxNatFilterPipeline/outputs_mfix0611/seed_5132030/outputs_04c_KACI_IVTT")
BC_BUNDLE_PATH = str(_REPO / "models/mfix0611/seed_5132030/AP-based_BC/toxfilter_bc_pca300_oof.pkl")

ID_COL = "ID"
SEQ_COL = "Sequence"
LABEL_COL = "IVTT toxicity"
N_EMBED_DIMS = 960
PRECISION_TARGET = 0.75

CLASS_LABELS = ["nontoxic", "toxic"]   # actual-axis, index 0 / 1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", default=EMBEDDINGS_CSV)
    p.add_argument("--sheet", default=SHEET_CSV,
                   help="Original CSV carrying the IVTT toxicity column.")
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--bc-bundle", default=BC_BUNDLE_PATH)
    p.add_argument("--id-col", default=ID_COL)
    p.add_argument("--label", default=LABEL_COL, dest="label_col")
    p.add_argument("--precision-target", type=float, default=PRECISION_TARGET)
    p.add_argument("--bc-threshold", type=float, default=None,
                   help="Explicit score threshold; overrides --precision-target.")
    p.add_argument("--drop-ids", nargs="*", default=[],
                   help="IDs to exclude (e.g. contradictory duplicates).")
    return p.parse_args()


def load_bundle(path, precision_target, explicit_threshold):
    print(f"Loading BC bundle: {path}")
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if "pipeline" not in bundle:
        raise KeyError(f"{path} has no fitted 'pipeline' key.")

    if explicit_threshold is not None:
        thr, how = float(explicit_threshold), "explicit --bc-threshold"
    else:
        thresholds = bundle.get("thresholds") or {}
        # bundles store keys as float or str depending on vintage
        lookup = {float(k): v for k, v in thresholds.items()}
        if float(precision_target) not in lookup:
            raise KeyError(
                f"precision target {precision_target} not in bundle thresholds "
                f"({sorted(lookup)}); pass --bc-threshold instead."
            )
        thr = float(lookup[float(precision_target)])
        how = f"bundle threshold@P{int(precision_target * 100)}"

    print(f"  model={bundle.get('model_name', '?')}  n_pca={bundle.get('n_pca', '?')}")
    print(f"  threshold={thr:.6f}  ({how})")
    return bundle, thr


def estimator_scores(pipeline, X):
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict(X)


def make_cm_plot(cm):
    """Column-normalised CM, same construction/typography as 04_predict_leah."""
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_pct = np.divide(cm, col_sums, out=np.zeros_like(cm, dtype=float),
                       where=col_sums != 0) * 100
    pcts = [float(cm_pct[0, 0]), float(cm_pct[0, 1]),
            float(cm_pct[1, 0]), float(cm_pct[1, 1])]
    df = pl.DataFrame({
        "actual": [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        "predicted": ["nontoxic", "toxic", "nontoxic", "toxic"],
        "count": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
        "percentage": pcts,
        "text_color": ["white" if p > 50 else "black" for p in pcts],
    }).with_columns([
        pl.col("count").cast(pl.Utf8).alias("count_label"),
        pl.concat_str([pl.lit("("), pl.col("percentage").round(1).cast(pl.Utf8),
                       pl.lit("%)")]).alias("pct_label"),
    ])

    return (
        pln.ggplot(df, pln.aes(x="predicted", y="actual", fill="percentage"))
        + pln.geom_tile(color="white", size=1.5)
        + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=15)
        + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=13,
                        nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(TOX_CM_CMAP, limits=(0, 100))
        + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
        + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
        + pln.labs(x="Predicted (ToxFilter BC)", y="Actual (IVTT toxicity)",
                   fill="% of predicted")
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


def make_score_plot(scores, y_true, threshold):
    df = pl.DataFrame({
        "score": scores,
        "actual": ["toxic (IVTT)" if v == 1 else "nontoxic (IVTT)" for v in y_true],
    })
    return (
        pln.ggplot(df, pln.aes(x="score", fill="actual"))
        + pln.geom_histogram(bins=30, alpha=0.65, position="identity")
        + pln.geom_vline(xintercept=threshold, linetype="dashed", color="black")
        + pln.scale_fill_manual(values={"toxic (IVTT)": TOXIC,
                                        "nontoxic (IVTT)": NONTOXIC})
        + pln.labs(x="ToxFilter BC score", y="Count", fill="IVTT toxicity")
        + paper_theme()
    )


def make_roc_pr_plots(scores, y_true):
    fpr, tpr, _ = roc_curve(y_true, scores)
    auroc = roc_auc_score(y_true, scores)
    roc_df = pl.DataFrame({"fpr": fpr, "tpr": tpr})
    roc = (
        pln.ggplot(roc_df, pln.aes(x="fpr", y="tpr"))
        + pln.geom_line(color=TOXIC, size=1)
        + pln.geom_abline(slope=1, intercept=0, linetype="dashed", color="grey")
        + pln.labs(x="False positive rate", y="True positive rate",
                   title=f"AUROC = {auroc:.3f}")
        + pln.coord_fixed(ratio=1)
        + paper_theme()
    )

    prec, rec, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    baseline = float(np.mean(y_true))
    pr_df = pl.DataFrame({"recall": rec, "precision": prec})
    pr = (
        pln.ggplot(pr_df, pln.aes(x="recall", y="precision"))
        + pln.geom_line(color=TOXIC, size=1)
        + pln.geom_hline(yintercept=baseline, linetype="dashed", color="grey")
        + pln.labs(x="Recall", y="Precision",
                   title=f"AP = {ap:.3f} (baseline {baseline:.3f})")
        + pln.coord_fixed(ratio=1)
        + paper_theme()
    )
    return roc, pr, auroc, ap


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- load embeddings + IVTT labels ----
    emb = pl.read_csv(args.embeddings)
    sheet = pl.read_csv(args.sheet, encoding="utf8-lossy")
    sheet = sheet.rename({c: c.lstrip("﻿") for c in sheet.columns})
    if args.label_col not in sheet.columns:
        raise ValueError(f"'{args.label_col}' not in {args.sheet}: {sheet.columns}")

    # embeddings written with --keep-cols already carry the label; don't join a duplicate
    if args.label_col in emb.columns:
        df = emb
        print(f"\nEmbeddings: {emb.height} (label column already present, no join)")
    else:
        df = emb.join(sheet.select([args.id_col, args.label_col]),
                      on=args.id_col, how="inner")
        print(f"\nEmbeddings: {emb.height}  sheet: {sheet.height}  joined: {df.height}")
    if df.height != emb.height:
        print(f"  WARNING: {emb.height - df.height} embedding rows lost in the join.")

    if args.drop_ids:
        before = df.height
        df = df.filter(~pl.col(args.id_col).is_in(args.drop_ids))
        print(f"  --drop-ids removed {before - df.height} row(s): {args.drop_ids}")

    raw = df[args.label_col].cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    bad = set(raw.to_list()) - {"yes", "no"}
    if bad:
        raise ValueError(f"Unexpected values in '{args.label_col}': {sorted(bad)}")
    y_true = (raw == "yes").cast(pl.Int8).to_numpy()
    print(f"IVTT labels: {int(y_true.sum())} toxic / {int((y_true == 0).sum())} nontoxic")

    emb_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]
    missing = [c for c in emb_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{len(missing)} embedding columns missing (e.g. {missing[:3]})")
    X = df.select(emb_cols).to_numpy()

    # ---- score ----
    bundle, threshold = load_bundle(args.bc_bundle, args.precision_target, args.bc_threshold)
    scores = estimator_scores(bundle["pipeline"], X)
    y_pred = (scores >= threshold).astype(int)
    print(f"Predicted toxic: {int(y_pred.sum())}/{len(y_pred)}")

    # ---- metrics ----
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    roc_p, pr_p, auroc, ap = make_roc_pr_plots(scores, y_true)
    metrics = {
        "n": int(len(y_true)),
        "n_ivtt_toxic": int(y_true.sum()),
        "threshold": float(threshold),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f0.5": float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auroc": float(auroc),
        "average_precision": float(ap),
        "ap_baseline": float(np.mean(y_true)),
    }
    print("\n--- metrics ---")
    for k, v in metrics.items():
        print(f"  {k:18s} {v}")

    # ---- write ----
    out = Path(args.output_dir)
    pl.DataFrame({k: [v] for k, v in metrics.items()}).write_csv(out / "performance_metrics.csv")
    (df.select([args.id_col, SEQ_COL] if SEQ_COL in df.columns else [args.id_col])
       .with_columns([
           pl.Series("ivtt_toxicity", df[args.label_col]),
           pl.Series("y_true", y_true),
           pl.Series("bc_score", scores),
           pl.Series("pred_toxic", y_pred),
       ])
       .write_csv(out / "predictions.csv"))

    # width_in/aspect match 04_predict_leah.py:568-569 — the 15/13 pt cell text in
    # make_cm_plot is calibrated to this canvas, not to a one_col column.
    save_plotnine(make_cm_plot(cm), str(out / "confusion_matrix_BC"),
                  width_in=6.0, aspect=0.82)
    save_plotnine(make_score_plot(scores, y_true, threshold),
                  str(out / "score_distribution_ivtt"), width_in=6.0, aspect=0.62)
    save_plotnine(roc_p, str(out / "roc_ivtt"), width_in=4.5, aspect=1.0)
    save_plotnine(pr_p, str(out / "pr_ivtt"), width_in=4.5, aspect=1.0)

    with open(out / "run_args.json", "w") as f:
        json.dump({**vars(args), "resolved_threshold": float(threshold)}, f, indent=2)
    print(f"\nOutputs -> {out}")


if __name__ == "__main__":
    main()
