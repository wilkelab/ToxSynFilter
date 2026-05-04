"""
holdoutDoubleFilter/predict_leah.py

Applies BC-trained and NAT-trained ToxFilter models to the Leah 12k embeddings.
If a label column is present, also computes performance metrics and confusion matrices.

Output files (in OUTPUT_DIR):
  predictions.csv               — sequence-level predictions from both models
  performance_metrics.csv       — accuracy, precision, recall, F1 per model (if labels present)
  confusion_matrix_BC.png
  confusion_matrix_NAT.png

Usage:
    python predict_leah.py
    python predict_leah.py --embeddings /path/to/embeddings.csv --label leah_12k_detected
"""
#%%
# ==================== CONFIGURATION ====================
EMBEDDINGS_CSV = "/stor/home/dhc837/ToxFilter_data/12k_all_results_esmc_embeddings.csv"
RESULTS_CSV    = "/home/dhc837/bits-to-binders/data/12k_all_results.csv"  # source of leah_12k_twist_dna_detected
MODELS_DIR     = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca100"
OUTPUT_DIR     = "outputs_leah_inference_all"
ID_COL         = "global_id"
LABEL_COL      = "leah_12k_detected"   # set to "" to skip metric computation
# Maps raw label values → 1 (toxic) / 0 (nontoxic).
# leah_12k_detected: True = detected in assay = survived = nontoxic (0)
#                    False = not detected      = gone     = toxic    (1)
LABEL_MAP      = {True: 0, False: 1, "true": 0, "false": 1, "True": 0, "False": 1}
N_EMBED_DIMS   = 960
# =======================================================

import argparse
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP, META_CM_CMAP

import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score,
)

parser = argparse.ArgumentParser()
parser.add_argument("--embeddings",  default=EMBEDDINGS_CSV)
parser.add_argument("--models-dir",  default=MODELS_DIR)
parser.add_argument("--output-dir",  default=OUTPUT_DIR)
parser.add_argument("--id-col",      default=ID_COL)
parser.add_argument("--label",       default=LABEL_COL, dest="label_col")
args, _ = parser.parse_known_args()

os.makedirs(args.output_dir, exist_ok=True)

feature_cols = [f"column_{i}" for i in range(N_EMBED_DIMS)]

MODEL_COLORS = {
    "BC":  TOX_CM_CMAP,
    "NAT": META_CM_CMAP,
}

# ==================== LOAD MODELS ====================

models = {}
for tag, fname in [("BC", "toxfilter_bindcraft_pca100.pkl"),
                   ("NAT", "toxfilter_metagenomic_pca100.pkl")]:
    path = os.path.join(args.models_dir, fname)
    print(f"Loading {tag} model from {path} ...")
    with open(path, "rb") as f:
        saved = pickle.load(f)
    models[tag] = (saved["pca"], saved["clf"])
    print(f"  trained_on={saved.get('trained_on')}  model={saved.get('model_name')}")
#%%
# ==================== LOAD EMBEDDINGS ====================

print(f"\nLoading embeddings from {args.embeddings} ...")
df = pl.read_csv(args.embeddings, ignore_errors=True)

missing_embed = [c for c in feature_cols if c not in df.columns]
if missing_embed:
    sys.exit(f"Embedding columns missing from CSV. First missing: {missing_embed[0]}")
if args.id_col not in df.columns:
    sys.exit(f"ID column '{args.id_col}' not found.")

print(f"  {len(df):,} sequences")

# ── Filter: keep only rows where Twist DNA was detected ───────────────────────
TWIST_COL = "leah_12k_twist_dna_detected"
if TWIST_COL not in df.columns:
    results = pl.read_csv(RESULTS_CSV, ignore_errors=True).select([args.id_col, TWIST_COL])
    df = df.join(results, on=args.id_col, how="left")
    print(f"  Joined '{TWIST_COL}' from {RESULTS_CSV}")
if TWIST_COL in df.columns:
    before = len(df)
    df = df.filter(pl.col(TWIST_COL).cast(pl.Utf8).str.to_lowercase() == "true")
    print(f"  Twist DNA detected filter: {len(df):,} / {before:,} rows kept")

# ── Resolve label if present ──────────────────────────────────────────────────
has_labels = bool(args.label_col) and args.label_col in df.columns
if args.label_col and not has_labels:
    print(f"  WARNING: label column '{args.label_col}' not found — skipping metrics.")

if has_labels:
    # Apply LABEL_MAP so dataset-specific semantics are handled in one place.
    # leah_12k_detected: True=nontoxic(0), False=toxic(1) — see config above.
    mapped = df[args.label_col].to_list()
    mapped = [LABEL_MAP.get(v, v) for v in mapped]
    df = df.with_columns(pl.Series("_label", mapped, dtype=pl.Int8))
    y_true = df["_label"].to_numpy()
    print(f"  Labels: {int((y_true == 1).sum())} toxic  /  {int((y_true == 0).sum())} nontoxic")

#df["leah_12k_detected"].value_counts() #to doublecheck labels are correct

X_raw = df.select(feature_cols).to_numpy()
#%%
# ==================== PREDICT ====================

pred_df = df.select([args.id_col])
metrics_rows = []

for model_name, (pca, clf) in models.items():
    print(f"\n{'='*50}\nModel: {model_name}  (n={len(df):,})\n{'='*50}")

    X     = pca.transform(X_raw)
    preds = clf.predict(X)
    proba = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else None

    pred_col = f"pred_{model_name}"
    pred_df  = pred_df.with_columns(pl.Series(pred_col, preds.tolist()))
    if proba is not None:
        pred_df = pred_df.with_columns(pl.Series(f"prob_toxic_{model_name}", proba.tolist()))

    if has_labels:
        acc  = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec  = recall_score(y_true, preds, zero_division=0)
        f1   = f1_score(y_true, preds, zero_division=0)
        mcc  = matthews_corrcoef(y_true, preds)
        print(f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
        metrics_rows.append({
            "model": model_name, "n": len(df),
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "mcc": mcc,
        })

        cm    = confusion_matrix(y_true, preds)
        cmap = MODEL_COLORS[model_name]
        row_sums  = cm.sum(axis=1, keepdims=True)
        cm_pct    = cm / row_sums * 100
        pcts = [float(cm_pct[0,0]), float(cm_pct[0,1]),
                float(cm_pct[1,0]), float(cm_pct[1,1])]
        cm_plot_df = pl.DataFrame({
            "actual":     ["recovered", "recovered",     "not recovered", "not recovered"],
            "predicted":  ["nontoxic",  "toxic",         "nontoxic",      "toxic"],
            "count":      [int(cm[0,0]), int(cm[0,1]), int(cm[1,0]), int(cm[1,1])],
            "percentage": pcts,
            "text_color": ["white" if p > 50 else "black" for p in pcts],
        }).with_columns([
            pl.col("count").cast(pl.Utf8).alias("count_label"),
            pl.concat_str([pl.lit("("),
                           pl.col("percentage").round(1).cast(pl.Utf8),
                           pl.lit("%)")]).alias("pct_label"),
        ])
        title = f"{model_name} model → Leah 12k"
        fname = os.path.join(args.output_dir, f"confusion_matrix_{model_name}.png")
        (
            pln.ggplot(cm_plot_df, pln.aes(x="predicted", y="actual", fill="percentage"))
            + pln.geom_tile(color="white", size=1.5)
            + pln.geom_text(pln.aes(label="count_label", color="text_color"), size=20)
            + pln.geom_text(pln.aes(label="pct_label", color="text_color"), size=12, nudge_y=-0.15)
            + pln.scale_color_identity()
            + pln.scale_fill_cmap(cmap, limits=(0, 100))
            + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
            + pln.scale_y_discrete(limits=["recovered", "not recovered"])
            + pln.labs(title=title, x="Predicted", y="Actual", fill="%")
            + pln.theme_minimal()
            + pln.theme(figure_size=(5, 3.5))
        ).save(fname, dpi=300)
        print(f"  Saved: {fname}")
#%%
# ==================== SAVE OUTPUTS ====================

pred_path = os.path.join(args.output_dir, "predictions.csv")
pred_df.write_csv(pred_path)
print(f"\nSaved predictions → {pred_path}")

if metrics_rows:
    metrics_path = os.path.join(args.output_dir, "performance_metrics.csv")
    pl.DataFrame(metrics_rows).write_csv(metrics_path)
    print(f"Saved metrics     → {metrics_path}")

print(f"\nDone. Outputs in {args.output_dir}")
#%%