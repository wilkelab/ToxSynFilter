"""
Runs prediction of saved ToxClassifier models (BC-trained vs Nat-trained) on each other's sequences.

Outputs:
  - performance_metrics.csv        : precision/recall/F1 for all 4 model x split combos
  - confusion_matrix_<model>_<split>.png : 4 confusion matrix plots
"""

import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

import polars as pl
import plotnine as pln

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

# ==================== CONFIG ====================

model_BC_pkl_path = os.path.join("../..", "models", "logistic_regression_pca20_BC_lowCoverage_MMseqs2_ToxFilter_weighted.pkl")
model_NAT_pkl_path = os.path.join("../..", "models", "logistic_regression_pca20_Natural_lowCoverage_MMseqs2_ToxFilter_weighted.pkl")

embeddings_csv = "../outputs/embeddings.csv"  # must have ID + label + column_0..column_959
output_dir = "outputs_BCvsNat_mmseqs2"
os.makedirs(output_dir, exist_ok=True)

# ==================== LOAD MODELS ====================

print(f"Loading BC model from {model_BC_pkl_path}...")
with open(model_BC_pkl_path, 'rb') as f:
    saved_BC = pickle.load(f)
pca_BC, clf_BC = saved_BC['pca'], saved_BC['clf']

print(f"Loading NAT model from {model_NAT_pkl_path}...")
with open(model_NAT_pkl_path, 'rb') as f:
    saved_NAT = pickle.load(f)
pca_NAT, clf_NAT = saved_NAT['pca'], saved_NAT['clf']

print("Both models loaded.")

# ==================== LOAD EMBEDDINGS ====================

print(f"\nLoading embeddings from {embeddings_csv}...")
embed_df = pl.read_csv(embeddings_csv)
print(f"Loaded {len(embed_df)} sequences.")

# ==================== DEFINE SPLITS ====================

# Split 1: T0 sequences only
split1 = embed_df.filter(pl.col("ID").str.starts_with("T0"))

# Split 2: exclude T0, mpnn, and F-followed-by-number
split2 = embed_df.filter(
    ~pl.col("ID").str.starts_with("T0") &
    ~pl.col("ID").str.contains("mpnn") &
    ~pl.col("ID").str.contains(r"^F\d")
)

print(f"\nSplit 1 (T0): {len(split1)} sequences")
print(f"Split 2 (non-T0/mpnn/F#): {len(split2)} sequences")

splits = {"Bindcraft": split1, "Metagenomic": split2}
models = {"BC": (pca_BC, clf_BC), "NAT": (pca_NAT, clf_NAT)}

# ==================== PREDICT & EVALUATE ====================

# color palettes per model: low → high end of gradient
MODEL_COLORS = {
    'BC':  (TOX_CM_LOW, TOX_CM_HIGH),   # blue → red
    'NAT': (NAT_CM_LOW, NAT_CM_HIGH),   # green → purple
}

def make_cm_plot(cm, cm_pct, title, model_name):
    low, high = MODEL_COLORS[model_name]
    cm_df = pl.DataFrame({
        'actual':     ['nontoxic', 'nontoxic', 'toxic', 'toxic'],
        'predicted':  ['nontoxic', 'toxic',    'nontoxic', 'toxic'],
        'count':      [cm[0,0], cm[0,1], cm[1,0], cm[1,1]],
        'percentage': [cm_pct[0,0], cm_pct[0,1], cm_pct[1,0], cm_pct[1,1]],
    })
    cm_df = cm_df.with_columns([
        pl.col('count').cast(pl.Utf8).alias('count_label'),
        pl.concat_str([
            pl.lit('('),
            pl.col('percentage').round(1).cast(pl.Utf8),
            pl.lit('%)')
        ]).alias('pct_label')
    ])
    return (
        pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='white', size=1.5)
        + pln.geom_text(pln.aes(label='count_label'), size=20, color='white')
        + pln.geom_text(pln.aes(label='pct_label'), size=12, color='white', nudge_y=-0.15)
        + pln.scale_fill_gradient(low=low, high=high)
        + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
        + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
        + pln.labs(title=title, x='Predicted', y='Actual', fill='%')
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    )

metrics_rows = []

for model_name, (pca, clf) in models.items():
    for split_name, split_df in splits.items():
        print(f"\n{'='*50}")
        print(f"Model: {model_name}  |  Split: {split_name}  (n={len(split_df)})")
        print(f"{'='*50}")

        features = split_df.select(pl.col([f'column_{i}' for i in range(960)])).to_numpy()
        X_pca = pca.transform(features)
        y_true = split_df['label']

        preds = clf.predict(X_pca)
        probas = clf.predict_proba(X_pca)

        acc       = accuracy_score(y_true, preds)
        precision = precision_score(y_true, preds, zero_division=0)
        recall    = recall_score(y_true, preds, zero_division=0)
        f1        = f1_score(y_true, preds, zero_division=0)

        print(f"  Accuracy:  {acc:.2%}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall:    {recall:.3f}")
        print(f"  F1:        {f1:.3f}")

        metrics_rows.append({
            'model': model_name,
            'split': split_name,
            'n': len(split_df),
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
        })

        # confusion matrix
        cm = confusion_matrix(y_true, preds)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

        plot_title = f"{model_name} model → {split_name} sequences"
        cm_plot = make_cm_plot(cm, cm_pct, plot_title, model_name)
        cm_fname = os.path.join(output_dir, f"confusion_matrix_{model_name}_{split_name}.png")
        cm_plot.save(cm_fname, dpi=300)
        print(f"  Saved: {cm_fname}")

# ==================== SAVE METRICS CSV ====================

metrics_df = pl.DataFrame(metrics_rows)
metrics_path = os.path.join(output_dir, "performance_metrics.csv")
metrics_df.write_csv(metrics_path)

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED")
print(f"{'='*50}")
print(f"Output directory: {output_dir}")
print(f"  - performance_metrics.csv")
for m in models:
    for s in splits:
        print(f"  - confusion_matrix_{m}_{s}.png")
