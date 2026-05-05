"""
Dowook_colab/predict_toxicity_7k_bindcraft.py

Runs the BC-trained ToxFilter on the full 7k bindcraft dataset
(Train_bindcraft.csv + Test_bindcraft.csv concatenated).

Since ground-truth labels are present, also reports performance metrics.

Outputs (outputs_7k_bindcraft/):
  predictions_7k_bindcraft.csv
  toxicity_distribution.png
  confusion_matrix.png

Usage:
    python predict_toxicity_7k_bindcraft.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR   = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
TOX_MODEL    = "/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca100/toxfilter_bindcraft_pca100.pkl"
OUTPUT_DIR   = "/home/dhc837/ToxicityFilter/holdoutDoubleFilter/outputs_7k_bindcraft"
N_EMBED_DIMS = 960
# =======================================================

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, TOX_CM_CMAP

os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]
meta_cols    = ['ID', 'sequence', 'label', 'source_class', 'split']

# ── load data ──────────────────────────────────────────────────────────────────
print("Loading bindcraft splits ...")
df = pl.concat([
    pl.read_csv(f"{SPLITS_DIR}/Train_bindcraft.csv"),
    pl.read_csv(f"{SPLITS_DIR}/Test_bindcraft.csv"),
])
print(f"  {len(df):,} sequences  "
      f"({df.filter(pl.col('label')==0).height:,} nontoxic / "
      f"{df.filter(pl.col('label')==1).height:,} toxic)")

X      = df.select(feature_cols).to_numpy()
y_true = df['label'].to_numpy()

# ── load model ─────────────────────────────────────────────────────────────────
print(f"Loading model: {TOX_MODEL}")
with open(TOX_MODEL, 'rb') as f:
    bundle = pickle.load(f)
print(f"  {bundle['model_name']}  trained_on={bundle['trained_on']}")

# ── predict ────────────────────────────────────────────────────────────────────
X_pca   = bundle['pca'].transform(X)
y_pred  = bundle['clf'].predict(X_pca)
y_proba = bundle['clf'].predict_proba(X_pca)

# ── metrics ────────────────────────────────────────────────────────────────────
acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec  = recall_score(y_true, y_pred, zero_division=0)
f1   = f1_score(y_true, y_pred, zero_division=0)
mcc  = matthews_corrcoef(y_true, y_pred)
print(f"\nPerformance (n={len(y_true):,}):")
print(f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  mcc={mcc:.3f}")
print(classification_report(y_true, y_pred, target_names=['nontoxic', 'toxic']))

# ── save predictions CSV ───────────────────────────────────────────────────────
result = df.select(meta_cols).with_columns([
    pl.Series('pred_tox',          ['nontoxic' if p == 0 else 'toxic' for p in y_pred]),
    pl.Series('prob_nontoxic',     y_proba[:, 0].tolist()),
    pl.Series('prob_toxic',        y_proba[:, 1].tolist()),
    pl.Series('correct',           (y_pred == y_true).tolist()),
])
out_csv = os.path.join(OUTPUT_DIR, 'predictions_7k_bindcraft.csv')
result.write_csv(out_csv)
print(f"\nSaved: {out_csv}")

# ── distribution plot ──────────────────────────────────────────────────────────
n_nontoxic = int((y_pred == 0).sum())
n_toxic    = int((y_pred == 1).sum())
(
    pln.ggplot(
        pl.DataFrame({'Prediction': ['nontoxic', 'toxic'], 'Count': [n_nontoxic, n_toxic]}),
        pln.aes(x='Prediction', y='Count', fill='Prediction')
    )
    + pln.geom_bar(stat='identity', width=0.5)
    + pln.geom_text(pln.aes(label='Count'), va='bottom', nudge_y=0.3, size=11)
    + pln.scale_fill_manual(values={'nontoxic': NONTOXIC, 'toxic': TOXIC})
    + pln.scale_x_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(title='ToxFilter predictions — full 7k bindcraft\n(BC-trained model)',
               x='Prediction', y='Count')
    + pln.theme_bw()
    + pln.theme(figure_size=(4, 3.5), legend_position='none')
).save(os.path.join(OUTPUT_DIR, 'toxicity_distribution.png'), dpi=300)

# ── true vs predicted comparison barplot ──────────────────────────────────────
n_true_toxic    = int((y_true == 1).sum())
n_true_nontoxic = int((y_true == 0).sum())
n_true_total    = n_true_toxic + n_true_nontoxic
n_pred_total    = n_toxic + n_nontoxic

cmp_data = pl.DataFrame({
    'dataset': ['True data', 'True data', 'Predicted', 'Predicted'],
    'label':   ['Toxic', 'Nontoxic', 'Toxic', 'Nontoxic'],
    'percentage': [
        100 * n_true_toxic    / n_true_total,
        100 * n_true_nontoxic / n_true_total,
        100 * n_toxic         / n_pred_total,
        100 * n_nontoxic      / n_pred_total,
    ],
    'count': [n_true_toxic, n_true_nontoxic, n_toxic, n_nontoxic],
}).with_columns(
    (pl.col('percentage').round(1).cast(pl.Utf8)
     + pl.lit('%\n(n=')
     + pl.col('count').cast(pl.Utf8)
     + pl.lit(')')).alias('bar_label')
)
(
    pln.ggplot(cmp_data, pln.aes(x='dataset', y='percentage', fill='label'))
    + pln.geom_col(position='dodge', width=0.6)
    + pln.geom_text(pln.aes(label='bar_label'),
                    position=pln.position_dodge(width=0.6), va='bottom', size=8)
    + pln.scale_fill_manual(values={'Toxic': TOXIC, 'Nontoxic': NONTOXIC})
    + pln.scale_y_continuous(limits=[0, 105],
                             labels=lambda l: [f'{v:.0f}%' for v in l])
    + pln.scale_x_discrete(limits=['True data', 'Predicted'])
    + pln.labs(title='Toxic vs Nontoxic Rate: True vs Predicted (7k bindcraft)',
               x='Dataset', y='Percentage of sequences', fill='Label')
    + pln.theme_bw()
    + pln.theme(figure_size=(6, 4))
).save(os.path.join(OUTPUT_DIR, 'tox_rate_comparison.png'), dpi=300)

# ── confusion matrix ───────────────────────────────────────────────────────────
cm     = confusion_matrix(y_true, y_pred)
row0   = cm[0].sum()
row1   = cm[1].sum()
cm_data = pl.DataFrame([
    {'Actual': 'nontoxic', 'Predicted': 'nontoxic', 'Count': int(cm[0,0]),
     'Percentage': 100*cm[0,0]/row0, 'Pct': f'({100*cm[0,0]/row0:.1f}%)'},
    {'Actual': 'nontoxic', 'Predicted': 'toxic',    'Count': int(cm[0,1]),
     'Percentage': 100*cm[0,1]/row0, 'Pct': f'({100*cm[0,1]/row0:.1f}%)'},
    {'Actual': 'toxic',    'Predicted': 'nontoxic', 'Count': int(cm[1,0]),
     'Percentage': 100*cm[1,0]/row1, 'Pct': f'({100*cm[1,0]/row1:.1f}%)'},
    {'Actual': 'toxic',    'Predicted': 'toxic',    'Count': int(cm[1,1]),
     'Percentage': 100*cm[1,1]/row1, 'Pct': f'({100*cm[1,1]/row1:.1f}%)'},
]).with_columns([
    pl.col('Count').cast(pl.Utf8).alias('count_label'),
    pl.when(pl.col('Percentage') > 50).then(pl.lit('white')).otherwise(pl.lit('black')).alias('text_color'),
])
(
    pln.ggplot(cm_data, pln.aes(x='Predicted', y='Actual', fill='Percentage'))
    + pln.geom_tile(color='white', size=1)
    + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
    + pln.geom_text(pln.aes(label='Pct', color='text_color'), size=9, nudge_y=-0.2)
    + pln.scale_color_identity()
    + pln.scale_fill_cmap(TOX_CM_CMAP, limits=(0, 100))
    + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
    + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
    + pln.labs(title='Confusion matrix — full 7k bindcraft (BC-trained)',
               x='Predicted', y='Actual', fill='%')
    + pln.theme_minimal()
    + pln.theme(figure_size=(5, 3.5))
).save(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)

print(f"Saved plots to {OUTPUT_DIR}/")
