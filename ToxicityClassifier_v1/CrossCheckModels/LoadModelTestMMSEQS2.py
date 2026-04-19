"""
Load pre-trained models and evaluate each on its matched embeddings CSV.
  - BC model  → Bindcraft embeddings
  - NAT model → Natural embeddings

Outputs:
  - performance_metrics.csv
  - confusion_matrix_BC.png
  - confusion_matrix_NAT.png
"""

import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colors import TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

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

RUNS = [
    {
        'name':        'BC',
        'model_pkl':   os.path.join("../..", "models", "logistic_regression_pca20_BC_lowCoverage_MMseqs2_ToxFilter_weighted.pkl"),
        'embeddings':  "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_bindcraft_test.csv",
        'cm_colors':   (TOX_CM_LOW, TOX_CM_HIGH),
    },
    {
        'name':        'NAT',
        'model_pkl':   os.path.join("../..", "models", "logistic_regression_pca20_Natural_lowCoverage_MMseqs2_ToxFilter_weighted.pkl"),
        'embeddings':  "/stor/home/dhc837/ToxFilter_data/MMseqs2_output/df_natural_test.csv",
        'cm_colors':   (NAT_CM_LOW, NAT_CM_HIGH),
    },
]

output_dir = "outputs_MMSEQS2_Weighted_Test_Results"
os.makedirs(output_dir, exist_ok=True)

# ==================== HELPERS ====================

def make_cm_plot(cm, cm_pct, title, low, high):
    cm_df = pl.DataFrame({
        'actual':     ['nontoxic', 'nontoxic', 'toxic', 'toxic'],
        'predicted':  ['nontoxic', 'toxic',    'nontoxic', 'toxic'],
        'count':      [cm[0,0], cm[0,1], cm[1,0], cm[1,1]],
        'percentage': [cm_pct[0,0], cm_pct[0,1], cm_pct[1,0], cm_pct[1,1]],
    }).with_columns([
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

# ==================== RUN ====================

feature_cols = [f'column_{i}' for i in range(960)]
metrics_rows = []

for run in RUNS:
    name = run['name']
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")

    print(f"  Loading model from {run['model_pkl']}...")
    with open(run['model_pkl'], 'rb') as f:
        saved = pickle.load(f)
    pca, clf = saved['pca'], saved['clf']

    print(f"  Loading embeddings from {run['embeddings']}...")
    embed_df = pl.read_csv(run['embeddings'])
    print(f"  {len(embed_df)} sequences loaded.")

    features = embed_df.select(feature_cols).to_numpy()
    X_pca    = pca.transform(features)
    y_true   = embed_df['label']

    preds  = clf.predict(X_pca)
    acc    = accuracy_score(y_true, preds)
    prec   = precision_score(y_true, preds, zero_division=0)
    rec    = recall_score(y_true, preds, zero_division=0)
    f1     = f1_score(y_true, preds, zero_division=0)

    print(f"  Accuracy:  {acc:.2%}")
    print(f"  Precision: {prec:.3f}")
    print(f"  Recall:    {rec:.3f}")
    print(f"  F1:        {f1:.3f}")

    metrics_rows.append({'model': name, 'n': len(embed_df),
                         'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1})

    cm     = confusion_matrix(y_true, preds)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    low, high = run['cm_colors']
    cm_plot = make_cm_plot(cm, cm_pct, f"{name} model → {name} sequences", low, high)
    cm_fname = os.path.join(output_dir, f"confusion_matrix_{name}.png")
    cm_plot.save(cm_fname, dpi=300)
    print(f"  Saved: {cm_fname}")

# ==================== SAVE METRICS ====================

pl.DataFrame(metrics_rows).write_csv(os.path.join(output_dir, "performance_metrics.csv"))

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED")
print(f"{'='*50}")
print(f"Output directory: {output_dir}")
print(f"  - performance_metrics.csv")
for run in RUNS:
    print(f"  - confusion_matrix_{run['name']}.png")
