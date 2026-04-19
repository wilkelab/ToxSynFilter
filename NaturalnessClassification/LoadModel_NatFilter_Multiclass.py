"""
Load the best model saved by GridsearchCV_NatFilter_Multiclass.py and
evaluate it on one or more embeddings CSVs.

Each run entry needs:
  - name:       label used in outputs
  - embeddings: path to CSV with column_0..column_959 and source_class column
"""

import os
import pickle
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import NATURAL, GENERATED, NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH

import numpy as np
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

# ==================== CONFIG ====================

MODEL_PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "models",
                         "mlp_pca20_3class_MMseqs2_naturalnessFilter_weighted.pkl")

RUNS = [
    {
        'name':       'test_set',
        'embeddings': "/stor/home/dhc837/ToxFilter_data/MMseqs2_output_naturalnessFilterSplits_3class_seed1282026/test.csv",
    },
    # Add more runs here to evaluate on new embedding CSVs, e.g.:
    # {
    #     'name':       'new_sequences',
    #     'embeddings': "/path/to/new_embeddings.csv",
    # },
]

OUTPUT_DIR   = "naturalnessMulticlassClassificationMMseqs2/outputs_LoadModel_NatFilter_Multiclass"
N_EMBED_DIMS = 960

# ================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

# ==================== LOAD MODEL ====================

print(f"Loading model from {MODEL_PKL} ...")
with open(MODEL_PKL, 'rb') as f:
    saved = pickle.load(f)

pca       = saved['pca']
clf       = saved['clf']
classes   = saved['classes']        # e.g. ["bindcraft", "metagenomic", "uniref"]
label_map = saved['label_map']      # e.g. {"bindcraft": 0, "metagenomic": 1, "uniref": 2}

display_map = {cls: cls for cls in classes}   # override below if you want prettier names
DISPLAY_LABELS = [display_map[c] for c in classes]

CLASS_COLORS = {
    "metagenomic": NATURAL,
    "bindcraft":   GENERATED,
    "uniref":      "#9B59B6",
}

print(f"  Classifier: {type(clf).__name__}")
print(f"  Classes:    {classes}")

# ==================== HELPERS ====================

def to_label(df: pl.DataFrame) -> np.ndarray:
    return df['source_class'].map_elements(
        lambda c: label_map[c], return_dtype=pl.Int32
    ).to_numpy()


def make_cm_plot(cm: np.ndarray, display_labels: list[str], title: str):
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    cm_rows = []
    for i, actual in enumerate(display_labels):
        for j, predicted in enumerate(display_labels):
            count = int(cm[i, j])
            pct   = float(cm_pct[i, j])
            cm_rows.append({
                'actual':      actual,
                'predicted':   predicted,
                'count':       count,
                'percentage':  pct,
                'text_color':  'white' if pct > 50 else 'black',
                'count_label': str(count),
                'pct_label':   f'({pct:.1f}%)',
            })
    cm_df = pl.DataFrame(cm_rows)
    return (
        pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='#888888', size=1.0)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
        + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=9, nudge_y=-0.18)
        + pln.scale_color_identity()
        + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
        + pln.scale_x_discrete(limits=display_labels)
        + pln.scale_y_discrete(limits=list(reversed(display_labels)))
        + pln.labs(title=title, x='Predicted', y='Actual', fill='%')
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + pln.theme(figure_size=(6, 5),
                    axis_text_x=pln.element_text(angle=35, hjust=1),
                    legend_background=pln.element_rect(color='#888888', size=0.8))
    )

# ==================== RUN ====================

metrics_rows = []

for run in RUNS:
    name = run['name']
    print(f"\n{'='*55}")
    print(f"Run: {name}")
    print(f"{'='*55}")

    print(f"  Loading embeddings: {run['embeddings']}")
    embed_df = pl.read_csv(run['embeddings'])
    print(f"  {len(embed_df):,} sequences loaded.")
    print(f"  Class distribution:")
    print(embed_df['source_class'].value_counts())

    features = embed_df.select(feature_cols).to_numpy()
    X_pca    = pca.transform(features)
    y_true   = to_label(embed_df)
    preds    = clf.predict(X_pca)

    acc  = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, average='macro', zero_division=0)
    rec  = recall_score(y_true,   preds, average='macro')
    f1   = f1_score(y_true,       preds, average='macro')
    mcc  = matthews_corrcoef(y_true, preds)

    print(f"\n  Accuracy:           {acc:.2%}")
    print(f"  Precision (macro):  {prec:.3f}")
    print(f"  Recall (macro):     {rec:.3f}")
    print(f"  F1 (macro):         {f1:.3f}")
    print(f"  MCC:                {mcc:.3f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, preds, target_names=DISPLAY_LABELS))

    metrics_rows.append({
        'run':       name,
        'n':         len(embed_df),
        'accuracy':  acc,
        'precision': prec,
        'recall':    rec,
        'f1':        f1,
        'mcc':       mcc,
    })

    cm       = confusion_matrix(y_true, preds)
    cm_plot  = make_cm_plot(cm, DISPLAY_LABELS, f"{name}")
    cm_fname = os.path.join(OUTPUT_DIR, f"confusion_matrix_{name}.png")
    cm_plot.save(cm_fname, dpi=300)
    print(f"  Saved: {cm_fname}")

    # PCA scatter colored by true class
    pca_df = pl.DataFrame({
        'PC1':          X_pca[:, 0],
        'PC2':          X_pca[:, 1],
        'source_class': embed_df['source_class'],
    }).sort('source_class', descending=True)

    pca_fname = os.path.join(OUTPUT_DIR, f"pca_{name}.png")
    (
        pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
        + pln.geom_point(size=1.5, alpha=0.5)
        + pln.scale_color_manual(values=CLASS_COLORS)
        + pln.labs(title=f'PCA: {name}', color='Class')
        + pln.theme_bw()
        + pln.theme(figure_size=(5, 3.5))
    ).save(pca_fname, dpi=300)
    print(f"  Saved: {pca_fname}")

# ==================== SAVE METRICS ====================

metrics_path = os.path.join(OUTPUT_DIR, "performance_metrics.csv")
pl.DataFrame(metrics_rows).write_csv(metrics_path)

print(f"\n{'='*55}")
print("ALL OUTPUTS SAVED")
print(f"{'='*55}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"  - performance_metrics.csv")
for run in RUNS:
    print(f"  - confusion_matrix_{run['name']}.png")
    print(f"  - pca_{run['name']}.png")
