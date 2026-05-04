"""
holdoutDoubleFilter/crosscheck_toxfilter.py

Cross-applies BC-trained and NAT-trained ToxFilter models to each other's test splits:
  - toxfilter_bindcraft    → Test_bindcraft    (matched)
  - toxfilter_bindcraft    → Test_metagenomic  (cross)
  - toxfilter_metagenomic  → Test_metagenomic  (matched)
  - toxfilter_metagenomic  → Test_bindcraft    (cross)

Outputs to OUTPUT_DIR:
  - performance_metrics.csv
  - confusion_matrix_<model>_<split>.png  (4 plots)
"""

import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_CMAP, META_CM_CMAP

import numpy as np
import polars as pl
import plotnine as pln
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

# ==================== CONFIG ====================

MODELS_DIR       = "/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca50_downsampled_precision"
SPLITS_DIR       = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR       = "/stor/home/dhc837/ToxicityFilter/holdoutDoubleFilter/outputs_combined_inference_GSAF_prec"
N_EMBED_DIMS     = 960
BC_TOX_THRESHOLD  = 0.70
NAT_TOX_THRESHOLD = 0.50

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== LOAD MODELS ====================

models = {}
for tag, fname in [("BC", "toxfilter_bindcraft_pca50.pkl"), ("NAT", "toxfilter_metagenomic_pca50.pkl")]:
    path = os.path.join(MODELS_DIR, fname)
    print(f"Loading {tag} model from {path} ...")
    with open(path, 'rb') as f:
        saved = pickle.load(f)
    models[tag] = (saved['pca'], saved['clf'])
    print(f"  trained_on={saved.get('trained_on')}  model={saved.get('model_name')}")

# ==================== LOAD TEST SPLITS ====================

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

splits = {}
for tag, fname in [("Bindcraft", "Test_bindcraft.csv"), ("Metagenomic", "Test_metagenomic.csv")]:
    path = os.path.join(SPLITS_DIR, fname)
    print(f"\nLoading {tag} test split from {path} ...")
    df = pl.read_csv(path)
    print(f"  {len(df):,} sequences")
    splits[tag] = df

# ==================== COLOR SCHEME ====================

MODEL_COLORS = {
    'BC':  TOX_CM_CMAP,
    'NAT': META_CM_CMAP,
}

CLASS_LABELS = ['nontoxic', 'toxic']

def make_cm_plot(cm, title, model_name):
    cmap = MODEL_COLORS[model_name]
    col_sums = cm.sum(axis=0, keepdims=True)
    cm_pct = cm / col_sums * 100
    pcts = [float(cm_pct[0,0]), float(cm_pct[0,1]), float(cm_pct[1,0]), float(cm_pct[1,1])]
    cm_df = pl.DataFrame({
        'actual':     [CLASS_LABELS[i] for i in [0, 0, 1, 1]],
        'predicted':  [CLASS_LABELS[j] for j in [0, 1, 0, 1]],
        'count':      [int(cm[0,0]), int(cm[0,1]), int(cm[1,0]), int(cm[1,1])],
        'percentage': pcts,
        'text_color': ['white' if p > 50 else 'black' for p in pcts],
    }).with_columns([
        pl.col('count').cast(pl.Utf8).alias('count_label'),
        pl.concat_str([pl.lit('('), pl.col('percentage').round(1).cast(pl.Utf8), pl.lit('%)')]).alias('pct_label'),
    ])
    return (
        pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='white', size=1.5)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=20)
        + pln.geom_text(pln.aes(label='pct_label', color='text_color'), size=12, nudge_y=-0.15)
        + pln.scale_color_identity()
        + pln.scale_fill_cmap(cmap, limits=(0, 100))
        + pln.scale_x_discrete(limits=['toxic', 'nontoxic'])
        + pln.scale_y_discrete(limits=['nontoxic', 'toxic'])
        + pln.labs(title=title, x='Predicted', y='Actual', fill='%')
        + pln.theme_minimal()
        + pln.theme(figure_size=(5, 3.5))
    )

# ==================== PREDICT & EVALUATE ====================

metrics_rows = []

for model_name, (pca, clf) in models.items():
    for split_name, split_df in splits.items():
        print(f"\n{'='*50}")
        print(f"Model: {model_name}  |  Split: {split_name}  (n={len(split_df):,})")
        print(f"{'='*50}")

        X = pca.transform(split_df.select(feature_cols).to_numpy())
        y_true = split_df['label'].to_numpy()
        threshold = BC_TOX_THRESHOLD if model_name == 'BC' else NAT_TOX_THRESHOLD
        preds = (clf.predict_proba(X)[:, 1] >= threshold).astype(int)

        acc  = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec  = recall_score(y_true, preds, zero_division=0)
        f1   = f1_score(y_true, preds, zero_division=0)

        print(f"  Accuracy:  {acc:.2%}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall:    {rec:.3f}")
        print(f"  F1:        {f1:.3f}")

        metrics_rows.append({
            'model': model_name, 'split': split_name, 'n': len(split_df),
            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        })

        cm    = confusion_matrix(y_true, preds)
        title = f"{model_name} model → {split_name} sequences"
        fname = os.path.join(OUTPUT_DIR, f"confusion_matrix_{model_name}_{split_name}.png")
        make_cm_plot(cm, title, model_name).save(fname, dpi=300)
        print(f"  Saved: {fname}")

# ==================== THRESHOLD SWEEP ====================

SWEEP_THRESHOLDS = np.arange(0.10, 1.00, 0.05)
CHOSEN_THRESHOLD = {'BC': BC_TOX_THRESHOLD, 'NAT': NAT_TOX_THRESHOLD}
MATCHED_SPLIT    = {'BC': 'Bindcraft',       'NAT': 'Metagenomic'}

print(f"\n{'='*50}\nTHRESHOLD SWEEP\n{'='*50}")

for model_name, (pca, clf) in models.items():
    split_name = MATCHED_SPLIT[model_name]
    split_df   = splits[split_name]
    X_sw       = pca.transform(split_df.select(feature_cols).to_numpy())
    y_true_sw  = split_df['label'].to_numpy()
    proba_sw   = clf.predict_proba(X_sw)[:, 1]

    rows = []
    for t in SWEEP_THRESHOLDS:
        p = (proba_sw >= t).astype(int)
        rows.append({
            'threshold': round(float(t), 2),
            'Precision': float(precision_score(y_true_sw, p, zero_division=0)),
            'Recall':    float(recall_score(y_true_sw,    p, zero_division=0)),
            'F1':        float(f1_score(y_true_sw,        p, zero_division=0)),
        })

    sweep_df = pl.DataFrame(rows)
    sweep_df.write_csv(os.path.join(OUTPUT_DIR, f"threshold_sweep_{model_name}.csv"))

    long_rows = [
        {'threshold': r['threshold'], 'Metric': m, 'Value': r[m]}
        for r in rows for m in ['Precision', 'Recall', 'F1']
    ]
    chosen_t = CHOSEN_THRESHOLD[model_name]
    (
        pln.ggplot(pl.DataFrame(long_rows).to_pandas(),
                   pln.aes(x='threshold', y='Value', color='Metric'))
        + pln.geom_line(size=1)
        + pln.geom_point(size=1.5)
        + pln.geom_vline(xintercept=chosen_t, linetype='dashed', color='black', size=0.7)
        + pln.scale_color_manual(values={'Precision': TOXIC, 'Recall': '#4477AA', 'F1': '#228833'})
        + pln.scale_x_continuous(breaks=np.round(np.arange(0.1, 1.0, 0.1), 1))
        + pln.labs(
            title=f"Threshold sweep — {model_name} ToxFilter on {split_name}\n(dashed = chosen {chosen_t})",
            x='P(toxic) threshold', y='Score', color='Metric',
        )
        + pln.theme_bw()
        + pln.theme(figure_size=(6, 4))
    ).save(os.path.join(OUTPUT_DIR, f"threshold_sweep_{model_name}.png"), dpi=300)
    print(f"  Saved: threshold_sweep_{model_name}.png")

# ==================== SAVE METRICS ====================

metrics_df   = pl.DataFrame(metrics_rows)
metrics_path = os.path.join(OUTPUT_DIR, "performance_metrics.csv")
metrics_df.write_csv(metrics_path)

print(f"\n{'='*50}")
print("ALL OUTPUTS SAVED")
print(f"{'='*50}")
print(f"Output directory: {OUTPUT_DIR}")
print(metrics_df)
