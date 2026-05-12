"""
holdoutDoubleFilter/plot_roc_pr.py

Loads pretrained ToxFilter models from MODELS_DIR and plots ROC + PR curves
on a labeled test set. Both models are overlaid on the same axes for comparison.

Only rows with a toxicity label (0/1) are used — unlabeled rows are skipped.

Outputs (OUTPUT_DIR):
  roc_curves.png
  pr_curves.png

Usage:
    python plot_roc_pr.py
    python plot_roc_pr.py --models-dir /path/to/models --test Test_bindcraft.csv
"""

# ==================== CONFIGURATION ====================
MODELS_DIR = "/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter_pca100"
SPLITS_DIR = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_GSAF_0501"
OUTPUT_DIR = "outputs_roc_pr_GSAF_pca100"
# Test CSVs to evaluate on (relative to SPLITS_DIR, comma-separated via CLI)
DEFAULT_TEST_FILES = ["Test_bindcraft.csv", "Test_metagenomic.csv"]
N_EMBED_DIMS = 960
# =======================================================

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score, precision_recall_curve,
    roc_auc_score, roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import GENERATED, NATURAL

_parser = argparse.ArgumentParser()
_parser.add_argument('--models-dir',  default=MODELS_DIR)
_parser.add_argument('--splits-dir',  default=SPLITS_DIR)
_parser.add_argument('--output-dir',  default=OUTPUT_DIR)
_parser.add_argument('--test',        nargs='+', default=DEFAULT_TEST_FILES,
                     help='Test CSV filename(s) relative to splits-dir')
_args, _ = _parser.parse_known_args()
MODELS_DIR = _args.models_dir
SPLITS_DIR = _args.splits_dir
OUTPUT_DIR = _args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]

def ratio_ke(seq):
    s = seq.upper()
    return (s.count('K') + s.count('E')) / len(s) if s else 0.0

# ── load models ────────────────────────────────────────────────────────────────
def load_models(models_dir):
    embedding_models = {}
    ke_models        = {}
    for fname in sorted(os.listdir(models_dir)):
        if not fname.endswith('.pkl') or 'natfilter' in fname:
            continue
        with open(os.path.join(models_dir, fname), 'rb') as f:
            bundle = pickle.load(f)
        trained_on = bundle.get('trained_on', fname)
        clf_name   = bundle.get('model_name', type(bundle['clf']).__name__)
        if 'KEratio' in fname:
            label = f"KE-ratio ({trained_on}-trained)"
            ke_models[label] = bundle
        else:
            label = f"ToxFilter ({trained_on}-trained)"
            embedding_models[label] = bundle
        print(f"  Loaded: {fname}  [{clf_name}]")
    return embedding_models, ke_models

print(f"Loading models from {MODELS_DIR} ...")
embedding_models, ke_models = load_models(MODELS_DIR)
if not embedding_models and not ke_models:
    sys.exit("No model PKLs found in MODELS_DIR.")

# ── load + filter test data ────────────────────────────────────────────────────
print(f"\nLoading test data ...")
dfs = []
for fname in _args.test:
    path = os.path.join(SPLITS_DIR, fname)
    df = pl.read_csv(path)
    df = df.filter(pl.col('label').is_not_null())
    print(f"  {fname}: {len(df):,} labeled rows  "
          f"({df.filter(pl.col('label')==0).height} nontoxic / "
          f"{df.filter(pl.col('label')==1).height} toxic)")
    dfs.append(df)

test_df = pl.concat(dfs, how='diagonal')
X       = test_df.select(feature_cols).to_numpy()
y_true  = test_df['label'].to_numpy()
print(f"  Total: {len(test_df):,} sequences  "
      f"({(y_true==0).sum()} nontoxic / {(y_true==1).sum()} toxic)")

# baseline for PR (fraction of positives)
pr_baseline = y_true.mean()

# ── color cycle for models ─────────────────────────────────────────────────────
embed_colors = [GENERATED, NATURAL]
ke_colors    = ['#7B2D8B', '#333333']

# KE-ratio feature matrix (single feature per sequence)
sequences = test_df['sequence'].to_list()
X_ke = np.array([ratio_ke(s) for s in sequences]).reshape(-1, 1)

# ── compute scores ─────────────────────────────────────────────────────────────
def score_model(bundle, X_embed, X_ke):
    if 'pca' in bundle:
        return bundle['clf'].predict_proba(bundle['pca'].transform(X_embed))[:, 1]
    else:
        return bundle['clf'].predict_proba(X_ke)[:, 1]

results = {}
for (label, bundle), color in zip(
    list(embedding_models.items()) + list(ke_models.items()),
    embed_colors + ke_colors,
):
    scores = score_model(bundle, X, X_ke)

    fpr, tpr, _  = roc_curve(y_true, scores)
    auc_roc      = roc_auc_score(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    auc_pr       = average_precision_score(y_true, scores)

    results[label] = dict(fpr=fpr, tpr=tpr, auc_roc=auc_roc,
                          prec=prec, rec=rec, auc_pr=auc_pr, color=color)
    print(f"\n  {label}")
    print(f"    AUC-ROC: {auc_roc:.3f}   AUC-PR: {auc_pr:.3f}  (baseline PR: {pr_baseline:.3f})")

# ── ROC plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot([0, 1], [0, 1], '--', color='#BBBBBB', lw=1, label='Random (AUC=0.50)')
for label, r in results.items():
    ax.plot(r['fpr'], r['tpr'], lw=2, color=r['color'],
            label=f"{label}  (AUC={r['auc_roc']:.3f})")
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate (Recall)', fontsize=11)
ax.set_title('ROC Curves — ToxFilter', fontsize=12)
ax.legend(fontsize=8, loc='lower right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
plt.tight_layout()
roc_path = os.path.join(OUTPUT_DIR, 'roc_curves.png')
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved: {roc_path}")

# ── PR plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.axhline(pr_baseline, ls='--', color='#BBBBBB', lw=1,
           label=f'Random baseline (AP={pr_baseline:.3f})')
for label, r in results.items():
    ax.plot(r['rec'], r['prec'], lw=2, color=r['color'],
            label=f"{label}  (AP={r['auc_pr']:.3f})")
ax.set_xlabel('Recall', fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title('Precision-Recall Curves — ToxFilter', fontsize=12)
ax.legend(fontsize=8, loc='upper right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
plt.tight_layout()
pr_path = os.path.join(OUTPUT_DIR, 'pr_curves.png')
plt.savefig(pr_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {pr_path}")
