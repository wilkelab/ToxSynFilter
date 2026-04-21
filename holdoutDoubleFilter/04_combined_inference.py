"""
holdoutDoubleFilter/04_combined_inference.py

Runs all three saved models on Test_combined.csv and identifies sequences that
pass the double filter (predicted nontoxic AND natural).

Reports two independent filter applications:
  A) ToxFilter trained on NATURAL sequences  +  NatFilter → "nontoxic + natural"
  B) ToxFilter trained on BINDCRAFT sequences +  NatFilter → "nontoxic + natural"

For each group:
  - Shows how many are actually bindcraft vs natural
  - Cross-references against ROUND1_DATA_CSV to retrieve available experimental data

Usage:
    python 04_combined_inference.py
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR      = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits"
MODELS_DIR      = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
OUTPUT_DIR      = "outputs_combined_inference"
ROUND1_DATA_CSV = "/stor/home/dhc837/ToxicityFilter/ToxicityClassifier_v1/data/Round1AcrToxData.csv"
N_PCA           = 20
N_EMBED_DIMS    = 960
# =======================================================

import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, NATURAL, GENERATED, TOX_CM_LOW, TOX_CM_HIGH

import argparse

import numpy as np
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

_parser = argparse.ArgumentParser(description="Run combined double-filter inference")
_parser.add_argument('--splits-dir', default=SPLITS_DIR)
_parser.add_argument('--models-dir', default=MODELS_DIR)
_parser.add_argument('--output-dir', default=OUTPUT_DIR)
_args, _ = _parser.parse_known_args()
SPLITS_DIR = _args.splits_dir
MODELS_DIR = _args.models_dir
OUTPUT_DIR = _args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]


def save_venn_diagram(n_nontox, n_natural, n_both,
                      n_bc_in_both, n_nat_in_both, title, fname):
    """
    Two-circle Venn: left = nontoxic (by toxfilter), right = natural (by natfilter).
    n_nontox  = total predicted nontoxic (left circle size)
    n_natural = total predicted natural  (right circle size)
    n_both    = intersection (pass both filters)
    """
    n_nontox_only  = n_nontox  - n_both
    n_natural_only = n_natural - n_both

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1)
    ax.set_aspect('equal')
    ax.axis('off')

    r      = 0.28
    cx_l   = 0.38
    cx_r   = 0.62
    cy     = 0.52

    circle_l = mpatches.Circle((cx_l, cy), r, alpha=0.45, color=NONTOXIC, zorder=2)
    circle_r = mpatches.Circle((cx_r, cy), r, alpha=0.45, color=NATURAL,  zorder=2)
    ax.add_patch(circle_l)
    ax.add_patch(circle_r)

    ax.text(cx_l - 0.09, cy + 0.18, 'Non-toxic', ha='center', va='center',
            fontsize=13, fontweight='bold', zorder=5)
    ax.text(cx_r + 0.09, cy + 0.18, 'Natural',   ha='center', va='center',
            fontsize=13, fontweight='bold', zorder=5)

    ax.text(cx_l - 0.1, cy,       str(n_nontox_only),  ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    ax.text(cx_r + 0.1, cy,       str(n_natural_only), ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    center_y = cy + 0.05 if n_nat_in_both == 0 else cy + 0.05
    ax.text(0.5, center_y, str(n_both), ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    if n_nat_in_both > 0:
        ax.text(0.5, cy - 0.06,
                f'{n_bc_in_both} bindcraft\n{n_nat_in_both} natural',
                ha='center', va='center', fontsize=9, color='#333333', zorder=5)

    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")


# ── Load models ───────────────────────────────────────────────────────────────
def load_model(name):
    path = os.path.join(MODELS_DIR, name)
    with open(path, 'rb') as f:
        return pickle.load(f)

print("Loading models ...")
tox_nat = load_model(f"toxfilter_natural_pca{N_PCA}.pkl")
tox_bc  = load_model(f"toxfilter_bindcraft_pca{N_PCA}.pkl")
nat     = load_model(f"natfilter_pca{N_PCA}.pkl")
print(f"  ToxFilter (natural-trained):   {tox_nat['model_name']}")
print(f"  ToxFilter (bindcraft-trained): {tox_bc['model_name']}")
print(f"  NatFilter: SVM")

# ── Load test data ────────────────────────────────────────────────────────────
print(f"\nLoading Test_combined.csv ...")
test_df = pl.read_csv(Path(SPLITS_DIR) / "Test_combined.csv")
print(f"  {len(test_df):,} sequences")
print(test_df['source_class'].value_counts())

X_raw = test_df.select(feature_cols).to_numpy()

# ── Predict with each model ───────────────────────────────────────────────────
def predict(model_bundle, X_raw):
    X_pca = model_bundle['pca'].transform(X_raw)
    return model_bundle['clf'].predict(X_pca)

print("\nRunning predictions ...")
pred_tox_nat = predict(tox_nat, X_raw)   # 0=nontoxic, 1=toxic  (nat-trained toxfilter)
pred_tox_bc  = predict(tox_bc,  X_raw)   # 0=nontoxic, 1=toxic  (bc-trained toxfilter)
pred_nat     = predict(nat,     X_raw)   # 0=natural,  1=bindcraft  (natfilter)

# Predicted "natural" by natfilter = pred_nat == 0
# Predicted "nontoxic" = pred_tox_X == 0

results = test_df.with_columns([
    pl.Series("pred_tox_natmodel",  pred_tox_nat.tolist()),
    pl.Series("pred_tox_bcmodel",   pred_tox_bc.tolist()),
    pl.Series("pred_nat",           pred_nat.tolist()),
    pl.Series("pred_tox_nat_label", ["nontoxic" if p == 0 else "toxic"   for p in pred_tox_nat]),
    pl.Series("pred_tox_bc_label",  ["nontoxic" if p == 0 else "toxic"   for p in pred_tox_bc]),
    pl.Series("pred_nat_label",     ["natural"  if p == 0 else "bindcraft" for p in pred_nat]),
])

results.write_csv(os.path.join(OUTPUT_DIR, "test_combined_all_predictions.csv"))
print("  Saved: test_combined_all_predictions.csv")

# ── Evaluate each model on Test_combined (where ground truth exists) ──────────
y_tox_true = test_df['label'].to_numpy()              # 0=nontoxic, 1=toxic
y_nat_true = (test_df['source_class'] == 'bindcraft').cast(pl.Int32).to_numpy()

print(f"\n{'='*60}\nMODEL PERFORMANCE ON TEST_COMBINED\n{'='*60}")

def show_metrics(name, y_true, y_pred, labels):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    print(f"\n  {name}")
    print(f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}")
    print(f"  Confusion matrix ({labels[0]}=0 / {labels[1]}=1):")
    print(f"    {cm}")
    return acc, prec, rec, f1, cm

metrics_rows = []
for tag, y_pred, y_true, labels in [
    ("ToxFilter-NatTrained", pred_tox_nat, y_tox_true, ["nontoxic", "toxic"]),
    ("ToxFilter-BCTrained",  pred_tox_bc,  y_tox_true, ["nontoxic", "toxic"]),
    ("NatFilter",            pred_nat,     y_nat_true,  ["natural",  "bindcraft"]),
]:
    acc, prec, rec, f1, cm = show_metrics(tag, y_true, y_pred, labels)
    metrics_rows.append({'Model': tag, 'Accuracy': acc, 'Precision': prec,
                         'Recall': rec, 'F1': f1})

pl.DataFrame(metrics_rows).write_csv(
    os.path.join(OUTPUT_DIR, "model_performance_on_test_combined.csv")
)

# ── Double-filter: A) NatTrained ToxFilter + NatFilter ───────────────────────
print(f"\n{'='*60}")
print("DOUBLE FILTER — GROUP A: NAT-trained ToxFilter + NatFilter")
print("(predicted nontoxic by NAT-toxfilter  AND  predicted natural by natfilter)")
print(f"{'='*60}")

group_a = results.filter(
    (pl.col("pred_tox_natmodel") == 0) & (pl.col("pred_nat") == 0)
)
print(f"\n  {len(group_a):,} sequences pass both filters")
print(f"\n  Actual source_class breakdown:")
print(group_a['source_class'].value_counts())

if 'label' in group_a.columns:
    print(f"\n  Actual toxicity breakdown:")
    print(group_a['label'].value_counts())

group_a.write_csv(os.path.join(OUTPUT_DIR, "double_filter_groupA_nat_tox_nat_filter.csv"))
print("  Saved: double_filter_groupA_nat_tox_nat_filter.csv")

# ── Double-filter: B) BCTrained ToxFilter + NatFilter ────────────────────────
print(f"\n{'='*60}")
print("DOUBLE FILTER — GROUP B: BC-trained ToxFilter + NatFilter")
print("(predicted nontoxic by BC-toxfilter  AND  predicted natural by natfilter)")
print(f"{'='*60}")

group_b = results.filter(
    (pl.col("pred_tox_bcmodel") == 0) & (pl.col("pred_nat") == 0)
)
print(f"\n  {len(group_b):,} sequences pass both filters")
print(f"\n  Actual source_class breakdown:")
print(group_b['source_class'].value_counts())

if 'label' in group_b.columns:
    print(f"\n  Actual toxicity breakdown:")
    print(group_b['label'].value_counts())

group_b.write_csv(os.path.join(OUTPUT_DIR, "double_filter_groupB_bc_tox_nat_filter.csv"))
print("  Saved: double_filter_groupB_bc_tox_nat_filter.csv")

# ── Venn diagram for Group B — bindcraft sequences only ──────────────────────
# Shows which bindcraft sequences slip through each filter (false negatives)
bc_results = results.filter(pl.col("source_class") == "bindcraft")

n_bc_nontoxic = bc_results.filter(pl.col("pred_tox_bcmodel") == 0).height  # BC-tox FN
n_bc_natural  = bc_results.filter(pl.col("pred_nat")         == 0).height  # NatFilter FN
n_bc_both     = bc_results.filter(
    (pl.col("pred_tox_bcmodel") == 0) & (pl.col("pred_nat") == 0)
).height  # slip through both

n_bc_total = len(bc_results)
print(f"\n  Bindcraft false-negative summary (n={n_bc_total}):")
print(f"    Predicted nontoxic by BC-tox:  {n_bc_nontoxic} / {n_bc_total}")
print(f"    Predicted natural by natfilter: {n_bc_natural} / {n_bc_total}")
print(f"    Slip through both filters:      {n_bc_both} / {n_bc_total}")

save_venn_diagram(
    n_nontox=n_bc_nontoxic,
    n_natural=n_bc_natural,
    n_both=n_bc_both,
    n_bc_in_both=n_bc_both,
    n_nat_in_both=0,
    title=f"Bindcraft false negatives (n={n_bc_total} total)\nBC-trained ToxFilter + NatFilter",
    fname=os.path.join(OUTPUT_DIR, "venn_groupB_bindcraft_only.png"),
)

# ── Agreement between the two toxfilter models ────────────────────────────────
both_nontoxic = results.filter(
    (pl.col("pred_tox_natmodel") == 0) & (pl.col("pred_tox_bcmodel") == 0)
)
group_ab = both_nontoxic.filter(pl.col("pred_nat") == 0)
print(f"\n{'='*60}")
print("DOUBLE FILTER — BOTH ToxFilter models agree nontoxic + NatFilter natural")
print(f"{'='*60}")
print(f"  {len(group_ab):,} sequences")
print(group_ab['source_class'].value_counts())
group_ab.write_csv(os.path.join(OUTPUT_DIR, "double_filter_both_tox_agree.csv"))
print("  Saved: double_filter_both_tox_agree.csv")

# ── Cross-reference with Round1AcrToxData ────────────────────────────────────
print(f"\n{'='*60}\nCROSS-REFERENCE WITH ROUND1 ACR TOX DATA\n{'='*60}")

try:
    round1 = pl.read_csv(ROUND1_DATA_CSV, ignore_errors=True)
    print(f"  Loaded {len(round1):,} entries from Round1AcrToxData.csv")
    print(f"  Columns: {round1.columns}")

    for label, group in [("GroupA", group_a), ("GroupB", group_b),
                          ("BothAgree", group_ab)]:
        bc_in_group = group.filter(pl.col("source_class") == "bindcraft")
        print(f"\n  {label}: {len(bc_in_group):,} bindcraft sequences pass the double filter")

        if len(bc_in_group) == 0:
            print(f"    (none)")
            continue

        joined = bc_in_group.join(round1, on="ID", how="inner")
        n_found = len(joined)
        print(f"    {n_found:,} of those have entries in Round1AcrToxData.csv")

        if n_found > 0:
            out_path = os.path.join(OUTPUT_DIR,
                                    f"bindcraft_double_filter_{label}_round1_data.csv")
            joined.write_csv(out_path)
            print(f"    Saved: bindcraft_double_filter_{label}_round1_data.csv")
            # Show key stats columns if present
            stat_cols = [c for c in ['baseMean', 'log2FoldChange', 'padj', 'ID']
                         if c in joined.columns]
            if stat_cols:
                print(f"\n    Preview (sorted by log2FoldChange):")
                print(joined.select(stat_cols).sort('log2FoldChange', descending=True))

except FileNotFoundError:
    print(f"  WARNING: {ROUND1_DATA_CSV} not found — skipping cross-reference.")

# ── Summary table ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
total = len(results)
nat_count = results.filter(pl.col("source_class") == "natural").height
bc_count  = results.filter(pl.col("source_class") == "bindcraft").height

for label, group in [("Group A (nat-tox + natfilt)", group_a),
                     ("Group B (bc-tox  + natfilt)", group_b),
                     ("Both agree + natfilt",         group_ab)]:
    n = len(group)
    n_bc  = group.filter(pl.col("source_class") == "bindcraft").height
    n_nat = group.filter(pl.col("source_class") == "natural").height
    print(f"  {label:35s}  {n:>5,} seqs  "
          f"(bindcraft: {n_bc:,} / {bc_count:,}  "
          f"natural: {n_nat:,} / {nat_count:,})")

print(f"\n  Total test sequences: {total:,}  "
      f"({bc_count:,} bindcraft / {nat_count:,} natural)")

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
