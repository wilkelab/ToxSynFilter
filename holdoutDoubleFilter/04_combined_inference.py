"""
holdoutDoubleFilter/04_combined_inference.py

Runs all three saved models on Test_combined.csv and identifies sequences that
pass the double filter (predicted nontoxic AND predicted metagenomic).

NatFilter is now 3-class: 0=bindcraft / 1=metagenomic / 2=uniref
"Passes natfilter" = predicted metagenomic (label 1), i.e. not bindcraft and not uniref.
An alternative looser criterion (not bindcraft = metagenomic OR uniref) is also reported.

Reports two independent filter applications:
  A) ToxFilter trained on METAGENOMIC sequences  +  NatFilter
  B) ToxFilter trained on BINDCRAFT sequences    +  NatFilter

Usage:
    python 04_combined_inference.py
    python 04_combined_inference.py --splits-dir /path/to/splits --output-dir outputs/
"""

# ==================== CONFIGURATION ====================
SPLITS_DIR      = "/stor/home/dhc837/ToxFilter_data/holdoutDoubleFilter_splits_30pct"
MODELS_DIR      = "/stor/home/dhc837/ToxicityFilter/models/holdoutDoubleFilter"
OUTPUT_DIR      = "outputs_combined_inference_30pct"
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
from colors import (TOXIC, NONTOXIC, NATURAL, GENERATED,
                    TOX_CM_LOW, TOX_CM_HIGH,
                    NATURALNESS_CM_LOW, NATURALNESS_CM_HIGH)

import argparse
import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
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

# NatFilter 3-class label mapping (must match 03_train_natfilter.py CLASSES order)
NAT_CLASSES        = ["bindcraft", "metagenomic", "uniref"]
NAT_DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]
NAT_LABEL_MAP  = {cls: i for i, cls in enumerate(NAT_CLASSES)}
NAT_IDX_TO_STR = {i: cls for i, cls in enumerate(NAT_CLASSES)}


def save_venn_diagram(n_nontox, n_natural, n_both,
                      n_bc_in_both, n_nat_in_both, title, fname):
    n_nontox_only  = n_nontox  - n_both
    n_natural_only = n_natural - n_both

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1)
    ax.set_aspect('equal')
    ax.axis('off')

    r    = 0.28
    cx_l = 0.38
    cx_r = 0.62
    cy   = 0.52

    circle_l = mpatches.Circle((cx_l, cy), r, alpha=0.45, color=NONTOXIC, zorder=2)
    circle_r = mpatches.Circle((cx_r, cy), r, alpha=0.45, color=NATURAL,  zorder=2)
    ax.add_patch(circle_l)
    ax.add_patch(circle_r)

    ax.text(cx_l - 0.09, cy + 0.18, 'Non-toxic',   ha='center', va='center',
            fontsize=13, fontweight='bold', zorder=5)
    ax.text(cx_r + 0.09, cy + 0.18, 'Metagenomic', ha='center', va='center',
            fontsize=13, fontweight='bold', zorder=5)

    ax.text(cx_l - 0.1, cy, str(n_nontox_only),  ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    ax.text(cx_r + 0.1, cy, str(n_natural_only), ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    ax.text(0.5, cy + 0.05, str(n_both), ha='center', va='center',
            fontsize=18, fontweight='bold', zorder=5)
    if n_nat_in_both > 0:
        ax.text(0.5, cy - 0.06,
                f'{n_bc_in_both} bindcraft\n{n_nat_in_both} metagenomic',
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
print(f"  ToxFilter (metagenomic-trained): {tox_nat['model_name']}")
print(f"  ToxFilter (bindcraft-trained):   {tox_bc['model_name']}")
print(f"  NatFilter: 3-class SVM  ({' / '.join(NAT_CLASSES)})")

# ── Load test data ────────────────────────────────────────────────────────────
print(f"\nLoading Test_combined.csv from {SPLITS_DIR} ...")
test_df = pl.read_csv(Path(SPLITS_DIR) / "Test_combined.csv")
print(f"  {len(test_df):,} sequences")
print(test_df['source_class'].value_counts())

# Rows with a known toxicity label (metagenomic + bindcraft; uniref has none)
has_label    = test_df.filter(pl.col('label').is_not_null())
X_raw        = test_df.select(feature_cols).to_numpy()
X_raw_label  = has_label.select(feature_cols).to_numpy()
print(f"\n  Rows with toxicity label: {len(has_label):,}")

# ── Predict with each model ───────────────────────────────────────────────────
def predict(model_bundle, X):
    X_pca = model_bundle['pca'].transform(X)
    return model_bundle['clf'].predict(X_pca)

print("\nRunning predictions ...")
pred_tox_nat = predict(tox_nat, X_raw)   # 0=nontoxic, 1=toxic
pred_tox_bc  = predict(tox_bc,  X_raw)   # 0=nontoxic, 1=toxic
pred_nat     = predict(nat,     X_raw)   # 0=bindcraft, 1=metagenomic, 2=uniref

# "Passes natfilter" definitions:
#   strict  — predicted metagenomic (1)
#   lenient — predicted not-bindcraft (1 or 2)
pred_nat_pass_strict  = (pred_nat == 1)
pred_nat_pass_lenient = (pred_nat != 0)

results = test_df.with_columns([
    pl.Series("pred_tox_natmodel",      pred_tox_nat.tolist()),
    pl.Series("pred_tox_bcmodel",       pred_tox_bc.tolist()),
    pl.Series("pred_nat",               pred_nat.tolist()),
    pl.Series("pred_nat_str",           [NAT_IDX_TO_STR[p] for p in pred_nat]),
    pl.Series("pred_tox_nat_label",     ["nontoxic" if p == 0 else "toxic" for p in pred_tox_nat]),
    pl.Series("pred_tox_bc_label",      ["nontoxic" if p == 0 else "toxic" for p in pred_tox_bc]),
    pl.Series("natfilter_pass_strict",  pred_nat_pass_strict.tolist()),
    pl.Series("natfilter_pass_lenient", pred_nat_pass_lenient.tolist()),
])

results.write_csv(os.path.join(OUTPUT_DIR, "test_combined_all_predictions.csv"))
print("  Saved: test_combined_all_predictions.csv")

# ── Evaluate toxfilter models (on labeled rows only) ─────────────────────────
pred_tox_nat_labeled = predict(tox_nat, X_raw_label)
pred_tox_bc_labeled  = predict(tox_bc,  X_raw_label)
y_tox_true = has_label['label'].to_numpy()

# NatFilter evaluated on all rows (source_class is known for all)
y_nat_true_all = test_df['source_class'].map_elements(
    lambda c: NAT_LABEL_MAP.get(c, -1), return_dtype=pl.Int32
).to_numpy()

print(f"\n{'='*60}\nMODEL PERFORMANCE ON TEST_COMBINED\n{'='*60}")

def show_tox_metrics(name, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true,   y_pred, zero_division=0)
    f1   = f1_score(y_true,       y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    print(f"\n  {name}")
    print(f"  acc={acc:.2%}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}")
    print(f"  Confusion matrix (nontoxic=0 / toxic=1):\n    {cm}")
    return acc, prec, rec, f1

metrics_rows = []
for tag, y_pred in [("ToxFilter-MetagenomicTrained", pred_tox_nat_labeled),
                    ("ToxFilter-BCTrained",           pred_tox_bc_labeled)]:
    acc, prec, rec, f1 = show_tox_metrics(tag, y_tox_true, y_pred)
    metrics_rows.append({'Model': tag, 'Accuracy': acc, 'Precision': prec,
                         'Recall': rec, 'F1': f1})

print(f"\n  NatFilter (3-class, macro avg)")
nat_acc  = accuracy_score(y_nat_true_all, pred_nat)
nat_prec = precision_score(y_nat_true_all, pred_nat, average='macro', zero_division=0)
nat_rec  = recall_score(y_nat_true_all,   pred_nat, average='macro', zero_division=0)
nat_f1   = f1_score(y_nat_true_all,       pred_nat, average='macro', zero_division=0)
print(f"  acc={nat_acc:.2%}  prec={nat_prec:.3f}  rec={nat_rec:.3f}  f1={nat_f1:.3f}")
print(f"\n{classification_report(y_nat_true_all, pred_nat, target_names=NAT_DISPLAY_LABELS)}")
metrics_rows.append({'Model': 'NatFilter', 'Accuracy': nat_acc, 'Precision': nat_prec,
                     'Recall': nat_rec, 'F1': nat_f1})

pl.DataFrame(metrics_rows).write_csv(
    os.path.join(OUTPUT_DIR, "model_performance_on_test_combined.csv")
)

# ── NatFilter 3-class confusion matrix plot ───────────────────────────────────
nat_cm     = confusion_matrix(y_nat_true_all, pred_nat)
nat_cm_pct = nat_cm / nat_cm.sum(axis=1, keepdims=True) * 100

cm_rows = []
for i, actual in enumerate(NAT_DISPLAY_LABELS):
    for j, predicted in enumerate(NAT_DISPLAY_LABELS):
        count = int(nat_cm[i, j])
        pct   = float(nat_cm_pct[i, j])
        cm_rows.append({
            'actual':      actual,
            'predicted':   predicted,
            'count':       count,
            'percentage':  pct,
            'text_color':  'white' if pct > 50 else 'black',
            'count_label': str(count),
            'pct_label':   f'({pct:.1f}%)',
        })

(
    pln.ggplot(pl.DataFrame(cm_rows), pln.aes(x='predicted', y='actual', fill='percentage'))
    + pln.geom_tile(color='#888888', size=1.0)
    + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=14)
    + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=9, nudge_y=-0.18)
    + pln.scale_color_identity()
    + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
    + pln.scale_x_discrete(limits=NAT_DISPLAY_LABELS)
    + pln.scale_y_discrete(limits=list(reversed(NAT_DISPLAY_LABELS)))
    + pln.labs(x='Predicted', y='Actual', fill='%')
    + pln.coord_fixed(ratio=1)
    + pln.theme_minimal()
    + pln.theme(figure_size=(6, 5),
                axis_text_x=pln.element_text(angle=35, hjust=1),
                legend_background=pln.element_rect(color='#888888', size=0.8))
).save(os.path.join(OUTPUT_DIR, "confusion_matrix_natfilter.png"), dpi=300)
print("  Saved: confusion_matrix_natfilter.png")

# ── Per-source ToxFilter confusion matrices ───────────────────────────────────
for tox_tag, tox_bundle in [("BC", tox_bc), ("NAT", tox_nat)]:
    for src in ["bindcraft", "metagenomic"]:
        sub_lbl = test_df.filter(
            (pl.col("source_class") == src) & pl.col("label").is_not_null()
        )
        if len(sub_lbl) == 0:
            continue
        X_sub      = sub_lbl.select(feature_cols).to_numpy()
        y_sub_pred = predict(tox_bundle, X_sub)
        y_sub_true = sub_lbl["label"].to_numpy()

        cm_sub     = confusion_matrix(y_sub_true, y_sub_pred)
        cm_sub_pct = cm_sub / cm_sub.sum(axis=1, keepdims=True) * 100
        tox_labels = ["nontoxic", "toxic"]
        pcts = [cm_sub_pct[0,0], cm_sub_pct[0,1], cm_sub_pct[1,0], cm_sub_pct[1,1]]
        src_display = "BindCraft" if src == "bindcraft" else "Natural"
        (
            pln.ggplot(
                pl.DataFrame({
                    'actual':      [tox_labels[0], tox_labels[0], tox_labels[1], tox_labels[1]],
                    'predicted':   [tox_labels[0], tox_labels[1], tox_labels[0], tox_labels[1]],
                    'count':       [cm_sub[0,0], cm_sub[0,1], cm_sub[1,0], cm_sub[1,1]],
                    'percentage':  pcts,
                    'text_color':  ['white' if p > 50 else 'black' for p in pcts],
                    'count_label': [str(int(v)) for v in
                                    [cm_sub[0,0], cm_sub[0,1], cm_sub[1,0], cm_sub[1,1]]],
                    'pct_label':   [f'({p:.1f}%)' for p in pcts],
                }),
                pln.aes(x='predicted', y='actual', fill='percentage')
            )
            + pln.geom_tile(color='#888888', size=1.5)
            + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=20)
            + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=12, nudge_y=-0.15)
            + pln.scale_color_identity()
            + pln.scale_fill_gradient(low=NATURALNESS_CM_LOW, high=NATURALNESS_CM_HIGH)
            + pln.scale_x_discrete(limits=["toxic", "nontoxic"])
            + pln.scale_y_discrete(limits=["nontoxic", "toxic"])
            + pln.labs(x='Predicted', y='Actual', fill='%',
                       title=f'ToxFilter ({tox_tag}-trained) on {src_display}')
            + pln.theme_minimal()
            + pln.theme(figure_size=(5, 3.5),
                        legend_background=pln.element_rect(color='#888888', size=0.8))
        ).save(os.path.join(OUTPUT_DIR, f"confusion_matrix_{tox_tag}_{src_display}.png"), dpi=300)
        print(f"  Saved: confusion_matrix_{tox_tag}_{src_display}.png")

# ── Double-filter: A) MetagenomicTrained ToxFilter + NatFilter ───────────────
print(f"\n{'='*60}")
print("DOUBLE FILTER — GROUP A: Metagenomic-trained ToxFilter + NatFilter")
print(f"{'='*60}")

group_a         = results.filter((pl.col("pred_tox_natmodel") == 0) & pl.col("natfilter_pass_strict"))
group_a_lenient = results.filter((pl.col("pred_tox_natmodel") == 0) & pl.col("natfilter_pass_lenient"))
print(f"\n  Strict  (predicted metagenomic):   {len(group_a):,} sequences pass both filters")
print(f"  Lenient (predicted not-bindcraft): {len(group_a_lenient):,} sequences pass both filters")
print(f"\n  Actual source_class breakdown (strict):")
print(group_a['source_class'].value_counts())
labeled_ga = group_a.filter(pl.col('label').is_not_null())
if len(labeled_ga):
    print(f"\n  Actual toxicity breakdown (labeled rows only):")
    print(labeled_ga['label'].value_counts())
group_a.write_csv(os.path.join(OUTPUT_DIR, "double_filter_groupA_meta_tox_nat_filter.csv"))
print("  Saved: double_filter_groupA_meta_tox_nat_filter.csv")

# ── Double-filter: B) BCTrained ToxFilter + NatFilter ────────────────────────
print(f"\n{'='*60}")
print("DOUBLE FILTER — GROUP B: BC-trained ToxFilter + NatFilter")
print(f"{'='*60}")

group_b         = results.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict"))
group_b_lenient = results.filter((pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_lenient"))
print(f"\n  Strict  (predicted metagenomic):   {len(group_b):,} sequences pass both filters")
print(f"  Lenient (predicted not-bindcraft): {len(group_b_lenient):,} sequences pass both filters")
print(f"\n  Actual source_class breakdown (strict):")
print(group_b['source_class'].value_counts())
labeled_gb = group_b.filter(pl.col('label').is_not_null())
if len(labeled_gb):
    print(f"\n  Actual toxicity breakdown (labeled rows only):")
    print(labeled_gb['label'].value_counts())
group_b.write_csv(os.path.join(OUTPUT_DIR, "double_filter_groupB_bc_tox_nat_filter.csv"))
print("  Saved: double_filter_groupB_bc_tox_nat_filter.csv")

# ── Venn diagram — bindcraft false-negatives ──────────────────────────────────
bc_results    = results.filter(pl.col("source_class") == "bindcraft")
n_bc_nontoxic = bc_results.filter(pl.col("pred_tox_bcmodel") == 0).height
n_bc_natural  = bc_results.filter(pl.col("natfilter_pass_strict")).height
n_bc_both     = bc_results.filter(
    (pl.col("pred_tox_bcmodel") == 0) & pl.col("natfilter_pass_strict")
).height
n_bc_total = len(bc_results)

print(f"\n  Bindcraft false-negative summary (n={n_bc_total}):")
print(f"    Predicted nontoxic by BC-tox:       {n_bc_nontoxic} / {n_bc_total}")
print(f"    Predicted metagenomic by natfilter: {n_bc_natural} / {n_bc_total}")
print(f"    Slip through both filters:          {n_bc_both} / {n_bc_total}")

save_venn_diagram(
    n_nontox=n_bc_nontoxic,
    n_natural=n_bc_natural,
    n_both=n_bc_both,
    n_bc_in_both=n_bc_both,
    n_nat_in_both=0,
    title=f"Bindcraft false negatives (n={n_bc_total} total)\nBC-trained ToxFilter + NatFilter (strict)",
    fname=os.path.join(OUTPUT_DIR, "venn_groupB_bindcraft_only.png"),
)

# ── Agreement between the two toxfilter models ────────────────────────────────
group_ab = results.filter(
    (pl.col("pred_tox_natmodel") == 0) & (pl.col("pred_tox_bcmodel") == 0)
    & pl.col("natfilter_pass_strict")
)
print(f"\n{'='*60}")
print("DOUBLE FILTER — BOTH ToxFilter models agree nontoxic + NatFilter (strict)")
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

    for label, group in [("GroupA",    group_a),
                          ("GroupB",    group_b),
                          ("BothAgree", group_ab)]:
        bc_in_group = group.filter(pl.col("source_class") == "bindcraft")
        print(f"\n  {label}: {len(bc_in_group):,} bindcraft sequences pass the double filter")
        if len(bc_in_group) == 0:
            print("    (none)")
            continue
        joined  = bc_in_group.join(round1, on="ID", how="inner")
        n_found = len(joined)
        print(f"    {n_found:,} of those have entries in Round1AcrToxData.csv")
        if n_found > 0:
            out_path = os.path.join(OUTPUT_DIR,
                                    f"bindcraft_double_filter_{label}_round1_data.csv")
            joined.write_csv(out_path)
            print(f"    Saved: bindcraft_double_filter_{label}_round1_data.csv")
            stat_cols = [c for c in ['baseMean', 'log2FoldChange', 'padj', 'ID']
                         if c in joined.columns]
            if stat_cols:
                print(f"\n    Preview (sorted by log2FoldChange):")
                print(joined.select(stat_cols).sort('log2FoldChange', descending=True))

except FileNotFoundError:
    print(f"  WARNING: {ROUND1_DATA_CSV} not found — skipping cross-reference.")

# ── Summary table ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
total      = len(results)
meta_count = results.filter(pl.col("source_class") == "metagenomic").height
bc_count   = results.filter(pl.col("source_class") == "bindcraft").height
uni_count  = results.filter(pl.col("source_class") == "uniref").height

for label, group in [
    ("Group A (meta-tox + natfilt strict)",   group_a),
    ("Group A (meta-tox + natfilt lenient)",  group_a_lenient),
    ("Group B (bc-tox   + natfilt strict)",   group_b),
    ("Group B (bc-tox   + natfilt lenient)",  group_b_lenient),
    ("Both agree + natfilt strict",           group_ab),
]:
    n      = len(group)
    n_bc   = group.filter(pl.col("source_class") == "bindcraft").height
    n_meta = group.filter(pl.col("source_class") == "metagenomic").height
    n_uni  = group.filter(pl.col("source_class") == "uniref").height
    print(f"  {label:42s}  {n:>5,} seqs  "
          f"(bc: {n_bc}/{bc_count}  meta: {n_meta}/{meta_count}  uni: {n_uni}/{uni_count})")

print(f"\n  Total test sequences: {total:,}  "
      f"({bc_count:,} bindcraft / {meta_count:,} metagenomic / {uni_count:,} uniref)")
print(f"\nAll outputs saved to: {OUTPUT_DIR}")
