import os
import random
import sys
from pathlib import Path
# ==================== COLOR PALETTE ====================
# Loading color palette from colors.py — customizable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colors import TOXIC, NONTOXIC, GENERATED, NATURAL, TOX_CM_LOW, TOX_CM_HIGH, NAT_CM_LOW, NAT_CM_HIGH

import numpy as np
import pandas as pd
import polars as pl

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import plotnine as pln
from umap import UMAP

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    make_scorer,
)


# ==================== SETUP ====================

BASE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(BASE_OUT, exist_ok=True)

seed = 1282026
model_threshold = 0.5
n_pca_components = 20

# ==================== SECTION GROUP SELECTION ====================
# For each section specify which groups are "natural" and which are "synthetic".
# Set either to None to use ALL loaded groups in that role.
# Available group names are printed at startup after loading embeddings.

VIZ_NATURAL  = ['30kembeddings', 'uniref50_sample_embeddings','cdhit90PDB_embeddings_nosynthetic']
VIZ_SYNTH    = ['merged_BindCraft', 'combined_boltzgen', 'combined_RFDiffusion3']

S1_NATURAL   = ['30kembeddings', 'uniref50_sample_embeddings','cdhit90PDB_embeddings_nosynthetic']
S1_SYNTH     = ['merged_BindCraft', 'combined_boltzgen', 'combined_RFDiffusion3']

S2_NATURAL   = ['30kembeddings', 'uniref50_sample_embeddings','cdhit90PDB_embeddings_nosynthetic']
S2_SYNTH     = ['merged_BindCraft', 'combined_boltzgen', 'combined_RFDiffusion3']

S3_NATURAL   = ['30kembeddings', 'uniref50_sample_embeddings','cdhit90PDB_embeddings_nosynthetic']
S3_SYNTH     = ['merged_BindCraft', 'combined_boltzgen', 'combined_RFDiffusion3']

np.random.seed(seed)
random.seed(seed)

# ==================== LOAD EMBEDDINGS ====================

embed_dir = "/stor/home/dhc837/ToxFilter_data/Naturalness_classification/embeddings"
BINDCRAFT_FILES = {"BC_R1_embeddings.csv", "combined_bindcraft.csv"}
SKIP_FILES      = {"embeddingsNaturalness.csv"}
feature_cols = [f'column_{str(i)}' for i in range(960)]

all_groups = {}  # group_name -> np.ndarray of shape (n_seqs, 960)

for fname in sorted(os.listdir(embed_dir)):
    if not fname.endswith('.csv') or fname in SKIP_FILES:
        continue
    df = pl.read_csv(os.path.join(embed_dir, fname), ignore_errors=True)
    feat_df = df.filter(~pl.any_horizontal(pl.col(feature_cols).is_null()))
    n_dropped = len(df) - len(feat_df)
    if n_dropped:
        print(f"  {fname}: dropped {n_dropped} rows with NaN values")
    feats = feat_df.select(pl.col(feature_cols)).to_numpy()
    group_name = "BindCraft" if fname in BINDCRAFT_FILES else os.path.splitext(fname)[0]
    if group_name in all_groups:
        all_groups[group_name] = np.vstack([all_groups[group_name], feats])
    else:
        all_groups[group_name] = feats
    print(f"  Loaded {len(feats)} sequences -> '{group_name}'")

print(f"\nAll groups: {list(all_groups.keys())}")

# ==================== SHARED: BUILD DATASETS ====================

def _resolve_groups(names, role):
    """Return {name: features} for the requested group names (None = all)."""
    if names is None:
        return dict(all_groups)
    result = {}
    for n in names:
        if n in all_groups:
            result[n] = all_groups[n]
        else:
            print(f"  WARNING: '{n}' not found in loaded groups, skipping ({role})")
    return result


def build_datasets(natural_groups=None, synth_groups=None):
    """Build deduplicated binary and multiclass arrays.

    natural_groups: group names to pool as 'natural' (None = all groups)
    synth_groups:   group names to use as synthetic classes (None = all groups)
    """
    nat  = _resolve_groups(natural_groups, "natural")
    syn  = _resolve_groups(synth_groups,   "synthetic")
    print(f"  Natural groups:   {list(nat.keys())}")
    print(f"  Synthetic groups: {list(syn.keys())}")

    nat_feats = np.vstack(list(nat.values()))
    syn_feats_list = list(syn.values())

    all_X = np.vstack([nat_feats] + syn_feats_list)

    # Binary: 'natural' vs 'synthetic'
    y_bin = np.array(
        ['natural']   * len(nat_feats) +
        ['synthetic'] * sum(len(v) for v in syn_feats_list)
    )
    _, uidx = np.unique(all_X, axis=0, return_index=True)
    uidx = np.sort(uidx)
    removed = len(all_X) - len(uidx)
    if removed:
        print(f"  Removed {removed} duplicate rows")
    X_bin = all_X[uidx]
    y_bin = y_bin[uidx]

    # Multiclass: 'natural' (pooled) vs each synthetic group by name
    y_multi = np.array(
        ['natural'] * len(nat_feats) +
        [name for name, feats in syn.items() for _ in range(len(feats))]
    )
    X_multi = all_X[uidx]
    y_multi = y_multi[uidx]
    label_names_multi = sorted(np.unique(y_multi).tolist())

    return (X_bin, y_bin, ['natural', 'synthetic']), (X_multi, y_multi, label_names_multi)


def balance_train(X_train_raw, y_train_raw):
    """Downsample majority classes to match the minority class size."""
    unique_cls, counts = np.unique(y_train_raw, return_counts=True)
    min_count = counts.min()
    rng = np.random.RandomState(seed)
    bX, by = [], []
    for cls in unique_cls:
        idx = np.where(y_train_raw == cls)[0]
        chosen = rng.choice(idx, size=min_count, replace=False)
        bX.append(X_train_raw[chosen])
        by.append(y_train_raw[chosen])
    return np.vstack(bX), np.concatenate(by), min_count


# ==================== SHARED: SAVE OUTPUTS ====================

def save_outputs(out_dir, label_names, y_test, y_pred, y_train=None, y_train_pred=None, title=""):
    """Save metrics CSV, classification report CSV, and confusion matrix PNG."""
    os.makedirs(out_dir, exist_ok=True)
    avg = 'weighted'

    test_acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec  = recall_score(y_test, y_pred, average=avg, zero_division=0)
    f1   = f1_score(y_test, y_pred, average=avg, zero_division=0)
    mcc  = matthews_corrcoef(y_test, y_pred)

    metrics = {'Metric': ['Test Accuracy', 'Precision (weighted)', 'Recall (weighted)',
                           'F1 (weighted)', 'MCC'],
               'Value':  [test_acc, prec, rec, f1, mcc]}
    if y_train is not None and y_train_pred is not None:
        train_acc = accuracy_score(y_train, y_train_pred)
        metrics['Metric'].insert(0, 'Training Accuracy')
        metrics['Value'].insert(0, train_acc)

    pl.DataFrame(metrics).write_csv(os.path.join(out_dir, "metrics.csv"))

    report_dict = classification_report(y_test, y_pred, target_names=label_names,
                                        output_dict=True, zero_division=0)
    pd.DataFrame(report_dict).transpose().to_csv(
        os.path.join(out_dir, "classification_report.csv"))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=label_names)
    row_totals = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / np.where(row_totals == 0, 1, row_totals) * 100
    cm_long = [
        {'actual': a, 'predicted': p, 'count': int(cm[i, j]),
         'pct_label': f'({cm_pct[i, j]:.1f}%)'}
        for i, a in enumerate(label_names)
        for j, p in enumerate(label_names)
    ]
    cm_df = pl.DataFrame(cm_long).with_columns(
        pl.col('count').cast(pl.Utf8).alias('count_label')
    )
    n_cls = len(label_names)
    fig_w = max(5, n_cls * 1.5)
    (
        pln.ggplot(cm_df, pln.aes(x='predicted', y='actual', fill='count'))
        + pln.geom_tile(color='white', size=1.0)
        + pln.geom_text(pln.aes(label='count_label'), size=10, color='white')
        + pln.geom_text(pln.aes(label='pct_label'), size=7, color='white', nudge_y=-0.2)
        + pln.scale_fill_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH)
        + pln.scale_x_discrete(limits=label_names)
        + pln.scale_y_discrete(limits=label_names)
        + pln.labs(title=title, x='Predicted', y='Actual', fill='Count')
        + pln.theme_minimal()
        + pln.theme(figure_size=(fig_w, fig_w * 0.7),
                    axis_text_x=pln.element_text(rotation=45, ha='right'))
    ).save(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)

    print(f"    Acc={test_acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  F1={f1:.3f}  MCC={mcc:.3f}")


# ==================== SHARED: PCA + UMAP VISUALIZATIONS ====================

print(f"\n{'='*70}")
print("SHARED VISUALIZATIONS")
print(f"{'='*70}")

VIZ_DIR = os.path.join(BASE_OUT, "0_visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

viz_nat  = _resolve_groups(VIZ_NATURAL, "natural")
viz_syn  = _resolve_groups(VIZ_SYNTH,   "synthetic")
all_feats = np.vstack(list(viz_nat.values()) + list(viz_syn.values()))
all_labels = np.concatenate(
    [['natural'] * len(v) for v in viz_nat.values()] +
    [[name] * len(v) for name, v in viz_syn.items()]
)

pca_viz = PCA(n_components=n_pca_components)
X_pca = pca_viz.fit_transform(all_feats)
var = pca_viz.explained_variance_ratio_
pc1_lbl = f'PC1 ({var[0]*100:.1f}%)'
pc2_lbl = f'PC2 ({var[1]*100:.1f}%)'
pc3_lbl = f'PC3 ({var[2]*100:.1f}%)'

pca_df = pl.DataFrame({
    'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'PC3': X_pca[:, 2],
    'Dataset': all_labels.tolist(),
})

# All-groups PCA
(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='Dataset'))
    + pln.geom_point(size=1.5, alpha=0.4)
    + pln.theme_bw() + pln.theme(figure_size=(8, 5))
    + pln.labs(title='PCA — all groups', x=pc1_lbl, y=pc2_lbl)
).save(os.path.join(VIZ_DIR, "pca_all_groups.png"), dpi=300)

# Binary natural/synthetic PCA
binary_labels = ['generated' if l != 'natural' else 'natural' for l in all_labels]
pca_bin_df = pca_df.with_columns(pl.Series('Naturalness', binary_labels)).sort('Naturalness', descending=True)
(
    pln.ggplot(pca_bin_df, pln.aes(x='PC1', y='PC2', color='Naturalness'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.scale_color_manual(values={'generated': GENERATED, 'natural': NATURAL})
    + pln.theme_bw() + pln.theme(figure_size=(7, 5))
    + pln.labs(title='PCA — natural vs generated', x=pc1_lbl, y=pc2_lbl)
).save(os.path.join(VIZ_DIR, "pca_binary.png"), dpi=300)

# 3D PCA
df_pd = pca_df.to_pandas()
colors = plt.cm.tab10.colors
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
for i, ds in enumerate(df_pd['Dataset'].unique()):
    sub = df_pd[df_pd['Dataset'] == ds]
    ax.scatter(sub['PC1'], sub['PC2'], sub['PC3'], label=ds, s=8, alpha=0.6,
               color=colors[i % len(colors)])
ax.set_xlabel(pc1_lbl); ax.set_ylabel(pc2_lbl); ax.set_zlabel(pc3_lbl)
ax.set_title('PCA 3D — all groups')
ax.legend(loc='upper left', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "pca_3d.png"), dpi=300)
plt.close()

# UMAP
print(f"Running UMAP on {len(all_feats)} sequences...")
umap_emb = UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1).fit_transform(all_feats)
umap_df = pl.DataFrame({
    'UMAP1': umap_emb[:, 0].tolist(), 'UMAP2': umap_emb[:, 1].tolist(),
    'Dataset': all_labels.tolist(),
})
(
    pln.ggplot(umap_df, pln.aes(x='UMAP1', y='UMAP2', color='Dataset'))
    + pln.geom_point(size=0.5, alpha=0.3)
    + pln.theme_bw() + pln.theme(figure_size=(8, 5))
    + pln.labs(title='UMAP — all groups')
).save(os.path.join(VIZ_DIR, "umap_all_groups.png"), dpi=300)

print(f"Visualizations saved to: {VIZ_DIR}")


# ==============================================================================
# SECTION 1: MULTI-MODEL BENCHMARK WITH K-FOLD CV (PCA features)
# ==============================================================================
# Runs: Logistic Regression, Random Forest, SVM
# Uses: stratified k-fold CV for model selection, then evaluates on held-out test set
# Features: PCA-reduced (n_pca_components)
# ==============================================================================

print(f"\n{'#'*70}")
print("SECTION 1: MULTI-MODEL BENCHMARK — PCA FEATURES")
print(f"{'#'*70}")

S1_DIR = os.path.join(BASE_OUT, "1_benchmark_multimodel_pca")

def run_benchmark(X_all, y_all, label_names, out_dir, title, k_folds=5):
    os.makedirs(out_dir, exist_ok=True)
    is_multi = len(np.unique(y_all)) > 2
    avg = 'weighted'

    # Encode string labels to int for XGBoost
    le = LabelEncoder()
    y_enc = le.fit_transform(y_all)
    unique_classes = le.classes_

    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_all, y_enc, test_size=0.2, random_state=seed, stratify=y_enc
    )

    pca = PCA(n_components=n_pca_components)
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca  = pca.transform(X_test_raw)

    X_train, y_train, min_count = balance_train(X_train_pca, y_train_raw)
    print(f"  Train: {len(X_train)} ({min_count}/class balanced)  |  Test: {len(X_test_pca)}")

    classifiers = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=seed, solver='lbfgs'),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        'SVM':                 SVC(kernel='rbf', random_state=seed, probability=True,
                                   decision_function_shape='ovr' if is_multi else 'ovo'),
    }
    scoring = {
        'f1':       make_scorer(f1_score, average=avg, zero_division=0),
        'accuracy': make_scorer(accuracy_score),
        'mcc':      make_scorer(matthews_corrcoef),
    }
    if not is_multi:
        scoring['precision'] = make_scorer(precision_score, average=avg, zero_division=0)
        scoring['recall']    = make_scorer(recall_score,    average=avg, zero_division=0)

    # K-fold CV
    print(f"  Running {k_folds}-fold CV...")
    cv_results = []
    for name, clf in classifiers.items():
        print(f"    {name}...")
        cv_scores = cross_validate(
            clf, X_train, y_train,
            cv=StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed),
            scoring=scoring, return_train_score=False, n_jobs=1,
        )
        row = {'Model': name}
        for metric in scoring:
            row[f'CV_{metric}_mean'] = cv_scores[f'test_{metric}'].mean()
            row[f'CV_{metric}_std']  = cv_scores[f'test_{metric}'].std()
        cv_results.append(row)

    cv_df = pd.DataFrame(cv_results).sort_values('CV_f1_mean', ascending=False)
    cv_df.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)
    print(f"\n  CV Results (sorted by F1):\n{cv_df[['Model','CV_f1_mean','CV_accuracy_mean','CV_mcc_mean']].to_string(index=False)}")

    # CV bar chart
    cv_plot_rows = []
    for _, row in pd.DataFrame(cv_results).iterrows():
        for metric in scoring:
            cv_plot_rows.append({
                'Model': row['Model'], 'Metric': metric.capitalize(),
                'Mean': row[f'CV_{metric}_mean'], 'Std': row[f'CV_{metric}_std'],
            })
    cv_plot_df = pl.DataFrame(cv_plot_rows)
    (
        pln.ggplot(cv_plot_df, pln.aes(x='Model', y='Mean', fill='Metric'))
        + pln.geom_bar(stat='identity', position='dodge')
        + pln.geom_errorbar(pln.aes(ymin='Mean - Std', ymax='Mean + Std'),
                            position=pln.position_dodge(width=0.9), width=0.2)
        + pln.scale_fill_brewer(type='qual', palette='Set2')
        + pln.labs(title=f'{title}: {k_folds}-Fold CV', x='Model', y='Score')
        + pln.theme_minimal()
        + pln.theme(figure_size=(10, 5), axis_text_x=pln.element_text(rotation=45, ha='right'))
        + pln.ylim(0, 1)
    ).save(os.path.join(out_dir, "cv_comparison.png"), dpi=300)

    # Test-set evaluation
    print(f"\n  Evaluating on test set...")
    test_results = []
    confusion_matrices = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_proba = clf.predict_proba(X_test_pca)
        if is_multi:
            y_pred_idx = np.argmax(y_proba, axis=1)
        else:
            y_pred_idx = (y_proba[:, 1] >= model_threshold).astype(int)
        y_pred   = le.inverse_transform(y_pred_idx)
        y_test_s = le.inverse_transform(y_test)

        acc  = accuracy_score(y_test_s, y_pred)
        f1   = f1_score(y_test_s, y_pred, average=avg, zero_division=0)
        prec = precision_score(y_test_s, y_pred, average=avg, zero_division=0)
        rec  = recall_score(y_test_s, y_pred, average=avg, zero_division=0)
        mcc  = matthews_corrcoef(y_test_s, y_pred)
        confusion_matrices[name] = confusion_matrix(y_test_s, y_pred, labels=unique_classes)
        test_results.append({'Model': name, 'Accuracy': acc, 'Precision': prec,
                              'Recall': rec, 'F1': f1, 'MCC': mcc})
        print(f"    {name}: Acc={acc:.3f}  F1={f1:.3f}  MCC={mcc:.3f}")

    # Random baseline
    class_probs = np.array([np.mean(y_train == c) for c in np.unique(y_train)])
    y_rand_enc = np.random.RandomState(seed).choice(np.unique(y_train), size=len(y_test), p=class_probs)
    y_rand = le.inverse_transform(y_rand_enc)
    y_test_s = le.inverse_transform(y_test)
    rand_acc = accuracy_score(y_test_s, y_rand)
    rand_f1  = f1_score(y_test_s, y_rand, average=avg, zero_division=0)
    rand_mcc = matthews_corrcoef(y_test_s, y_rand)
    confusion_matrices['Random Baseline'] = confusion_matrix(y_test_s, y_rand, labels=unique_classes)
    test_results.append({'Model': 'Random Baseline', 'Accuracy': rand_acc,
                         'Precision': 0.0, 'Recall': 0.0, 'F1': rand_f1, 'MCC': rand_mcc})
    print(f"    Random Baseline: Acc={rand_acc:.3f}  F1={rand_f1:.3f}  MCC={rand_mcc:.3f}")

    test_df = pd.DataFrame(test_results).sort_values('F1', ascending=False)
    test_df.to_csv(os.path.join(out_dir, "test_results.csv"), index=False)

    # Confusion matrix grid (all models in one figure)
    cm_rows = [
        {'Model': m, 'Actual': str(a), 'Predicted': str(p), 'Count': int(cm[i, j])}
        for m, cm in confusion_matrices.items()
        for i, a in enumerate(unique_classes)
        for j, p in enumerate(unique_classes)
    ]
    cm_all_df = pl.DataFrame(cm_rows)
    ncol = min(3, len(confusion_matrices))
    (
        pln.ggplot(cm_all_df, pln.aes(x='Predicted', y='Actual', fill='Count'))
        + pln.geom_tile(color='white', size=0.8)
        + pln.geom_text(pln.aes(label='Count'), size=8, color='white')
        + pln.facet_wrap('~Model', ncol=ncol)
        + pln.scale_fill_gradient(low=TOX_CM_LOW, high=TOX_CM_HIGH, limits=(0, None))
        + pln.scale_x_discrete(limits=[str(c) for c in unique_classes])
        + pln.scale_y_discrete(limits=[str(c) for c in unique_classes])
        + pln.labs(title=f'{title}: All Model Confusion Matrices', x='Predicted', y='Actual')
        + pln.theme_minimal()
        + pln.theme(figure_size=(14, 8),
                    axis_text_x=pln.element_text(rotation=45, ha='right'),
                    strip_text=pln.element_text(size=9, weight='bold'))
    ).save(os.path.join(out_dir, "confusion_matrices_all_models.png"), dpi=300)

    best = cv_df.iloc[0]['Model']
    print(f"\n  Best CV model: {best}  (test F1={test_df[test_df['Model']==best]['F1'].values[0]:.3f})")


(X_bin, y_bin, lnames_bin), (X_multi, y_multi, lnames_multi) = build_datasets(S1_NATURAL, S1_SYNTH)

print("\n--- Binary ---")
run_benchmark(X_bin, y_bin, lnames_bin,
              os.path.join(S1_DIR, "binary"), "Benchmark Binary")

print("\n--- Multiclass ---")
run_benchmark(X_multi, y_multi, lnames_multi,
              os.path.join(S1_DIR, "multiclass"), "Benchmark Multiclass")

print(f"\nSection 1 saved to: {S1_DIR}")


# ==============================================================================
# SECTION 2: SVM — PCA FEATURES  (mirrors SVM multiclassWater.py)
# ==============================================================================
# Single train/test split, SVM only, features PCA-reduced before fitting
# ==============================================================================

print(f"\n{'#'*70}")
print("SECTION 2: SVM — PCA FEATURES")
print(f"{'#'*70}")

S2_DIR = os.path.join(BASE_OUT, "2_svm_pca")

(X_bin, y_bin, lnames_bin), (X_multi, y_multi, lnames_multi) = build_datasets(S2_NATURAL, S2_SYNTH)

for task, X_all, y_all, lnames in [
    ("Binary",     X_bin,   y_bin,   lnames_bin),
    ("Multiclass", X_multi, y_multi, lnames_multi),
]:
    print(f"\n--- {task} ---")
    out_dir = os.path.join(S2_DIR, task.lower())

    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
    )
    pca = PCA(n_components=n_pca_components)
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca  = pca.transform(X_test_raw)

    X_train, y_train, min_count = balance_train(X_train_pca, y_train_raw)
    print(f"  Train: {len(X_train)} ({min_count}/class balanced)  |  Test: {len(X_test_pca)}")

    is_multi = task == "Multiclass"
    clf = SVC(kernel='rbf', random_state=seed,
              decision_function_shape='ovr' if is_multi else 'ovo')
    clf.fit(X_train, y_train)

    save_outputs(out_dir, lnames, y_test, clf.predict(X_test_pca),
                 y_train, clf.predict(X_train),
                 title=f"SVM PCA — {task}")
    print(f"  Saved to: {out_dir}")

print(f"\nSection 2 saved to: {S2_DIR}")


# ==============================================================================
# SECTION 3: SVM — RAW EMBEDDINGS  (mirrors SVMmulticlassAllEmbedding.py)
# ==============================================================================
# Same as Section 2 but SVM trains on raw 960-dim embeddings (no PCA)
# ==============================================================================

print(f"\n{'#'*70}")
print("SECTION 3: SVM — RAW EMBEDDINGS (no PCA)")
print(f"{'#'*70}")

S3_DIR = os.path.join(BASE_OUT, "3_svm_raw_embeddings")

(X_bin, y_bin, lnames_bin), (X_multi, y_multi, lnames_multi) = build_datasets(S3_NATURAL, S3_SYNTH)

for task, X_all, y_all, lnames in [
    ("Binary",     X_bin,   y_bin,   lnames_bin),
    ("Multiclass", X_multi, y_multi, lnames_multi),
]:
    print(f"\n--- {task} ---")
    out_dir = os.path.join(S3_DIR, task.lower())

    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
    )
    X_train, y_train, min_count = balance_train(X_train_raw, y_train_raw)
    print(f"  Train: {len(X_train)} ({min_count}/class balanced)  |  Test: {len(X_test_raw)}")

    is_multi = task == "Multiclass"
    clf = SVC(kernel='rbf', random_state=seed,
              decision_function_shape='ovr' if is_multi else 'ovo')
    clf.fit(X_train, y_train)

    save_outputs(out_dir, lnames, y_test, clf.predict(X_test_raw),
                 y_train, clf.predict(X_train),
                 title=f"SVM Raw Embeddings — {task}")
    print(f"  Saved to: {out_dir}")

print(f"\nSection 3 saved to: {S3_DIR}")


# ==================== SUMMARY ====================

print(f"\n{'='*70}")
print("ALL DONE")
print(f"{'='*70}")
print(f"All outputs in: {BASE_OUT}")
print("  0_visualizations/              PCA (2D, binary, 3D) + UMAP plots")
print("  1_benchmark_multimodel_pca/    LR, RF, XGB, GradBoost, SVM with k-fold CV")
print("    binary/                        cv_results.csv, test_results.csv,")
print("    multiclass/                    cv_comparison.png, confusion_matrices_all_models.png")
print("  2_svm_pca/                     SVM only, PCA-reduced features")
print("    binary/                        metrics.csv, classification_report.csv,")
print("    multiclass/                    confusion_matrix.png")
print("  3_svm_raw_embeddings/          SVM only, raw 960-dim embeddings")
print("    binary/")
print("    multiclass/")
