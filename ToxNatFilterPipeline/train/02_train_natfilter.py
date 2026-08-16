"""
ToxNatFilterPipeline/train/02_train_natfilter.py

Trains a 3-class NatFilter (metagenomic vs bindcraft vs uniref) classifier:
  1. Loading Train_metagenomic.csv + Train_bindcraft.csv + Train_uniref.csv
  2. Downsampling all classes to minority size (train only)
  3. Training an RBF SVC on PCA-reduced embeddings
  4. Evaluating on Test_combined.csv with a 3-class confusion matrix
     - Standard run:    argmax of predicted probabilities  → OUTPUT_DIR
     - Thresholded run: predict metagenomic if P(metagenomic) >= THRESHOLD,
                        else argmax over all classes       → OUTPUT_DIR_THRESH

Saved model: natfilter_pca{N_PCA}.pkl  (contains pca + clf)

Usage:
    python 02_train_natfilter.py
    python 02_train_natfilter.py --splits-dir /path/to/splits --output-dir outputs/
"""
from pathlib import Path

def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and both ship in the release bundle. Using
    them means this script keeps resolving correctly if it is moved between directory
    levels -- the old `parents[1]` form silently retargeted every path it built, with no
    error, which is exactly the failure the repo's depth contract warns about.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


_REPO = _find_repo_root()

# ==================== CONFIGURATION ====================
import sys as _sys                                        # noqa: E402
_sys.path.insert(0, str(_REPO))
from data_paths import CANONICAL_SPLITS                    # noqa: E402
SPLITS_DIR       = str(CANONICAL_SPLITS)   # was holdoutDoubleFilter_splits_revamped_OOF_0513 (did not exist)
OUTPUT_DIR       = "outputs_0513/0513_run/outputs_natfilter_GSAF_OOF"
OUTPUT_DIR_THRESH = "outputs_0513/0513_run/outputs_natfilter_GSAFthresh0.15_OOF"
# WRITE target for standalone runs. Deliberately NOT models/mfix0611/ — pointing it
# there would let a standalone run overwrite the canonical bundles. The orchestrator
# passes --models-dir explicitly. models/0513_run itself is archived; this recreates it.
MODELS_DIR       = str(_REPO / "models/0513_run/")
SEED         = 5112026
N_PCA        = 20
N_EMBED_DIMS = 960
CACHE_MB     = 2000   # SVC kernel cache in MB; larger = fewer recomputations
# Ratio threshold: classify as metagenomic when
#   P(meta) / (P(meta) + P(bc)) >= THRESHOLD  AND argmax was bindcraft.
# Only fires on the meta-vs-bc decision; uniref predictions are never overridden.
THRESHOLD    = 0.15

# Classes in order — index becomes the integer label
CLASSES        = ["bindcraft", "metagenomic", "uniref"]
DISPLAY_LABELS = ["BindCraft Designed", "Metagenomically mined", "UniRef50"]
META_IDX       = CLASSES.index("metagenomic")
BC_IDX         = CLASSES.index("bindcraft")
# =======================================================

import os
import pickle
import random
import shutil
import sys

sys.path.insert(0, str(_find_repo_root()))
from colors import NATURAL, GENERATED, NATFILTER_ROC, naturalness_cm_colors
from figures.figure_style import FS                                          # noqa: E402
from figures.plotnine_style import paper_theme, save_plotnine, legend_inside  # noqa: E402
from figures.cm_plotnine import cm_style, CM_COUNT_SIZE, CM_PCT_SIZE          # noqa: E402

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.svm import SVC
import argparse

_parser = argparse.ArgumentParser(description="Train 3-class NatFilter classifier")
_parser.add_argument('--splits-dir',        default=SPLITS_DIR)
_parser.add_argument('--output-dir',        default=OUTPUT_DIR)
_parser.add_argument('--output-dir-thresh', default=OUTPUT_DIR_THRESH)
_parser.add_argument('--models-dir',        default=MODELS_DIR)
_parser.add_argument('--threshold',         type=float, default=THRESHOLD)
_parser.add_argument('--seed',              type=int, default=SEED)
_parser.add_argument('--regenerate-canonical', action='store_true',
                     help="Retarget seed/--models-dir/--output-dir(-thresh) at the "
                          "canonical mfix0611 seed 5132030 tree, to reproduce the shipped "
                          "bundle. OVERWRITES models/mfix0611/seed_5132030/. Any of those "
                          "flags passed explicitly still wins.")
_args, _ = _parser.parse_known_args()

# ── --regenerate-canonical ────────────────────────────────────────────────────
# See the note on MODELS_DIR above: the bare defaults deliberately write to
# models/0513_run/ so a stray run cannot clobber the canonical bundles. This flag is the
# documented way to reproduce them, and only replaces values left at the module default.
if _args.regenerate_canonical:
    _seed_dir = "seed_5132030"
    _canon_out = _REPO / f"ToxNatFilterPipeline/outputs_model_training_0611/{_seed_dir}"
    if _args.seed == SEED:
        _args.seed = 5132030
    if _args.models_dir == MODELS_DIR:
        _args.models_dir = str(_REPO / f"models/mfix0611/{_seed_dir}")
    if _args.output_dir == OUTPUT_DIR:
        _args.output_dir = str(_canon_out / "outputs_02_natfilter_OOF")
    if _args.output_dir_thresh == OUTPUT_DIR_THRESH:
        _args.output_dir_thresh = str(_canon_out / "outputs_02_natfilter_thresh_unused")
    print("[--regenerate-canonical] seed=%s" % _args.seed)
    print("  models -> %s   (OVERWRITES the canonical bundle)" % _args.models_dir)
    print("  outputs-> %s" % _args.output_dir)
    print("  thresh -> %s" % _args.output_dir_thresh)

SPLITS_DIR        = _args.splits_dir
OUTPUT_DIR        = _args.output_dir
OUTPUT_DIR_THRESH = _args.output_dir_thresh
MODELS_DIR        = _args.models_dir
THRESHOLD         = _args.threshold
SEED              = _args.seed

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR_THRESH, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

CLASS_COLORS = {
    "metagenomic": NATURAL,
    "bindcraft":   GENERATED,
    "uniref":      "#9B59B6",
}

splits_dir   = Path(SPLITS_DIR)
feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]
label_map    = {cls: i for i, cls in enumerate(CLASSES)}

_keep_cols = feature_cols + ['source_class']
def _select(df: pl.DataFrame) -> pl.DataFrame:
    return df.select([c for c in _keep_cols if c in df.columns])


def to_label(df: pl.DataFrame) -> np.ndarray:
    return df['source_class'].map_elements(
        lambda c: label_map[c], return_dtype=pl.Int32
    ).to_numpy()


# ── Load + combine train sets ─────────────────────────────────────────────────
print(f"Loading Train_metagenomic.csv ...")
train_meta = pl.read_csv(splits_dir / "Train_metagenomic.csv")
print(f"  {len(train_meta):,} rows")

print(f"Loading Train_bindcraft.csv ...")
train_bc = pl.read_csv(splits_dir / "Train_bindcraft.csv")
print(f"  {len(train_bc):,} rows")

print(f"Loading Train_uniref.csv ...")
train_uni = pl.read_csv(splits_dir / "Train_uniref.csv")
print(f"  {len(train_uni):,} rows")

print(f"Loading Test_combined.csv ...")
test_df = _select(pl.read_csv(splits_dir / "Test_combined.csv"))
print(f"  {len(test_df):,} rows")

frames = [_select(f) for f in [train_meta, train_bc, train_uni] if len(f) > 0]
embed_df_train = pl.concat(frames, how="diagonal")
print(f"\nCombined train: {len(embed_df_train):,} sequences")
print(embed_df_train['source_class'].value_counts())

# ── PCA (fit on full combined train) ─────────────────────────────────────────
features_train_all = embed_df_train.select(feature_cols).to_numpy()
features_test      = test_df.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA, random_state=SEED)
X_pca_train_all = pca.fit_transform(features_train_all)
X_pca_test      = pca.transform(features_test)

pca_df = pl.DataFrame({
    'PC1':          X_pca_train_all[:, 0],
    'PC2':          X_pca_train_all[:, 1],
    'source_class': embed_df_train['source_class'],
}).sort('source_class', descending=True)
_p_pca_unbal = (
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.labs(title='PCA: Train Set (Unbalanced)', color='Class')
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.theme_bw()
    + paper_theme()
)
save_plotnine(_p_pca_unbal, os.path.join(OUTPUT_DIR, "pca_unbalanced"),
              width_class="one_col", aspect=0.75)

# ── Downsample all classes to minority size (train only) ─────────────────────
print(f"\n{'='*60}\nDOWNSAMPLING TO MINORITY CLASS SIZE (train set only)\n{'='*60}")
print("\nOriginal train class distribution:")
print(embed_df_train['source_class'].value_counts())

rng = np.random.RandomState(SEED)
class_dfs    = {cls: embed_df_train.filter(pl.col('source_class') == cls) for cls in CLASSES}
class_counts = {cls: len(df) for cls, df in class_dfs.items()}
minority_n   = min(class_counts.values())

print(f"\nClass counts: {class_counts}")
print(f"Imbalance ratio: {max(class_counts.values())/minority_n:.2f}:1")
print(f"Downsampling all classes to {minority_n:,} ...")

balanced_dfs = []
pca_parts    = []
for cls in CLASSES:
    df   = class_dfs[cls]
    n    = len(df)
    orig_positions = np.where(embed_df_train['source_class'].to_numpy() == cls)[0]
    if n > minority_n:
        sel = rng.choice(n, size=minority_n, replace=False)
        balanced_dfs.append(df[sel])
        pca_parts.append(X_pca_train_all[orig_positions[sel]])
    else:
        balanced_dfs.append(df)
        pca_parts.append(X_pca_train_all[orig_positions])

embed_df_balanced = pl.concat(balanced_dfs)
X_pca_balanced    = np.vstack(pca_parts)
y_train           = to_label(embed_df_balanced)

print(f"\nBalanced train class distribution:")
print(embed_df_balanced['source_class'].value_counts())

pca_bal_df = pl.DataFrame({
    'PC1':          X_pca_balanced[:, 0],
    'PC2':          X_pca_balanced[:, 1],
    'source_class': embed_df_balanced['source_class'],
}).sort('source_class', descending=True)
_p_pca_bal = (
    pln.ggplot(pca_bal_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.5, alpha=0.5)
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.labs(title='PCA: Train Set (Balanced)', color='Class')
    + pln.theme_bw()
    + paper_theme()
)
save_plotnine(_p_pca_bal, os.path.join(OUTPUT_DIR, "pca_balanced"),
              width_class="one_col", aspect=0.75)

# ── Train classifier ──────────────────────────────────────────────────────────
y_test = to_label(test_df)

print(f"\nTraining samples: {len(X_pca_balanced):,}")
print(f"Test samples:     {len(X_pca_test):,}")
print(f"\nTraining RBF SVC (cache_size={CACHE_MB}MB) on {N_PCA} PCs ...")

clf = SVC(kernel='rbf', random_state=SEED, probability=True, cache_size=CACHE_MB)
clf.fit(X_pca_balanced, y_train)

proba_balanced = clf.predict_proba(X_pca_balanced)
proba_test     = clf.predict_proba(X_pca_test)

y_train_pred = clf.predict(X_pca_balanced)
y_test_pred  = clf.predict(X_pca_test)

def apply_ratio_threshold(proba: np.ndarray, base_pred: np.ndarray,
                           threshold: float) -> np.ndarray:
    """Option B ratio threshold: only overrides bindcraft→metagenomic.
    Fires when argmax==bindcraft AND P(meta)/(P(meta)+P(bc)) >= threshold.
    Uniref predictions are never touched.
    """
    ratio = proba[:, META_IDX] / (proba[:, META_IDX] + proba[:, BC_IDX] + 1e-12)
    return np.where((base_pred == BC_IDX) & (ratio >= threshold), META_IDX, base_pred)


y_train_pred_thresh = apply_ratio_threshold(proba_balanced, y_train_pred, THRESHOLD)
y_test_pred_thresh  = apply_ratio_threshold(proba_test,     y_test_pred,  THRESHOLD)


def evaluate_and_save(y_true_test, y_pred_test, y_true_train, y_pred_train, out_dir, tag):
    train_acc = accuracy_score(y_true_train, y_pred_train)
    test_acc  = accuracy_score(y_true_test,  y_pred_test)
    prec = precision_score(y_true_test, y_pred_test, average='macro', zero_division=0)
    rec  = recall_score(y_true_test,    y_pred_test, average='macro', zero_division=0)
    f1   = f1_score(y_true_test,        y_pred_test, average='macro', zero_division=0)

    print(f"\n{'='*50}\nCLASSIFICATION RESULTS  [{tag}]\n{'='*50}")
    print(f"Training Accuracy: {train_acc:.2%}")
    print(f"Test Accuracy:     {test_acc:.2%}")
    print(f"  Precision (macro): {prec:.3f}  Recall: {rec:.3f}  F1: {f1:.3f}")
    print(f"\nTest Set Classification Report:")
    print(classification_report(y_true_test, y_pred_test, target_names=DISPLAY_LABELS))

    cm     = confusion_matrix(y_true_test, y_pred_test, labels=list(range(len(CLASSES))))
    cm_pct = cm / cm.sum(axis=0, keepdims=True) * 100

    header = "".join(f"{lbl:>22s}" for lbl in DISPLAY_LABELS)
    print(f"{'':>22s}{header}")
    for i, lbl in enumerate(DISPLAY_LABELS):
        row = "".join(f"  {cm[i,j]:5d}({cm_pct[i,j]:4.1f}%)" for j in range(len(CLASSES)))
        print(f"  {lbl:>20s}{row}")

    pl.DataFrame({
        'Metric': ['Precision (macro)', 'Recall (macro)', 'F1 Score (macro)',
                   'Test Accuracy', 'Training Accuracy'],
        'Value':  [prec, rec, f1, test_acc, train_acc],
    }).write_csv(os.path.join(out_dir, "performance_metrics.csv"))

    pd.DataFrame(
        classification_report(y_true_test, y_pred_test,
                               target_names=DISPLAY_LABELS, output_dict=True)
    ).transpose().to_csv(os.path.join(out_dir, "classification_report.csv"))

    pl.DataFrame(
        {**{'Actual': DISPLAY_LABELS},
         **{f'Predicted_{lbl}': [int(cm[i, j]) for i in range(len(CLASSES))]
            for j, lbl in enumerate(DISPLAY_LABELS)}}
    ).write_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    cm_rows = []
    for i, actual in enumerate(DISPLAY_LABELS):
        for j, predicted in enumerate(DISPLAY_LABELS):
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

    p = (
        pln.ggplot(pl.DataFrame(cm_rows), pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='#888888', size=1.0)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=15)
        + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=13, nudge_y=-0.18)
        + pln.scale_color_identity()
        + pln.scale_fill_gradientn(colors=naturalness_cm_colors())
        + pln.scale_x_discrete(limits=DISPLAY_LABELS)
        + pln.scale_y_discrete(limits=list(reversed(DISPLAY_LABELS)))
        + pln.labs(x='Predicted', y='Actual', fill='Precision\n(%)')
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=15),
                    axis_text=pln.element_text(size=13),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=13),
                    legend_title=pln.element_text(size=12),
                    legend_text=pln.element_text(size=11),
                    legend_background=pln.element_rect(color='#888888', size=0.8))
    )
    # Class names here are the long DISPLAY_LABELS ("Metagenomically mined"), so this 3x3
    # needs the intermediate column -- same reason natgen does in render_confusion_matrices.
    save_plotnine(p, os.path.join(out_dir, "confusion_matrix"),
                  width_in=6.0, aspect=0.95)
    print(f"  Outputs saved to: {out_dir}")


# ── Standard evaluation (argmax) ──────────────────────────────────────────────
evaluate_and_save(y_test, y_test_pred, y_train, y_train_pred,
                  OUTPUT_DIR, tag="standard argmax")

# ── Thresholded evaluation ────────────────────────────────────────────────────
n_overridden = ((y_test_pred == BC_IDX) & (y_test_pred_thresh == META_IDX)).sum()
print(f"\nRatio threshold: P(meta)/(P(meta)+P(bc)) >= {THRESHOLD}, applied only when argmax=bindcraft")
print(f"  Bindcraft→metagenomic overrides on test set: {n_overridden} / {len(y_test_pred)}")
evaluate_and_save(y_test, y_test_pred_thresh, y_train, y_train_pred_thresh,
                  OUTPUT_DIR_THRESH, tag=f"threshold={THRESHOLD}")

# ── Save model ────────────────────────────────────────────────────────────────
pkl_path = os.path.join(MODELS_DIR, f"natfilter_pca{N_PCA}.pkl")
with open(pkl_path, 'wb') as f:
    pickle.dump({'pca': pca, 'clf': clf, 'threshold': THRESHOLD,
                 'classes': CLASSES, 'meta_idx': META_IDX, 'bc_idx': BC_IDX}, f)
print(f"\nSaved model: {pkl_path}")

print(f"\n{'='*50}\nALL NATFILTER OUTPUTS SAVED\n{'='*50}")
print(f"Standard outputs:    {OUTPUT_DIR}")
print(f"Thresholded outputs: {OUTPUT_DIR_THRESH}  (threshold={THRESHOLD})")
print(f"Model:               {pkl_path}")

# ── BC-vs-meta binary AUROC ───────────────────────────────────────────────────
print(f"\n[BC-vs-meta AUROC] Computing binary AUROC on test set ...")
_bc_test  = pl.read_csv(os.path.join(SPLITS_DIR, "Test_bindcraft.csv")).select(feature_cols).to_numpy()
_meta_test = pl.read_csv(os.path.join(SPLITS_DIR, "Test_metagenomic.csv")).select(feature_cols).to_numpy()
_X_bvm = np.vstack([_bc_test, _meta_test])
_y_bvm = np.array([1] * len(_bc_test) + [0] * len(_meta_test))
_X_bvm_pca = pca.transform(_X_bvm)
_proba_bvm = clf.predict_proba(_X_bvm_pca)
_scores_bvm = _proba_bvm[:, BC_IDX] / (_proba_bvm[:, BC_IDX] + _proba_bvm[:, META_IDX])
from sklearn.metrics import roc_auc_score as _roc_auc, roc_curve as _roc_curve
_auc_bvm = _roc_auc(_y_bvm, _scores_bvm)
_fpr, _tpr, _thr = _roc_curve(_y_bvm, _scores_bvm, pos_label=1)
print(f"  AUROC (bc vs meta): {_auc_bvm:.4f}")
import pandas as _pd
_roc_df = _pd.DataFrame({"fpr": _fpr.astype(float), "tpr": _tpr.astype(float),
                          "threshold": _thr.astype(float), "roc_auc": float(_auc_bvm), "curve": "Test"})
_roc_df.to_csv(os.path.join(OUTPUT_DIR, "natfilter_bc_vs_meta_auroc.csv"), index=False)
_rnd = _pd.DataFrame({"fpr": [0.0,1.0], "tpr": [0.0,1.0],
                       "threshold": [float("nan"), float("nan")],
                       "roc_auc": [0.5,0.5], "curve": ["Random classifier","Random classifier"]})
_plot_df = pl.from_pandas(_pd.concat([_roc_df, _rnd], ignore_index=True))
_p_auroc = (
    pln.ggplot(_plot_df, pln.aes(x="fpr", y="tpr", color="curve", linetype="curve"))
    + pln.geom_line(size=1.1)
    # Test curve is NATFILTER_ROC, not GENERATED. There is only one curve on this panel,
    # so the colour carries no class information -- purple would read as "the bindcraft
    # series" next to the two-colour panels and imply a contrast that is not drawn here.
    # The hex lives in colors.py because figures/scripts/replot_natfilter_auroc.py draws
    # this same panel from the CSV below; a literal in both files is how a palette drifts
    # out of sync with its own shipped figure.
    + pln.scale_color_manual(values={"Test": NATFILTER_ROC, "Random classifier": "#CCCCCC"})
    + pln.scale_linetype_manual(values={"Test": "solid", "Random classifier": "dashed"})
    + pln.xlim(0, 1)   # y left free: precision never spans 0-1 on this data
    # AUC moves from the title into an in-panel annotation, matching the convention in
    # aux_matched_hyperparam_comparison (metric text inside, no title). Top-LEFT, because
    # the legend sits bottom-right and its white background painted over the AUC text
    # when both were anchored to the same corner.
    + pln.annotate("text", x=0.03, y=0.97, ha="left", va="top", size=FS["annot"],
                   label=f"AUC = {_auc_bvm:.3f}")
    + pln.labs(x="False positive rate  (metagenomic predicted as bindcraft)",
               y="True positive rate  (bindcraft correctly identified)",
               color="", linetype="")
    + pln.theme_bw()
    + paper_theme()
    + legend_inside(x=.98, y=.02, xj=1, yj=0)
)
# Long axis labels ("metagenomic predicted as bindcraft"), so intermediate not one_col.
save_plotnine(_p_auroc, os.path.join(OUTPUT_DIR, "natfilter_bc_vs_meta_auroc"),
              width_class="intermediate", aspect=0.75)
print(f"  Saved: natfilter_bc_vs_meta_auroc.csv/.png → {OUTPUT_DIR}")
