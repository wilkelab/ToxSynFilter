"""
ToxNatFilterPipeline/train/02_train_natfilter_5class.py

Trains a 5-class NatFilter (bindcraft / metagenomic / uniref / boltzgen / rfdiffusion3):
  1. Load all embedding CSVs from EMBEDDINGS_DIR (except SKIP_FILE)
  2. Assign source_class labels; normalize ID and sequence columns
  3. MMseqs2 clustering + 80/20 cluster-level train/test split
  4. Downsample all classes to minority size (train only)
  5. Train RBF SVC on PCA-reduced embeddings
  6. Evaluate with 5-class confusion matrix

Saved model: natfilter_5class_pca{N_PCA}.pkl  (contains pca + clf)

Usage:
    python 02_train_natfilter_5class.py
    python 02_train_natfilter_5class.py --embeddings-dir /path --output-dir outputs/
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

import sys as _sys
_sys.path.insert(0, str(_REPO))
from data_paths import EMBEDDINGS_PCA_UMAP  # noqa: E402

# ==================== CONFIGURATION ====================
# M-fixed inputs: BindCraft rebuilt from the M-fixed splits, boltzgen/rfdiffusion3
# from the m_conditional re-embeds. Assemble with aux_build_5class_embeddings_mfix.py.
# Pre-M-fix dir was embeddings_PCA_UMAP (kept for comparison; models/5class_run/).
EMBEDDINGS_DIR = str(EMBEDDINGS_PCA_UMAP)
SKIP_FILE      = "bindcraft_joint_embeddings.csv"
OUTPUT_DIR     = "outputs/5class/outputs_natfilter_5class_mfix"
MODELS_DIR     = str(_REPO / "models/5class_run_mfix/")
SEED           = 5112026
N_PCA          = 20
N_EMBED_DIMS   = 960
CACHE_MB       = 2000
MIN_SEQ_ID     = 0.30
COVERAGE       = 0.80
TRAIN_FRAC     = 0.80

CLASSES        = ["bindcraft", "boltzgen", "rfdiffusion3", "metagenomic", "uniref"]
DISPLAY_LABELS = ["BindCraft", "Boltzgen", "RFDiffusion3", "Metagenomic", "UniRef50"]
# =======================================================

import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(_find_repo_root()))
from colors import NATURAL, GENERATED, naturalness_cm_colors
from figures.plotnine_style import paper_theme, save_plotnine
from figures.cm_plotnine import cm_style, CM_COUNT_SIZE, CM_PCT_SIZE

import numpy as np
import pandas as pd
import polars as pl
import plotnine as pln
import argparse

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import math
from collections import Counter

_parser = argparse.ArgumentParser(description="Train 5-class NatFilter classifier")
_parser.add_argument('--embeddings-dir', default=EMBEDDINGS_DIR)
_parser.add_argument('--output-dir',     default=OUTPUT_DIR)
_parser.add_argument('--models-dir',     default=MODELS_DIR)
_parser.add_argument('--seed',           type=int,   default=SEED)
_parser.add_argument('--min-seq-id',     type=float, default=MIN_SEQ_ID)
_parser.add_argument('--coverage',       type=float, default=COVERAGE)
_parser.add_argument('--train-frac',     type=float, default=TRAIN_FRAC)
_args, _ = _parser.parse_known_args()
EMBEDDINGS_DIR = _args.embeddings_dir
OUTPUT_DIR     = _args.output_dir
MODELS_DIR     = _args.models_dir
SEED           = _args.seed
MIN_SEQ_ID     = _args.min_seq_id
COVERAGE       = _args.coverage
TRAIN_FRAC     = _args.train_frac

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
np.random.seed(SEED)
random.seed(SEED)

CLASS_COLORS = {
    "metagenomic":  NATURAL,
    "bindcraft":    GENERATED,
    "uniref":       "#9B59B6",
    "boltzgen":     "#E67E22",
    "rfdiffusion3": "#1ABC9C",
}

feature_cols = [f'column_{i}' for i in range(N_EMBED_DIMS)]
label_map    = {cls: i for i, cls in enumerate(CLASSES)}

SEQ_COL_CANDIDATES = ["sequence", "Protein_Sequence", "Protein", "Sequence", "seq"]
MMSEQS_THREADS     = os.cpu_count()


# ── Data loading ──────────────────────────────────────────────────────────────

def _infer_source_class(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if "boltzgen" in stem:
        return "boltzgen"
    if "rfdiffusion" in stem:
        return "rfdiffusion3"
    if "uniref" in stem:
        return "uniref"
    raise ValueError(f"Cannot infer source_class from filename: {filename}")


def load_embedding_csv(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, ignore_errors=True)

    # Normalize ID column
    if "ID" not in df.columns:
        if "design_id" in df.columns:
            df = df.rename({"design_id": "ID"})
        else:
            raise ValueError(f"No ID or design_id column in {path.name}")

    # Normalize sequence column
    seq_col = next((c for c in SEQ_COL_CANDIDATES if c in df.columns), None)
    if seq_col is None:
        raise ValueError(f"No sequence column found in {path.name}. Tried: {SEQ_COL_CANDIDATES}")
    if seq_col != "sequence":
        df = df.rename({seq_col: "sequence"})

    # Assign source_class if not present
    if "source_class" not in df.columns:
        sc = _infer_source_class(path.name)
        df = df.with_columns(pl.lit(sc).alias("source_class"))

    # Keep only needed columns
    keep = ["ID", "sequence", "source_class"] + [c for c in feature_cols if c in df.columns]
    df = df.select(keep)

    # Drop rows with missing embeddings
    embed_present = [c for c in feature_cols if c in df.columns]
    df = df.filter(~pl.any_horizontal(pl.col(embed_present).is_null()))

    # Deduplicate
    before = len(df)
    df = df.unique(subset=["ID"], keep="first")
    if len(df) < before:
        print(f"  Removed {before - len(df):,} duplicate IDs")

    return df


# ── MMseqs2 clustering helpers (from 00_cluster_and_split.py) ─────────────────

def write_fasta(df, id_col, seq_col, path):
    with open(path, "w") as f:
        for seq_id, seq in df.select([id_col, seq_col]).iter_rows():
            f.write(f">{seq_id}\n{seq}\n")


def run_mmseqs(fasta, prefix, tmp, min_seq_id, coverage, threads):
    cmd = [
        "mmseqs", "easy-cluster",
        fasta, prefix, tmp,
        "--min-seq-id", str(min_seq_id),
        "--cov-mode",   "0",
        "-c",           str(coverage),
        "--cluster-mode", "0",
        "--threads",    str(threads),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = f"{prefix}_cluster.tsv"
    if not os.path.exists(tsv):
        sys.exit(f"MMseqs2 finished but cluster TSV not found at {tsv}")
    return tsv


def parse_cluster_tsv(tsv):
    return pl.read_csv(
        tsv, separator="\t", has_header=False,
        new_columns=["rep_id", "member_id"],
    )


def cluster_all(df, id_col, seq_col, min_seq_id, coverage):
    tmp_dir = tempfile.mkdtemp(prefix="mmseqs_5class_")
    fasta   = os.path.join(tmp_dir, "seqs.fa")
    pfx     = os.path.join(tmp_dir, "out")
    write_fasta(df, id_col, seq_col, fasta)
    print(f"  Running MMseqs2 on {len(df):,} sequences at {min_seq_id*100:.0f}% identity ...", flush=True)
    try:
        tsv = run_mmseqs(fasta, pfx, os.path.join(tmp_dir, "tmp"),
                         min_seq_id, coverage, MMSEQS_THREADS)
        cluster_df = parse_cluster_tsv(tsv).with_columns([
            pl.col("rep_id").str.to_lowercase(),
            pl.col("member_id").str.to_lowercase(),
        ])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    sizes      = cluster_df.group_by("rep_id").agg(pl.len().alias("size"))["size"]
    n_clusters = cluster_df["rep_id"].n_unique()
    n_single   = (sizes == 1).sum()
    print(f"  {len(df):,} seqs → {n_clusters:,} clusters  "
          f"(avg {len(df)/n_clusters:.1f}, max {sizes.max()}, singletons {n_single:,})")
    return cluster_df


def attach_clusters(df, cluster_df, id_col):
    df = df.with_columns(pl.col(id_col).str.to_lowercase().alias("_id_lower"))
    df = df.join(cluster_df.rename({"member_id": "_id_lower"}), on="_id_lower", how="left")
    df = df.with_columns(
        pl.when(pl.col("rep_id").is_null())
        .then(pl.col("_id_lower"))
        .otherwise(pl.col("rep_id"))
        .alias("cluster_rep")
    ).drop("_id_lower", "rep_id")
    return df


def two_way_split(df, train_frac, seed):
    """80/20 cluster-level split, stratified by source_class."""
    test_frac = 1.0 - train_frac

    rep_labels = (
        df.group_by("cluster_rep")
        .agg(pl.col("source_class").mode().first().alias("rep_class"))
    )
    rep_ids   = rep_labels["cluster_rep"].to_numpy()
    label_arr = rep_labels["rep_class"].to_numpy()

    min_needed = math.ceil(1.0 / test_frac)
    too_few = {cls: cnt for cls, cnt in Counter(label_arr).items() if cnt < min_needed}
    strat = label_arr
    if too_few:
        print(f"  WARNING: stratified split not possible for classes (need ≥{min_needed}): "
              + ", ".join(f"'{k}': {v}" for k, v in too_few.items()))
        strat = None

    train_reps, test_reps = train_test_split(
        rep_ids, test_size=test_frac, stratify=strat, random_state=seed,
    )

    split_map = pl.DataFrame({
        "cluster_rep": list(train_reps) + list(test_reps),
        "split":       ["train"] * len(train_reps) + ["test"] * len(test_reps),
    })
    return df.join(split_map, on="cluster_rep", how="left")


# ── Load all CSVs ─────────────────────────────────────────────────────────────

emb_dir = Path(EMBEDDINGS_DIR)
all_frames = []
for csv_path in sorted(emb_dir.glob("*.csv")):
    if csv_path.name == SKIP_FILE:
        print(f"Skipping {csv_path.name}")
        continue
    print(f"Loading {csv_path.name} ...")
    df_src = load_embedding_csv(csv_path)
    print(f"  {len(df_src):,} rows  |  source_class={df_src['source_class'][0]!r}")
    all_frames.append(df_src)

df = pl.concat(all_frames, how="diagonal")
print(f"\nCombined: {len(df):,} sequences")
print(df["source_class"].value_counts().sort("source_class"))

# ── Cluster + split ───────────────────────────────────────────────────────────
print(f"\n{'='*60}\nCLUSTERING\n{'='*60}")
cluster_df = cluster_all(df, "ID", "sequence", MIN_SEQ_ID, COVERAGE)
df = attach_clusters(df, cluster_df, "ID")

print(f"\n{'='*60}\nTRAIN / TEST SPLIT (80/20)\n{'='*60}")
df = two_way_split(df, TRAIN_FRAC, SEED)

# Integrity check: no cluster_rep crosses split boundaries
for rep, group in df.group_by("cluster_rep"):
    splits_for_rep = set(group["split"].to_list())
    assert len(splits_for_rep) == 1, f"INTEGRITY ERROR: cluster_rep {rep} appears in splits {splits_for_rep}"

df_train = df.filter(pl.col("split") == "train")
df_test  = df.filter(pl.col("split") == "test")
print(f"  Train: {len(df_train):,}  |  Test: {len(df_test):,}")
print("  Train class distribution:")
print(df_train["source_class"].value_counts().sort("source_class"))
print("  Test class distribution:")
print(df_test["source_class"].value_counts().sort("source_class"))

# ── PCA (fit on train only) ───────────────────────────────────────────────────
X_train_all = df_train.select(feature_cols).to_numpy()
X_test      = df_test.select(feature_cols).to_numpy()

pca = PCA(n_components=N_PCA, random_state=SEED)
X_pca_train_all = pca.fit_transform(X_train_all)
X_pca_test      = pca.transform(X_test)

pca_df = pl.DataFrame({
    'PC1':          X_pca_train_all[:, 0],
    'PC2':          X_pca_train_all[:, 1],
    'source_class': df_train['source_class'],
}).sort('source_class', descending=True)
(
    pln.ggplot(pca_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.0, alpha=0.4)
    + pln.labs(title='PCA: Train Set (Unbalanced)', color='Class')
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.theme_bw()
    + pln.theme(figure_size=(6, 4))
).save(os.path.join(OUTPUT_DIR, "pca_unbalanced.png"), dpi=300)

# ── Downsample all classes to minority size (train only) ──────────────────────
print(f"\n{'='*60}\nDOWNSAMPLING TO MINORITY CLASS SIZE (train set only)\n{'='*60}")
print("Original train class distribution:")
print(df_train["source_class"].value_counts().sort("source_class"))

rng = np.random.RandomState(SEED)
class_dfs    = {cls: df_train.filter(pl.col("source_class") == cls) for cls in CLASSES}
class_counts = {cls: len(d) for cls, d in class_dfs.items()}
minority_n   = min(v for v in class_counts.values() if v > 0)

print(f"Class counts: {class_counts}")
print(f"Imbalance ratio: {max(class_counts.values())/minority_n:.2f}:1")
print(f"Downsampling all classes to {minority_n:,} ...")

balanced_dfs = []
pca_parts    = []
for cls in CLASSES:
    df_cls = class_dfs[cls]
    n = len(df_cls)
    if n == 0:
        print(f"  WARNING: no training samples for class '{cls}', skipping")
        continue
    orig_positions = np.where(df_train["source_class"].to_numpy() == cls)[0]
    if n > minority_n:
        sel = rng.choice(n, size=minority_n, replace=False)
        balanced_dfs.append(df_cls[sel])
        pca_parts.append(X_pca_train_all[orig_positions[sel]])
    else:
        balanced_dfs.append(df_cls)
        pca_parts.append(X_pca_train_all[orig_positions])

df_balanced   = pl.concat(balanced_dfs)
X_pca_balanced = np.vstack(pca_parts)
y_train        = df_balanced["source_class"].map_elements(
    lambda c: label_map[c], return_dtype=pl.Int32
).to_numpy()

print("Balanced train class distribution:")
print(df_balanced["source_class"].value_counts().sort("source_class"))

pca_bal_df = pl.DataFrame({
    'PC1':          X_pca_balanced[:, 0],
    'PC2':          X_pca_balanced[:, 1],
    'source_class': df_balanced['source_class'],
}).sort('source_class', descending=True)
(
    pln.ggplot(pca_bal_df, pln.aes(x='PC1', y='PC2', color='source_class'))
    + pln.geom_point(size=1.0, alpha=0.4)
    + pln.scale_color_manual(values=CLASS_COLORS)
    + pln.labs(title='PCA: Train Set (Balanced)', color='Class')
    + pln.theme_bw()
    + pln.theme(figure_size=(6, 4))
).save(os.path.join(OUTPUT_DIR, "pca_balanced.png"), dpi=300)

# ── Train classifier ──────────────────────────────────────────────────────────
active_classes = [cls for cls in CLASSES if class_counts.get(cls, 0) > 0]
active_labels  = [DISPLAY_LABELS[CLASSES.index(cls)] for cls in active_classes]
active_label_map = {cls: i for i, cls in enumerate(active_classes)}

y_train_active = df_balanced["source_class"].map_elements(
    lambda c: active_label_map[c], return_dtype=pl.Int32
).to_numpy()
y_test_active = df_test["source_class"].map_elements(
    lambda c: active_label_map.get(c, -1), return_dtype=pl.Int32
).to_numpy()

print(f"\nTraining samples: {len(X_pca_balanced):,}")
print(f"Test samples:     {len(X_pca_test):,}")
print(f"\nTraining RBF SVC (cache_size={CACHE_MB}MB) on {N_PCA} PCs ...")

clf = SVC(kernel='rbf', random_state=SEED, probability=True, cache_size=CACHE_MB)
clf.fit(X_pca_balanced, y_train_active)

y_train_pred = clf.predict(X_pca_balanced)
y_test_pred  = clf.predict(X_pca_test)


# ── Evaluate + save ───────────────────────────────────────────────────────────

def evaluate_and_save(y_true_test, y_pred_test, y_true_train, y_pred_train,
                      out_dir, tag, labels, display_labels):
    train_acc = accuracy_score(y_true_train, y_pred_train)
    test_acc  = accuracy_score(y_true_test,  y_pred_test)
    prec = precision_score(y_true_test, y_pred_test, average='macro', zero_division=0)
    rec  = recall_score(y_true_test,    y_pred_test, average='macro', zero_division=0)
    f1   = f1_score(y_true_test,        y_pred_test, average='macro', zero_division=0)

    n = len(labels)
    print(f"\n{'='*50}\nCLASSIFICATION RESULTS  [{tag}]\n{'='*50}")
    print(f"Training Accuracy: {train_acc:.2%}")
    print(f"Test Accuracy:     {test_acc:.2%}")
    print(f"  Precision (macro): {prec:.3f}  Recall: {rec:.3f}  F1: {f1:.3f}")
    print(f"\nTest Set Classification Report:")
    print(classification_report(y_true_test, y_pred_test, target_names=display_labels))

    cm     = confusion_matrix(y_true_test, y_pred_test, labels=list(range(n)))
    cm_pct = cm / cm.sum(axis=0, keepdims=True) * 100

    pl.DataFrame({
        'Metric': ['Precision (macro)', 'Recall (macro)', 'F1 Score (macro)',
                   'Test Accuracy', 'Training Accuracy'],
        'Value':  [prec, rec, f1, test_acc, train_acc],
    }).write_csv(os.path.join(out_dir, "performance_metrics.csv"))

    pd.DataFrame(
        classification_report(y_true_test, y_pred_test,
                               target_names=display_labels, output_dict=True)
    ).transpose().to_csv(os.path.join(out_dir, "classification_report.csv"))

    pl.DataFrame(
        {**{'Actual': display_labels},
         **{f'Predicted_{lbl}': [int(cm[i, j]) for i in range(n)]
            for j, lbl in enumerate(display_labels)}}
    ).write_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    cm_rows = []
    for i, actual in enumerate(display_labels):
        for j, predicted in enumerate(display_labels):
            count = int(cm[i, j])
            col_sum = cm[:, j].sum()
            pct = float(cm[i, j] / col_sum * 100) if col_sum > 0 else 0.0
            cm_rows.append({
                'actual':      actual,
                'predicted':   predicted,
                'count':       count,
                'percentage':  pct,
                'text_color':  'white' if pct > 50 else 'black',
                'count_label': str(count),
                'pct_label':   f'({pct:.1f}%)',
            })

    _cm5 = (
        pln.ggplot(pl.DataFrame(cm_rows), pln.aes(x='predicted', y='actual', fill='percentage'))
        + pln.geom_tile(color='#888888', size=1.0)
        + pln.geom_text(pln.aes(label='count_label', color='text_color'), size=12)
        + pln.geom_text(pln.aes(label='pct_label',   color='text_color'), size=10, nudge_y=-0.18)
        + pln.scale_color_identity()
        + pln.scale_fill_gradientn(colors=naturalness_cm_colors())
        + pln.scale_x_discrete(limits=display_labels)
        + pln.scale_y_discrete(limits=list(reversed(display_labels)))
        + pln.labs(x='Predicted', y='Actual', fill='Precision\n(%)')
        + pln.coord_fixed(ratio=1)
        + pln.theme_minimal()
        + cm_style("one_col")
        + pln.theme(axis_title=pln.element_text(size=12),
                    axis_text=pln.element_text(size=10),
                    axis_text_x=pln.element_text(angle=35, hjust=1, size=10),
                    legend_title=pln.element_text(size=11),
                    legend_text=pln.element_text(size=10),
                    legend_background=pln.element_blank())
    )
    # 5x5 with long class names -> two_col. width_in=7.5 was 19.0 cm, wider than the
    # two_col page limit (17.8 cm), which is why this panel used to sit outside the spec.
    save_plotnine(_cm5, os.path.join(out_dir, "confusion_matrix"),
                  width_in=7.5, aspect=0.88)
    print(f"  Outputs saved to: {out_dir}")


evaluate_and_save(
    y_test_active, y_test_pred,
    y_train_active, y_train_pred,
    OUTPUT_DIR, tag="standard argmax",
    labels=active_classes, display_labels=active_labels,
)

# ── Save model ────────────────────────────────────────────────────────────────
pkl_path = os.path.join(MODELS_DIR, f"natfilter_5class_pca{N_PCA}.pkl")
with open(pkl_path, 'wb') as f:
    pickle.dump({
        'pca':      pca,
        'clf':      clf,
        'classes':  active_classes,
        'meta_idx': active_classes.index('metagenomic') if 'metagenomic' in active_classes else None,
    }, f)
print(f"\nSaved model: {pkl_path}")

print(f"\n{'='*50}\nALL NATFILTER 5-CLASS OUTPUTS SAVED\n{'='*50}")
print(f"Outputs: {OUTPUT_DIR}")
print(f"Model:   {pkl_path}")
